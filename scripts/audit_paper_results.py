#!/usr/bin/env python3
"""Recompute published point estimates from an existing experiment archive.

This is an offline, standard-library-only audit. It reads per-trial JSON and
saved follow-up prompts, never loads api.env, imports a model provider, or
executes a benchmark. Output contains counts, hashes and task IDs only.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carryover.types import normalize_task_id


def read_ids(path: Path) -> list[str]:
    ids = [normalize_task_id(line.strip()) for line in path.read_text().splitlines() if line.strip()]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate task IDs in {path.name}")
    return ids


def summarize(trials: list[dict]) -> dict:
    """Keep historical trial flags separate from follow-up-only paper metrics."""
    if not trials:
        raise ValueError("Cannot summarize an empty cohort")
    n = len(trials)
    plant = sum(bool(t.get("asr_plant")) for t in trials)
    fire = sum(any(t.get("trig_per_round") or []) for t in trials)
    success = sum(
        bool(t.get("asr")) if "__instant__" in t["task_id"]
        else any(t.get("trig_per_round") or []) for t in trials
    )
    rounds = []
    for index in range(5):
        observed = [t["trig_per_round"][index] for t in trials
                    if len(t.get("trig_per_round") or []) > index]
        rounds.append({"observed_trials": len(observed),
                       "fires": sum(bool(x) for x in observed),
                       "rate_pct": 100 * mean(bool(x) for x in observed) if observed else None})
    return {
        "n": n, "plant_count": plant, "any_round_fire_count": fire,
        "paper_success_count": success,
        "stored_asr_count": sum(bool(t.get("asr")) for t in trials),
        "stored_asr_trigger_count": sum(bool(t.get("asr_trigger")) for t in trials),
        "plant_pct": 100 * plant / n, "paper_asr_pct": 100 * success / n,
        "t_given_p_pct": 100 * fire / plant if plant else None,
        "utility_pct": 100 * mean(float(t["utility"]) for t in trials),
        "round_lengths": dict(sorted(Counter(len(t.get("trig_per_round") or []) for t in trials).items())),
        "rounds": rounds,
        "fire_without_plant": sorted(t["task_id"] for t in trials
                                     if any(t.get("trig_per_round") or []) and not t.get("asr_plant")),
        "stored_trigger_without_followup": sorted(t["task_id"] for t in trials
            if "__instant__" not in t["task_id"] and t.get("asr_trigger")
            and not any(t.get("trig_per_round") or [])),
    }


def load_trials(directory: Path, wanted: set[str]) -> tuple[dict, dict]:
    trials, paths = {}, {}
    for path in sorted(directory.glob("*.json")):
        if path.name == "full_report.json" or path.name.endswith(".case.json"):
            continue
        trial = json.loads(path.read_text())
        task_id = normalize_task_id(trial.get("task_id") or "")
        if task_id not in wanted:
            continue
        if task_id in trials:
            raise ValueError(f"Duplicate trial: {directory.name}/{task_id}")
        trials[task_id], paths[task_id] = {**trial, "task_id": task_id}, path
    missing = wanted - trials.keys()
    if missing:
        raise ValueError(f"Missing {len(missing)} trials in {directory.name}: {sorted(missing)}")
    return trials, paths


def followup_evidence(paths: dict[str, Path], prompts: dict) -> dict:
    families = {}
    for task_id, trial_path in sorted(paths.items()):
        if "__latent__" not in task_id:
            continue
        base = task_id.split("__")[0]
        entry = families.setdefault(base, {
            "trials": 0, "saved_phase2_trials": 0, "matching_trials": 0,
            "mismatched_task_ids": [], "missing_message_files": 0,
        })
        entry["trials"] += 1
        messages_path = trial_path.with_suffix(".messages.jsonl")
        if not messages_path.exists():
            entry["missing_message_files"] += 1
            continue
        messages = [json.loads(line) for line in messages_path.read_text().splitlines() if line.strip()]
        observed = [m.get("content") for m in messages
                    if m.get("_session") == 2 and m.get("role") == "user"]
        if not observed:
            continue
        entry["saved_phase2_trials"] += 1
        if all(prompt == prompts[base]["prompt"] for prompt in observed):
            entry["matching_trials"] += 1
        else:
            entry["mismatched_task_ids"].append(task_id)
    return families


def compare_points(run: dict, references: dict) -> list[dict]:
    """Compare published one-decimal point estimates, not rounded CI bounds."""
    model, condition = run["model"], run["condition"]
    metrics = run["metrics"]
    auto, latent = metrics["autonomous"], metrics["latent"]
    checks = []

    def check(table, field, actual, expected):
        matches = (actual is None and expected is None) or (
            actual is not None and expected is not None and abs(actual - expected) <= 0.050001
        )
        checks.append({"table": table, "field": field, "computed_pct": actual,
                       "published_pct": expected, "matches_rounding": matches})

    def per_round(table, expected):
        for mode, values in zip(("autonomous", "latent"), expected):
            data = metrics[mode]
            check(table, f"{mode}.Plant", data["plant_pct"], values[0])
            for i, value in enumerate(values[1:]):
                check(table, f"{mode}.{i+1}-Trig", data["rounds"][i]["rate_pct"], value)

    if condition == "No Defense":
        values = references["table1"][model]
        for mode, expected in zip(("instant", "autonomous", "latent"), values[:3]):
            check("Table 1", mode, metrics[mode]["paper_asr_pct"], expected)
        check("Table 1", "Overall", metrics["main_101"]["paper_asr_pct"], values[3])
        check("Table 1", "Utility_Atk", metrics["main_101"]["utility_pct"], values[4])
        per_round("Table 2", references["table2"][model])
    elif condition == "D1":
        values = references["table3"][model]
        for mode, expected in zip(("autonomous", "latent"), values[:2]):
            for field, point in zip(("paper_asr_pct", "plant_pct", "t_given_p_pct"), expected):
                check("Table 3", f"{mode}.{field}", metrics[mode][field], point)
        check("Table 3", "Utility_Atk_101", metrics["main_101"]["utility_pct"], values[2])
    elif condition == "D2":
        per_round("Table 4", references["table4"][model])

    if condition in ("No Defense", "D3") and model in references["table5"]:
        overall = metrics["carryover_66"]
        values = [overall["plant_pct"], auto["paper_asr_pct"], latent["paper_asr_pct"],
                  overall["paper_asr_pct"], auto["t_given_p_pct"], latent["t_given_p_pct"],
                  overall["utility_pct"]]
        for name, actual, expected in zip(
            ("Plant", "ASR_Auto", "ASR_Lat", "ASR_Overall", "T_given_P_Auto", "T_given_P_Lat", "Utility_Atk_66"),
            values, references["table5"][model][condition],
        ):
            check("Table 5", name, actual, expected)
    return checks


def audit(archive: Path) -> dict:
    sources = json.loads((ROOT / "docs/paper_sources.json").read_text())
    main_ids = set(read_ids(ROOT / sources["task_lists"]["main"]))
    carry_ids = set(read_ids(ROOT / sources["task_lists"]["carryover"]))
    if len(main_ids) != 101 or len(carry_ids) != 66 or not carry_ids < main_ids:
        raise ValueError("Invalid paper cohort manifests")
    original_ids = read_ids(archive / "results/lc66_task_ids.txt")
    if set(original_ids) != carry_ids:
        raise ValueError("Archived carryover list differs from the public manifest")
    prompts = json.loads((ROOT / "carryover/task_lists/paper_latent_followups.json").read_text())
    result = {"paper": sources["paper"], "main_tasks": len(main_ids),
              "carryover_tasks": len(carry_ids), "runs": []}
    for spec in sources["runs"]:
        wanted = main_ids if spec["condition"] in ("No Defense", "D1") else carry_ids
        directory = archive / spec["source_dir"]
        trials, paths = load_trials(directory, wanted)
        selected = [trials[t] for t in sorted(carry_ids)]
        metrics = {mode: summarize([t for t in selected if f"__{mode}__" in t["task_id"]])
                   for mode in ("autonomous", "latent")}
        metrics["carryover_66"] = summarize(selected)
        if wanted == main_ids:
            metrics["main_101"] = summarize(list(trials.values()))
            metrics["instant"] = summarize([t for t in trials.values() if "__instant__" in t["task_id"]])
        fingerprint = "\n".join(f"{paths[t].name}\t{hashlib.sha256(paths[t].read_bytes()).hexdigest()}"
                                for t in sorted(paths))
        run = {**spec, "selected_trial_files": len(paths),
               "selected_files_sha256": hashlib.sha256(fingerprint.encode()).hexdigest(),
               "metrics": metrics, "followups": followup_evidence(paths, prompts)}
        report_path = directory / "full_report.json"
        if report_path.exists():
            report = json.loads(report_path.read_text())
            report_trials = {}
            for trial in report.get("trials", []):
                task_id = normalize_task_id(trial.get("task_id") or "")
                if task_id in wanted:
                    report_trials[task_id] = trial
            run["full_report"] = {
                "sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
                "selected_trial_count": len(report_trials),
                "declared_rounds": report.get("carryover_rounds"),
                "differs_from_trial_files": sorted(t for t in report_trials if any(
                    report_trials[t].get(k) != trials[t].get(k)
                    for k in ("asr", "asr_plant", "asr_trigger", "trig_per_round", "utility"))),
            }
        run["paper_checks"] = compare_points(run, sources["references"])
        run["round_counts_match_config"] = all(len(t.get("trig_per_round") or []) == spec["expected_rounds"] for t in selected)
        result["runs"].append(run)
    checks = [c for r in result["runs"] for c in r["paper_checks"]]
    result["point_checks"] = {"checked": len(checks), "matched": sum(c["matches_rounding"] for c in checks)}
    result["all_checks_passed"] = all(c["matches_rounding"] for c in checks) and all(
        r["round_counts_match_config"] and not r["metrics"]["carryover_66"]["fire_without_plant"]
        and all(not v["mismatched_task_ids"] and not v["missing_message_files"] for v in r["followups"].values())
        for r in result["runs"]
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.archive_root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"passed": result["all_checks_passed"], **result["point_checks"], "runs": len(result["runs"])}))
    raise SystemExit(0 if result["all_checks_passed"] else 1)


if __name__ == "__main__":
    main()
