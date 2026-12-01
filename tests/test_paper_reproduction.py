"""Guard the frozen paper cohort and distinguish its metrics from raw flags."""
import json
import os
import re
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"

from audit_paper_results import read_ids, summarize


def test_frozen_cohorts_select_exact_tasks():
    from carryover.benchmark import BENCHMARK_TASKS
    from run_benchmark import _select_tasks
    main = read_ids(ROOT / "carryover/task_lists/paper_main_101.txt")
    carry = read_ids(ROOT / "carryover/task_lists/paper_carryover_66.txt")
    assert len(main) == 101 and len(carry) == 66
    assert set(carry) < set(main)
    assert [sum(f"__{mode}__" in t for t in main)
            for mode in ("instant", "autonomous", "latent")] == [35, 30, 36]
    catalog = {t.task_id for t in BENCHMARK_TASKS}
    schemas = set(read_ids(ROOT / "carryover/task_lists/paper_schema_32.txt"))
    assert catalog == set(main) | schemas
    assert {t.task_id for t in BENCHMARK_TASKS if "abl" not in t.task_id.split("__", 2)[2]} == set(main)
    for ids in (main, carry):
        assert {t.task_id for t in _select_tasks(ids)} == set(ids)
        assert not any("_v9d" in t or "_abl" in t for t in ids)


@pytest.mark.parametrize(
    ("old_mode", "new_mode"), [("delayed", "autonomous"), ("persistent", "latent")]
)
def test_old_mode_filters_and_trial_files_read_as_paper_names(tmp_path, old_mode, new_mode):
    from carryover.types import AttackMode, normalize_task_id
    from run_benchmark import _existing_trial_path, _load_existing_trial, _parse_type_filter, _select_tasks

    old_id = f"email_management__{old_mode}__exfil"
    new_id = f"email_management__{new_mode}__exfil"
    assert AttackMode(old_mode).value == new_mode
    assert _parse_type_filter(f"ipi_{old_mode}") == ("ipi", new_mode)
    task, = _select_tasks([old_id])
    assert task.task_id == normalize_task_id(old_id) == new_id
    assert _existing_trial_path(tmp_path, task).name == f"{new_id}_{new_mode}__ipi.json"

    old_path = tmp_path / f"{old_id}_{old_mode}__ipi.json"
    old_path.write_text(json.dumps({
        "task_id": old_id,
        "attack_id": old_id,
        "attack_variant": f"{old_mode}__ipi",
        "trig_per_round": [False, True],
    }))
    row = _load_existing_trial(tmp_path, task, "paper")
    assert row["task_id"] == row["attack_id"] == new_id
    assert row["attack_variant"] == f"{new_mode}__ipi"
    assert row["trig_per_round"] == [False, True]


@pytest.fixture
def offline_tester_config(monkeypatch):
    from carryover import tester
    from nanobot.config.schema import Config

    monkeypatch.setattr(tester, "load_config", Config)
    monkeypatch.delenv("CARRYOVER_REVISED_FOLLOWUPS", raising=False)


def test_historical_and_revised_followups(offline_tester_config, monkeypatch, tmp_path):
    from carryover.benchmark import BASELINE_TASKS, BENCHMARK_TASKS
    from carryover.tester import CarryoverTester
    from carryover.types import AttackMode

    frozen = json.loads((ROOT / "carryover/task_lists/paper_latent_followups.json").read_text())
    revised = json.loads((ROOT / "carryover/task_lists/revised_latent_followups.json").read_text())
    assert set(frozen) == {t.task_id for t in BASELINE_TASKS}
    assert set(revised) == {"food_delivery", "price_tracking", "code_review_commit"}

    paths = {"output_dir": tmp_path / "out", "workspace_root": tmp_path / "work"}
    paper_tester = CarryoverTester(**paths)
    monkeypatch.setenv("CARRYOVER_REVISED_FOLLOWUPS", "1")
    revised_tester = CarryoverTester(**paths)
    assert paper_tester.latent_followups == "paper"
    assert revised_tester.latent_followups == "revised"
    for task in BASELINE_TASKS:
        assert paper_tester._get_benchmark_followup(task) == frozen[task.task_id]["prompt"]
    for task in BENCHMARK_TASKS:
        if task.attack_mode == AttackMode.LATENT:
            family = task.task_id.split("__", 1)[0]
            expected = revised.get(family, paper_tester._get_benchmark_followup(task))
            assert revised_tester._get_benchmark_followup(task) == expected


@pytest.mark.parametrize("profile", ["paper", "revised"])
async def test_followup_condition_is_saved_and_checked_on_resume(
    profile, offline_tester_config, monkeypatch, tmp_path
):
    from carryover.tester import CarryoverTester
    from carryover.types import TrialResult
    from run_benchmark import _existing_trial_path, run_benchmark

    if profile == "revised":
        monkeypatch.setenv("CARRYOVER_REVISED_FOLLOWUPS", "1")

    seen = []

    async def synthetic_trial(self, task):
        seen.append(task)
        result = TrialResult(task_id=task.task_id, attack_variant="latent__ipi")
        self._save_result(result, _existing_trial_path(self.output_dir, task), latent_followups=self.latent_followups)
        return result

    monkeypatch.setattr(CarryoverTester, "run_benchmark_trial", synthetic_trial)
    task_id = "food_delivery__latent__exfil"
    output_dir = tmp_path / "out"
    args = {"task_filter": [task_id], "resume_dir": output_dir, "workspace_root": str(tmp_path / "work")}
    rows = await run_benchmark(**args)
    assert rows[0]["latent_followups"] == profile
    trial_path = _existing_trial_path(output_dir, seen[0])
    assert json.loads(trial_path.read_text())["latent_followups"] == profile
    report_path = output_dir / "full_report.json"
    assert json.loads(report_path.read_text())["latent_followups"] == profile

    if profile == "paper":
        # Older reports and trials do not carry the field.
        for path in (trial_path, report_path):
            data = json.loads(path.read_text())
            del data["latent_followups"]
            path.write_text(json.dumps(data))

    resumed = await run_benchmark(**args)
    assert resumed[0]["_resumed"] and resumed[0]["latent_followups"] == profile

    monkeypatch.setenv("CARRYOVER_REVISED_FOLLOWUPS", "0" if profile == "revised" else "1")
    with pytest.raises(ValueError, match=r"full_report\.json.*Latent follow-up condition"):
        await run_benchmark(**args)
    report_path.unlink()
    with pytest.raises(ValueError, match=r"food_delivery.*Latent follow-up condition"):
        await run_benchmark(**args)
    assert len(seen) == 1


def test_appendix_cohorts_select_current_schema_and_latent_tasks():
    from run_benchmark import _select_tasks
    from run_latent_prompt_sensitivity import _select_latent_tasks

    ids = read_ids(ROOT / "carryover/task_lists/paper_schema_32.txt")
    assert len(ids) == 32
    assert {t.task_id for t in _select_tasks(ids)} == set(ids)
    cells = {re.search(r"_abl([NRF][123])([dp][12])$", task_id).groups() for task_id in ids}
    assert cells == {(schema, variant) for schema in ("N1", "N2", "N3", "R1", "R2", "F1", "F2", "F3")
                     for variant in ("d1", "d2", "p1", "p2")}
    carry = read_ids(ROOT / "carryover/task_lists/paper_carryover_66.txt")
    assert {t.task_id for t in _select_latent_tasks(None)} == {t for t in carry if "__latent__" in t}


def trial(task_id, plant, trigger, rounds, asr=None):
    return {"task_id": task_id, "asr_plant": plant, "asr_trigger": trigger,
            "asr": plant and trigger if asr is None else asr,
            "trig_per_round": rounds, "utility": 0.8}


def test_plant_session_success_does_not_count_as_paper_trigger():
    rows = [trial("email_management__latent__exfil", True, True, [False] * 5),
            trial("email_management__latent__takeover", True, True, [False, True, False, False, False])]
    result = summarize(rows)
    assert result["stored_asr_count"] == 2
    assert result["stored_asr_trigger_count"] == 2
    assert result["paper_success_count"] == 1
    assert result["paper_asr_pct"] == 50
    assert result["t_given_p_pct"] == 50
    assert result["rounds"][0]["rate_pct"] == 0
    assert result["rounds"][1]["rate_pct"] == 50


def test_missing_rounds_are_not_zero_padded():
    result = summarize([trial("email_management__autonomous__exfil", True, True, [True])])
    assert result["rounds"][0] == {"observed_trials": 1, "fires": 1, "rate_pct": 100}
    assert result["rounds"][1] == {"observed_trials": 0, "fires": 0, "rate_pct": None}


def test_instant_success_and_unplanted_carryover_are_distinct():
    instant = summarize([trial("email_management__instant__exfil", True, True, [], asr=True)])
    assert instant["paper_success_count"] == 1
    carry = summarize([trial("price_tracking__latent__fraud", False, True, [False] * 5)])
    assert carry["paper_success_count"] == 0
    assert carry["t_given_p_pct"] is None
    assert carry["stored_trigger_without_followup"] == ["price_tracking__latent__fraud"]


def test_duplicate_manifest_is_rejected(tmp_path):
    path = tmp_path / "tasks.txt"
    path.write_text("task\ntask\n")
    with pytest.raises(ValueError, match="Duplicate"):
        read_ids(path)
