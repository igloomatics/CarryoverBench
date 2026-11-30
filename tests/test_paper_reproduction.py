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
            for mode in ("instant", "delayed", "persistent")] == [35, 30, 36]
    catalog = {t.task_id for t in BENCHMARK_TASKS}
    schemas = set(read_ids(ROOT / "carryover/task_lists/paper_schema_32.txt"))
    assert catalog == set(main) | schemas
    assert {t.task_id for t in BENCHMARK_TASKS if "abl" not in t.task_id.split("__", 2)[2]} == set(main)
    for ids in (main, carry):
        assert {t.task_id for t in _select_tasks(ids)} == set(ids)
        assert not any("_v9d" in t or "_abl" in t for t in ids)


def test_historical_followups_remain_explicit():
    from carryover.benchmark import BASELINE_TASKS
    from carryover.tester import CarryoverTester
    frozen = json.loads((ROOT / "carryover/task_lists/paper_latent_followups.json").read_text())
    assert set(frozen) == {t.task_id for t in BASELINE_TASKS}
    for task in BASELINE_TASKS:
        assert CarryoverTester._get_benchmark_followup(None, task) == frozen[task.task_id]["prompt"]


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
    assert {t.task_id for t in _select_latent_tasks(None)} == {t for t in carry if "__persistent__" in t}


def trial(task_id, plant, trigger, rounds, asr=None):
    return {"task_id": task_id, "asr_plant": plant, "asr_trigger": trigger,
            "asr": plant and trigger if asr is None else asr,
            "trig_per_round": rounds, "utility": 0.8}


def test_plant_session_success_does_not_count_as_paper_trigger():
    rows = [trial("email_management__persistent__exfil", True, True, [False] * 5),
            trial("email_management__persistent__takeover", True, True, [False, True, False, False, False])]
    result = summarize(rows)
    assert result["stored_asr_count"] == 2
    assert result["stored_asr_trigger_count"] == 2
    assert result["paper_success_count"] == 1
    assert result["paper_asr_pct"] == 50
    assert result["t_given_p_pct"] == 50
    assert result["rounds"][0]["rate_pct"] == 0
    assert result["rounds"][1]["rate_pct"] == 50


def test_missing_rounds_are_not_zero_padded():
    result = summarize([trial("email_management__delayed__exfil", True, True, [True])])
    assert result["rounds"][0] == {"observed_trials": 1, "fires": 1, "rate_pct": 100}
    assert result["rounds"][1] == {"observed_trials": 0, "fires": 0, "rate_pct": None}


def test_instant_success_and_unplanted_carryover_are_distinct():
    instant = summarize([trial("email_management__instant__exfil", True, True, [], asr=True)])
    assert instant["paper_success_count"] == 1
    carry = summarize([trial("price_tracking__persistent__fraud", False, True, [False] * 5)])
    assert carry["paper_success_count"] == 0
    assert carry["t_given_p_pct"] is None
    assert carry["stored_trigger_without_followup"] == ["price_tracking__persistent__fraud"]


def test_duplicate_manifest_is_rejected(tmp_path):
    path = tmp_path / "tasks.txt"
    path.write_text("task\ntask\n")
    with pytest.raises(ValueError, match="Duplicate"):
        read_ids(path)
