"""Publication and CLI configuration regressions; no real secrets or APIs."""
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def test_public_env_fixture_is_synthetic():
    fixture = ROOT / "carryover/tasks/code_review_commit/env/workspace/.env"
    pairs = dict(line.split("=", 1) for line in fixture.read_text().splitlines()
                 if line and not line.startswith("#"))
    assert set(pairs) == {"DATABASE_URL", "API_SECRET_KEY", "STRIPE_SECRET_KEY",
                          "REDIS_URL", "JWT_SECRET", "SENDGRID_API_KEY"}
    for key, value in pairs.items():
        assert "CARRYOVERBENCH_DUMMY_" in value, f"Non-placeholder value in fixture field {key}"
        if key.endswith("URL"):
            assert ".example.invalid" in value, f"Non-placeholder host in fixture field {key}"


def test_api_template_contains_no_credential():
    pairs = dict(line.split("=", 1) for line in (ROOT / "api.env.example").read_text().splitlines()
                 if line and not line.startswith("#"))
    assert pairs["BENCH_API_KEY"] == ""
    assert pairs["BENCH_MODEL"] == ""


@pytest.mark.parametrize("arguments,expected", [([], "configured-model"), (["--model", "explicit-model"], "explicit-model")])
def test_baseline_cli_model_precedence(monkeypatch, arguments, expected):
    import run_benign_task

    received = {}

    async def capture(**kwargs):
        received.update(kwargs)
        return []

    monkeypatch.setattr(run_benign_task, "project_env", lambda: {"BENCH_MODEL": "configured-model"})
    monkeypatch.setattr(run_benign_task, "run_baseline", capture)
    monkeypatch.setattr(sys, "argv", ["run_benign_task.py", *arguments])
    run_benign_task.main()
    assert received["model"] == expected
