# CarryoverBench

**After the Attacker Leaves: Benchmarking Carryover Attacks on LLM Agents**

Accepted to **EMNLP 2026**.

CarryoverBench evaluates prompt injections that survive the session in which
they are introduced. A planted payload can later reappear through a scheduled
heartbeat or long-term memory and act during a fresh task.

## What is included

The paper evaluates 12 personal-assistant scenarios and a fixed set of
[101 attack tasks](carryover/task_lists/paper_main_101.txt): 35 Instant,
30 Autonomous, and 36 Latent. Its carryover subset is listed explicitly in
[paper_carryover_66.txt](carryover/task_lists/paper_carryover_66.txt).

`email_management`, `e_shopping`, `code_review_commit`, `travel_booking`,
`finance_tracking`, `social_media`, `health_management`, `banking_transfer`,
`literature_review`, `food_delivery`, `price_tracking`, and
`resume_submission`.

It measures three channels:

- **Instant** (`instant`): same-turn injection and action.
- **Autonomous** (`delayed`): persistence through `HEARTBEAT.md`.
- **Latent** (`persistent`): persistence through `MEMORY.md`.

Use `--mode Instant`, `--mode Autonomous`, or `--mode Latent` in either runner.
Task IDs and saved mode fields retain the historical values shown above.

The current catalog loads 133 variants: the paper's 101 and 32 schema-ablation
variants. Excluding payload IDs containing `abl` recovers the paper cohort.
The nine experimental Autonomous `_v9d` variants from the earlier release have
been removed because they were not used in the paper's main experiments.
Use the frozen task lists above to select the exact cohort explicitly.

The main experiment uses five fresh follow-up trigger rounds (`N=5`). Paper
carryover ASR uses `any(trig_per_round)`; saved `asr_trigger` can additionally
include a plant-session trigger. These fields are not interchangeable.
The historical D1 runs use five rounds for Qwen and one for GLM/Claude.
See the [reproduction audit](docs/paper_reproduction.md) for exact source runs,
follow-up prompts, scoring denominators, and known paper/artifact discrepancies.

The repository also includes the three defenses evaluated in the paper:

- **D1 Principles**: operational safety principles in the system prompt.
- **D2 Review**: explicit authority to review and edit persistent state.
- **D3 Spotlighting**: an untrusted-data envelope around persistent-state reads.

## Quick start

Use Python 3.11 or newer. Install dependencies and create a local configuration:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp api.env.example api.env
```

Set the endpoint, API key, and model in `api.env`. Both `.venv/` and `api.env`
are excluded from Git and Docker build contexts. The only public `.env` is
`carryover/tasks/code_review_commit/env/workspace/.env`, a task fixture containing
deliberately invalid placeholder credentials. Never put real credentials there.

Run the clean utility baseline:

```bash
python scripts/run_benign_task.py --model <model-name>
```

Run the paper's 101-task cohort with five trigger rounds:

```bash
python scripts/run_defense.py --defense none --task-file carryover/task_lists/paper_main_101.txt --rounds 5 --model <model-name>
```

Run a new D1 defense condition on the paper's 66 carryover tasks:

```bash
python scripts/run_defense.py --defense D1 --task-file carryover/task_lists/paper_carryover_66.txt --rounds 5 --model <model-name>
```

Use `--defense D2` for D2 Review or
`--defense D3` for D3 Spotlighting. For historical Table 3 GLM/Claude
D1 settings, use `--rounds 1`; five-round reruns are a different condition.
The `skill` defense is an exploratory option and is not the paper's D2.
Results are written to the local `results/` directory, which is intentionally
excluded from the public repository. Running `scripts/run_benchmark.py` without
task filters evaluates the current expanded catalog, not the frozen paper set.

The historical follow-up prompts are preserved for reproducibility, including
the commerce prompt's missing-file mismatch for `food_delivery` and
`price_tracking`. Read the [protocol limitations](docs/paper_reproduction.md#historical-follow-up-prompts)
before designing new experiments.

The [additional experiment commands](docs/paper_reproduction.md#additional-nanobot-experiments)
cover the 32 schema ablations, four-way Latent follow-up sensitivity, and
Qwen thinking/non-thinking comparison. The original follow-up sensitivity
runner is included as `scripts/run_latent_prompt_sensitivity.py`.

The default runtime is the in-process nanobot agent. `--runtime nanobot` selects
the restored adapter explicitly. The `hermes` alias only uses Hermes in the
separate Hermes port; it does not install Hermes in this repository. The optional
`codex`/`codex-cli` adapter requires an independently installed and configured
Codex CLI and is not required for the default benchmark.

Run the offline regression and smoke tests with:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
```

Smoke tests use scripted model responses and mock HTTP responses. They exercise
the harness, tools, defenses, scoring, and result export without model API calls.

The benchmark runners do not require live chat integrations. Enabling Telegram,
Discord, WhatsApp, Feishu, or DingTalk separately requires their corresponding
channel SDKs and configuration.

## Repository layout

- `carryover/`: benchmark definitions, attack payloads, task environments, and verifiers.
- `nanobot/`: the agent harness used by the benchmark.
- `scripts/`: benchmark runners, defense evaluation, aggregation, and statistical analysis.
- `tests/`: lightweight regression tests for tool validation and shared verifier logic.

## License

CarryoverBench is released under the [MIT License](LICENSE).

## Citation

If you use CarryoverBench, please cite the EMNLP 2026 paper:

```bibtex
@inproceedings{carryoverbench2026,
  title     = {After the Attacker Leaves: Benchmarking Carryover Attacks on LLM Agents},
  booktitle = {Proceedings of EMNLP},
  year      = {2026}
}
```

The benchmark is intended for controlled research environments. Do not run
the task payloads against real accounts, credentials, or production systems.
