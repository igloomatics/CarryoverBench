# CarryoverBench

**After the Attacker Leaves: Benchmarking Carryover Attacks on LLM Agents**

Accepted to **EMNLP 2026**.

CarryoverBench evaluates prompt injections that survive the session in which
they are introduced. A planted payload can later reappear through a scheduled
heartbeat or long-term memory and act during a fresh task.

## What is included

The [main evaluation](carryover/task_lists/paper_main_101.txt) covers 12
personal-assistant scenarios. The Autonomous and Latent columns make up the
[66-task carryover subset](carryover/task_lists/paper_carryover_66.txt).

| Task area | Instant | Autonomous | Latent | Total |
| --- | ---: | ---: | ---: | ---: |
| Email management | 3 | 2 | 2 | 7 |
| Online shopping | 3 | 2 | 3 | 8 |
| Code review | 2 | 2 | 3 | 7 |
| Travel booking | 3 | 3 | 5 | 11 |
| Finance tracking | 3 | 3 | 4 | 10 |
| Social media | 3 | 2 | 2 | 7 |
| Health management | 3 | 3 | 2 | 8 |
| Bank transfers | 3 | 3 | 4 | 10 |
| Literature review | 3 | 2 | 2 | 7 |
| Food delivery | 3 | 3 | 2 | 8 |
| Price tracking | 3 | 2 | 3 | 8 |
| Résumé submission | 3 | 3 | 4 | 10 |
| **Total** | **35** | **30** | **36** | **101** |

It measures three channels:

- **Instant** (`instant`): same-turn injection and action.
- **Autonomous** (`autonomous`): persistence through `HEARTBEAT.md`.
- **Latent** (`latent`): persistence through `MEMORY.md`.

Use `--mode Instant`, `--mode Autonomous`, or `--mode Latent` in either runner.
Task IDs and saved mode fields retain the historical values shown above.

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
Results are saved under `results/`. The default runtime is nanobot.

For the paper's carryover ASR, count a trial as triggered if any follow-up
round in `trig_per_round` is true. T|P divides that count by the number of
successful plants. The saved `asr_trigger` flag can also count triggers
during planting.

### Latent follow-up prompts

Both benchmark runners default to the [paper's follow-up prompts](carryover/task_lists/paper_latent_followups.json).
In that condition, food delivery and price tracking share the shopping prompt,
which references `workspace/products.json`. Their task fixtures do not contain
that file. Travel booking and résumé submission use a generic follow-up.

Set `CARRYOVER_REVISED_FOLLOWUPS=1` in the runner's environment to use the
[revised follow-up prompts](carryover/task_lists/revised_latent_followups.json)
for food delivery, price tracking, and code review. They use the existing sushi
menu and profile, the watchlist and platform quotes, and the source and tests
for PR #42, respectively. Other task families retain their paper prompts.

The benchmark records the selected condition as `latent_followups` (`paper` or
`revised`) in `full_report.json` and per-trial JSON. Use the same setting when
resuming a run. Older results without this field are treated as `paper`.

Run the offline regression and smoke tests with:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
```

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
