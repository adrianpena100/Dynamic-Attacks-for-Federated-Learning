# Session handoff (written 2026-12-03, end of the demo-preparation session)

Read this first in a new session. Do not repeat the audit or re-explain the framework. Standing rules at the bottom.

## 1. Vision (how the researcher uses the framework)
A testbed for studying whether federated-learning defenses survive adaptive adversaries: fixed, adaptive (bandit) and stacked attacks, plus *which* clients are malicious over time (sticky / churn / per-round random cohorts). Core thesis claim: single-attack evaluation overestimates robustness.
Intended workflow, all through one file and one command:
1. Edit a TOML (`experiments/*.toml`; lists = sweep axes): dataset, model, clients, rounds, defense (+ `[defense.overrides.<name>]`), attack preset, cohort selection, optional adaptive selector.
2. Run one command: `./run.sh experiments/<file>.toml`.
3. Receive: per-run logs/metrics/CSVs, effective config with provenance, per-run `report.html` (charts, heatmaps with values, client / round / raw-data explorers), experiment `index.html`, SQLite database records, knowledge-base (205 papers) + MITRE ATLAS findings, and an optional (paid, off by default) agent analysis. Matched clean baselines are added automatically.
Language rule: results are "candidate vulnerability / observed weakness / needs more seeds"; never "novel vulnerability discovered".

## 2. What was done (all phases, high level)
Earlier phases (complete, in `docs/remediation/REMEDIATION.md`, `docs/AUDIT_2026-12-02.md`, `docs/CAPABILITIES.md`): audit, remediation H1-H12, KB/ATLAS audit, agent tools, DB repair, effective_config.
Finishing phase (2026-12-03):
- Per-strategy parameter registry `pytorchexample/strategy_params.py`, per-defense overrides, shared trust layer `pytorchexample/trust_config.py` (strength 1.0, floor 0.0, warmup 0), commented reference `pyproject.toml` (117 declared settings).
- Fixes: execution CSV uses logical client numbers; QFedAvg constructor bug for Flower 1.25; fixed layering now requires an explicit `layered_attacks` list; Krum-family assumed-malicious resolution recorded as explicit / auto-resolved / derived-from-ground-truth; FEMNIST default evaluation = held-out writers (`femnist_heldout_fraction` 0.1, 0 = legacy); backdoor ASR v2 (triggered rate, no-trigger rate, adjusted gap) shared via `scripts/asr_common.py`.
- New logging: round-0 evaluation, per-layer execution columns + `round_status`, defense detection metrics, confusion matrices, warnings.
- One-command staged workflow (`scripts/run_experiment.py`: runs -> index.html -> database -> findings -> optional agent; `stage_status.json`, `--resume`, `--stages-only`, `--dry-run`, `--yes`). 7 verified examples in `experiments/examples/`.
- DB: new tables/columns (`round0_evaluation`, `round_execution`, `run_provenance`, `defense_detection`, `confusion_matrix`, `runtime_warnings`...), corrupt-row accounting, matched-pair baseline comparisons.
- Demo preparation: `experiments/demo.toml`, `docs/DEMO_GUIDE.md`, preserved results in `demo/`.
- report.html upgrade (`scripts/report_explorer.py`, wired in `scripts/generate_html_report.py`): value heatmaps (class x round, client x round, client x class data split, FLRAM weight/trust/norm per client), participation + execution tables, defense-vs-ground-truth, malicious weight share, bandit rewards, three interactive explorers (inspect one client, inspect one round / confusion matrix, browse raw data with per-column filters, sorting, search, clear), a full "Files behind this report" list. Clean baselines hide attacker-only sections. Tests: `tests/test_report_explorer.py`; `tests/test_html_report.py` now only forbids external `<script src>`.

## 3. Decisions to keep
- FEMNIST default stays held-out writers; auto-resolution of defense assumption kept but its origin is logged.
- Fixed layering needs an explicit component list; phase mode + layering is rejected.
- Trust layer applies only to foolsgold / flram / mab-rfl / fltrust-framework. MAB-RFL is a custom reputation weighting, not the published algorithm. FLTrust `framework` vs `faithful` not comparable.
- Interactive report parts use inline JS (no libraries, no network); static SVG sections work without JS. Editor preview panes may block JS: open in Chrome/Safari.
- Demo database is scratch (`demo/demo.sqlite`), never the research DB.

## 4. Capabilities (see `docs/CAPABILITIES.md`, `docs/QUICKSTART.md`, `pyproject.toml` for the complete list)
Defenses: fedavg, fedavgm, fedprox, qfedavg, fedadagrad/adam/yogi, fedmedian, fedtrimmedavg, krum, multikrum, bulyan, foolsgold, flram, mab-rfl, fltrust. Plug-in defenses via `defenses/` (`@register_defense`).
Attacks: gaussian_noise, sign_flip, alie, mean_shift (update); label_flip, backdoor (data). Modes: phase, weighted_random, adaptive (epsilon-greedy bandit, reward source client|server). Layering: single, fixed, sample_k. Cohorts: sticky, sticky_k, churn, per_round_random. Datasets: MNIST, FEMNIST, CIFAR-10/100, text/tabular (audio scaffold). Models: simple-cnn, resnet18.

## 5. Verification results (final run, 2026-12-03)
- `scripts/verify_framework.py`: PASS 29, PARTIAL 1 (KB/ATLAS audit warnings `metadata_url`, `atlas_weak_links`), NOT APPLICABLE 1 (CUDA), NOT IMPLEMENTED 1 (multi-seed confidence intervals), SKIPPED 1 (live paid agent call), 0 failures; 3109 s. Saved: `docs/remediation/verify_framework_final_2026-12-03.log` and `.json` (copied from `/tmp/h13/`, which may vanish).
- Unit tests: 558 passed inside that harness; after the report changes the full suite was re-run: **560 passed** (`../myenv/bin/python -m pytest tests -q -p no:cacheprovider`).
- Demo experiment: 6 runs finished, DB ingestion ok, 4 findings. Report explorers were checked in headless Chrome (screenshots; scripted filter test: client 6 -> 3 of 5 rounds, `trust_score>0.5` -> 8 of 50 rows, sort and clear work). Only the FLRAM adaptive report was inspected visually; the other five were regenerated without error.
- No verification process is running now. Nothing from this session was left in the background.

## 6. Unfinished / known limitations / unverified
- Not verified: CUDA/GPU; live agent call (paid, needs `ANTHROPIC_API_KEY`, `agent = true` or `--live`); behaviour of `run_thesis_sweep.sh` regarding `report.html` (not touched); a fresh `run.sh` after the last report changes (shared code path, not re-run end to end).
- Not implemented: defense composition; multi-seed CIs in the DB; bandit reward attribution to stack components; ALIE/mean_shift overwrite earlier update layers (logged); phase+layering unsupported.
- Demo is a software demonstration (MNIST, 10 clients, 5 rounds, one seed). Backdoor ASR is about 0 there; do not showcase it. Findings are preliminary.
- Research gaps from CLAUDE.md still open: FEMNIST baseline re-run, 3+ seeds, MNIST clean baselines, fixed-primitive controls, 100-200 rounds, IID controls.
- `docs/remediation/REMEDIATION.md` has the finishing-phase section; it does not yet mention the report explorer (this file does).
- Optional idea: render the last-round confusion matrix as static SVG so sandboxed previews show something without JS.

## 7. Repository state
Branch main, nothing staged or committed this session (index only has the pre-existing staged delete of `sweep_run.log`). About 96 changed/untracked paths: modified core files (`pytorchexample/*`, `scripts/*`, `db/*`, `pyproject.toml`, `run.sh`, docs) and many untracked new ones (`experiments/`, `demo/`, `defenses/`, `scripts/report_explorer.py`, `scripts/run_experiment.py`, `scripts/experiment_plan.py`, `scripts/verify_framework.py`, `scripts/asr_common.py`, `pytorchexample/strategy_params.py`, `trust_config.py`, `effective_config.py`, new tests, `docs/DEMO_GUIDE.md`, `docs/SESSION_HANDOFF.md`, `docs/remediation/`). Review with `git status` and `git diff --stat`. Historical `logs/` and `db/dynamic_fl.sqlite` were not modified.
Old Flower processes (FLTrust FEMNIST runs started 2026-04-07 and 2026-05-01, pids 3606/3613/3693/78612/78613/78652) are visible in `pgrep`. They are not from this session; I did not touch them (rule: never interfere with running experiments).

## 8. Commands (repo root; Python = `../myenv/bin/python`)
- Plan only: `./run.sh experiments/demo.toml --dry-run`
- Demo run (about 6 min): `DYNAMIC_FL_EXPERIMENTS_DIR=demo/runs ./run.sh experiments/demo.toml --yes` (writes `database = demo/demo.sqlite` named in the TOML)
- Any experiment: `./run.sh experiments/<file>.toml [--dry-run] [--yes] [--resume <folder>] [--stages-only]`; default output `logs/experiments/<name>__<timestamp>/`
- Template / examples: `experiments/template.toml`, `experiments/examples/*.toml`, presets `experiments/presets/{attacks,defenses}.toml`
- Preflight only: `./run.sh --preflight`; single run from pyproject: `./run.sh --single`
- Legacy sweep: `run_thesis_sweep.sh` (never use `docs/thesis_sweeps.conf` for pilots)
- Verification: `../myenv/bin/python scripts/verify_framework.py --json out.json` (about 52 min); tests: `../myenv/bin/python -m pytest tests -q -p no:cacheprovider`
- Re-render one report: `../myenv/bin/python scripts/generate_html_report.py <run_dir>`
- Agent dry run (free): `../myenv/bin/python scripts/agent_analyze.py --db demo/demo.sqlite --question "Summarise the demo experiment"`; KB/ATLAS audit: `../myenv/bin/python scripts/kb_audit.py`
- DB peek: `sqlite3 -header demo/demo.sqlite "select strategy,scenario,status,round(mean_drop_pp,1) from findings"`
- Never run `db/validate.py` after real ingestion; never use `scripts/query_run.py` for the demo (defaults to the live DB).

## 9. Demo artifacts (preserved, do not delete)
- Config: `experiments/demo.toml` (MNIST, dirichlet 0.5, simple-cnn, 5 rounds, 10 clients; multikrum + flram; presets fixed-alie and mab-churn; malicious 0.3, churn 0.5, client-reward bandit).
- Results: `demo/runs/demo__2026-12-03_02-45-52/` (`index.html`, `findings.json`, `runs.csv`, `stage_status.json`, `experiment.toml`, six run folders each with `report.html`). Scratch DB `demo/demo.sqlite` (+ `-wal`/`-shm` files), log `demo/demo_run.log`.
- Best report to show: `mab-churn__flram__...02-49-55-396/report.html` (scroll to "Inspect one client", "Inspect one round", "Browse the raw data"). Also `mab-churn__multikrum__...02-47-27-284/report.html`.
- Guide: `docs/DEMO_GUIDE.md` (15-20 min walkthrough, 5-min version, what not to show, fallback).
- Demo results to quote carefully: fixed-alie drops ~86-88 pp for both defenses; mab-churn drops 84.7 pp MultiKrum, 0.8 pp FLRAM; single seed, 5 rounds, no conclusions.

## 10. Demo checklist for later today
1. Open `experiments/demo.toml` in the editor; `index.html` and the two reports in a real browser (not a preview pane).
2. Walk `docs/DEMO_GUIDE.md` sections in order; say up front it is a software demonstration.
3. Avoid: backdoor ASR, `db/dynamic_fl.sqlite`/`logs/` historical data, empty files (trust files for MultiKrum, detection for FLRAM, bandit files outside mab-churn), the live agent call, any novelty claim.
4. If a live run misbehaves, use the preserved results; nothing needs re-running.

## 11. Standing rules
Never kill or disturb running experiments; no full sweeps unless asked; no paid API calls without authorization; do not delete/move/overwrite results or migrate the live DB; do not stage/commit unless asked; conservative research language; keep `docs/CAPABILITIES.md` current; verify features by small real runs with scratch DBs.
