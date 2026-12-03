# dynamic_fl Capabilities

A living inventory of what this framework can do, how it is configured, and what is planned.
**Update this file whenever a capability, config format, entry point, or default changes**, and add a line to the
change log at the bottom.

Status legend:
- ✅ Code-verified: read in the source, imported, or covered by tests when last checked (not necessarily run end to end)
- 📄 Documented: stated in CLAUDE.md or pyproject.toml comments, not re-checked
- ⚠ Known issue or gotcha
- 🛠 Planned, not built yet

Last full audit: 2026-12-02.

## 1. Entry points

| Command | What it does | Status |
|---|---|---|
| `./run.sh` | One run using `pyproject.toml` defaults, then the analysis chain: post-run analysis, DB ingest, ATLAS report, notebook, LLM analysis (`CALL_LLM_ANALYSIS=0` skips the LLM step) | ✅ |
| `./run.sh <overrides>` | Same, with `--run-config "key=value ..."` style overrides passed through | ✅ |
| **`./run.sh experiments/<file>.toml [--dry-run] [--yes] [--resume DIR]`** | **Experiment mode (new).** One TOML, many runs: lists become a sweep, a clean baseline is added per defense/seed, every run is pre-flight checked, the run count is shown (asks before more than 12 runs unless `--yes`), each run gets a `report.html`, and the experiment gets an `index.html`. Output: `logs/experiments/<name>__<timestamp>/`. Launcher: `scripts/run_experiment.py` | ✅ run end to end (6 runs, see section 7). Not yet run with FEMNIST/ResNet-18 or with 3+ seeds |
| `./run.sh --preflight [--run-config "..."]` | Check only: prints what the run would use (modality, classes, model, partitioner, defense, attack) and stops with a clear error on bad combinations. Trains nothing | ✅ |
| `scripts/preflight.py` | The checker behind it. Read-only, no data download for registered datasets. Also runs automatically before every `./run.sh` run (skip with `SKIP_PREFLIGHT=1`) | ✅ |
| `./run_thesis_sweep.sh --name X ...` | Strategies x scenarios x seeds from a `.conf` file. Adds a clean baseline per strategy. Writes `sweep_settings.csv` and `sweep_summary.txt`. Optional `--llm-analysis` | ✅ Default conf is now the tracked pilot `docs/vulnerability_pilot_once.conf` (8 defenses x (1 attacked + 1 clean) = 16 runs). Thesis sweep: `--sweeps-file docs/fixed_vs_mab_sweep.conf` |
| `scripts/run_simulation_and_log.py` | The runner both scripts call. Wraps `flwr run` and writes one folder per run under `logs/` | ✅ |
| `dynamic-fl-dashboard` | FastAPI dashboard (optional extra `.[dashboard]`). Launches `./run.sh` only, so it does not show sweeps | ✅ imports; server not started |
| `slurm/submit_all.sh` | Submits one HPC job per strategy per seed. CIFAR-100 script is not wired into it | ✅ |
| `sync_from_hpc.sh` | rsync sweep logs from the HPC (username and host hardcoded) | ✅ |

**Python environment.** `run.sh` and `run_thesis_sweep.sh` pick their interpreter with `scripts/resolve_python.sh`, in this
order: `DYNAMIC_FL_PYTHON` (explicit override), `../myenv/bin/python`, `./.venv/bin/python`, then `python3` on PATH. The
chosen interpreter must be able to `import flwr`, otherwise the script stops and prints how to install
(`pip install -r requirements.txt`) or how to override. Example: `DYNAMIC_FL_PYTHON=/path/to/python ./run.sh`.

## 2. How things are configured today

| Use | Where settings live | Status |
|---|---|---|
| Single run | `pyproject.toml` (`[tool.flwr.app.config]`, `[tool.flwr.attack*]`) plus CLI `--run-config`. **Stays the single-run config.** | ✅ |
| **Multi-run experiment (new)** | `experiments/*.toml`, see section 2b. Start from `experiments/template.toml` | ✅ |
| Sweep (old way) | Pipe-delimited `.conf` with 12 positional fields, plus script flags, via `run_thesis_sweep.sh`. Still works, unchanged | ✅ |
| Per-defense knobs | Experiment mode: `experiments/presets/defenses.toml` (editable). Old sweep script: still 15 hardcoded `if` blocks | ✅ new / ⚠ old |
| Evaluation settings | Single run and experiment mode use the `pyproject.toml` defaults (`fraction-evaluate=1.0`, no central-eval cap) unless you set `fraction_evaluate` / `max_central_eval_examples` in `[training]`. The old sweep script still forces `0.1` and `5000` | ⚠ old sweep results are not directly comparable to new runs unless you set those two |

### 2b. Experiment file reference (`experiments/*.toml`)

Write one value, or a **list to sweep**. Lists are combined (3 defenses x 2 attacks x 3 seeds = 18 attacked runs, plus 9 clean baselines).

| Section | Keys (friendly name -> pyproject key) |
|---|---|
| `[experiment]` | `findings` (default true: literature + ATLAS comparison, free), `agent` (default **false**; paid model analysis through the nine read-only agent tools, needs `ANTHROPIC_API_KEY` and `agent_model`; skipped with a clear status when either is missing), `agent_model`, `agent_question`; each stage's status is written to `stage_status.json`. Also: `name`, `seeds` (list), `baselines` (default true), `federation` (optional profile), `timeout_minutes` (default 0 = no limit; a run over the limit is stopped and recorded as failed, and the experiment moves on), `retries` (default 0; extra attempts for a failed or timed-out run, failed attempts keep their logs as `__FAILED_attemptN__` folders), `png_graphs` (default false: skips the ~48 PNG charts per run, since `report.html` replaces them; true restores them), `database` (`true` = store in `db/dynamic_fl.sqlite` after the run, `false` = logs only, or a path to your own `.sqlite`; default true. `quick-test.toml` sets false) |
| `[data]` | `dataset`, `partitioner` (iid / dirichlet / natural), `alpha` -> `dirichlet-alpha`, `data_seed`, `modality`, `subset` |
| `[model]` | `name` -> `model` (`auto`, `simple-cnn`, `resnet18`). Checked against the data type |
| `[training]` | `rounds`, `clients` (also sets the number of simulated clients), and any other pyproject key with underscores, e.g. `local_epochs`, `learning_rate`, `batch_size`, `fraction_evaluate` |
| `[defense]` | `name` (list to compare defenses, each evaluated independently; composing defenses is not implemented), shared trust settings `trust_strength` / `trust_min_weight` / `trust_warmup_rounds` / `trust_level`, `assumed_malicious_fraction`, `fltrust_variant`, `params` (plugin defenses). **`[defense.overrides.<name>]`**: per-defense settings by their pyproject names with `_` for `-` (e.g. `trimmed_beta`, `flram_min_score`, `proximal_mu`); only settings that defense reads are accepted (see `pytorchexample/strategy_params.py`), values are range-checked before any run, and they never reach other defenses. Defaults for experiment files come from `experiments/presets/defenses.toml` |
| `[attack]` | `preset` (list; names from `experiments/presets/attacks.toml`, or `none`), `malicious_fraction`, `start_round` (delayed onset), `end_round`. **Cohort scheduling:** `selection` (sticky / churn / per_round_random), `churn_fraction`, `churn_min_replace`, `cooldown_rounds`, `sticky_rounds`. **Bandit:** `epsilon`, `reward_source` (client / server), `window`, `patience`, `burn_in_rounds`, `min_delta`, `metric`, `goal`, `target`. **Attack set and strength:** `arms = ["sign_flip", "alie"]` (the bandit's choices; a list of lists sweeps arm sets), `weights = { alie = 3 }`, `params = { sign_flip = { alpha = 2.0 } }`, `layering` / `layers` / `layered_k`. Any other `attack-*` key of `pyproject.toml` works too: write it with underscores and no prefix (e.g. `intensity_ramp_mode`). Every value can be a list to sweep. A bad value (unknown attack, epsilon above 1, a misspelled parameter) is an error before anything runs |
| `[advanced.run_config]` | Raw pyproject keys, applied to every run of the experiment. A defense-specific key here must be read by at least one defense of the experiment, else it is an error. `[defense.overrides.*]` wins over it for its own defense |

Attack presets (dashed names): `fixed-gaussian-noise`, `fixed-sign-flip`, `fixed-alie`, `fixed-mean-shift`, `fixed-label-flip`, `fixed-backdoor` (one attack, same malicious clients every round) and `mab-sticky`, `mab-churn`, `mab-random` (epsilon-greedy bandit picks the attack each round; the suffix is how malicious clients are chosen). Add your own by adding a section to `attacks.toml`.

Checked before anything launches: unknown sections, unknown presets, keys pyproject cannot override, duplicate run labels, then the full pre-flight check on every distinct run.

How seeds work: `seeds` sets `attack-seed`, which seeds Python, NumPy and torch (model initialization and attack randomness). The data split uses `data-seed` (default 42), so it stays the same across seeds unless you change it.

Output folder: `runs.csv` (one row per run, written as each finishes), `experiment.toml` (copy of your settings), `index.html` (damage matrix of defense x attack in percentage points against the matched clean baseline, with mean and sample SD across seeds when there are 2+, plus a table of every run), and one folder per run with its own `report.html`. Failed runs keep their folder, named `...__FAILED__...`, and the error shows the last log line. `--resume <folder>` skips finished runs.

Known limits: no per-run timeout or retry (the old sweep script had both), so a hung run needs Ctrl+C and then `--resume`. Experiment folders use a different layout from the old per-defense sweep folders, so `db/ingest.py` has not been checked against them yet (part of the database step).

## 3. Defenses (aggregation strategies)

All are wrapped with `AttackInjectedStrategyMixin` so attacks can be injected. Dispatch is an `if/elif` chain in
`pytorchexample/server_app.py` `main()` (✅).

| Defense | Source | Thesis study |
|---|---|---|
| FedAvg, FedAvgM, FedProx, QFedAvg, FedAdagrad, FedAdam, FedYogi | Flower built-ins | Not part of the 6-defense study |
| FedMedian, FedTrimmedAvg (`trimmed-beta`) | Flower built-ins | Yes |
| Krum, Multi-Krum, Bulyan | Flower built-ins | Multi-Krum yes. Bulyan excluded (cannot tolerate 25% malicious at 100 clients) |
| FoolsGold, FLRAM | Custom in `server_app.py` | Yes |
| MAB-RFL | Custom. A "MAB-RFL-inspired" reputation weighting, **not** a reimplementation of Wan et al. 2022 | Yes |
| FLTrust | Custom in `server_app.py` | Excluded |

**Adding your own defense (new):** drop a file in `defenses/`, decorate a class with `@register_defense("my-defense")`, then use `[defense] name = "my-defense"`. The easy route is to subclass `WeightedDefense` (`pytorchexample/defense_api.py`) and implement one method, `client_weights(server_round, clients) -> {client_id: weight 0..1}`; it gets each client's update norm, flat update vector and example count, and its weights are logged so the trust charts work. Any other flwr `FedAvg` subclass also works if you override `aggregate_train` yourself. Attacks are injected automatically (the registry wraps the class with the attack mixin). Optional settings: `[defense] params = { clip_factor = 1.5 }` in an experiment file, or `defense-params = "clip_factor=1.5"` in `pyproject.toml` (key=value pairs, no spaces, because Flower's run-config parser rejects quotes). Working example: `defenses/example_norm_weighted_mean.py` (`norm-weighted-mean`). Built-in names cannot be reused. A plugin that fails to import is reported by the pre-flight check and stops the run with the error. A custom defense gets status `no_kb_coverage` in findings (no literature entry, so no novelty claim). Built-in defenses still use the original `elif` chain, unchanged.

## 4. Attacks

| Capability | Options | Status |
|---|---|---|
| Primitives | `gaussian_noise`, `sign_flip`, `alie`, `mean_shift` (update poisoning), `label_flip`, `backdoor` (data poisoning) | ✅ |
| Attack mode | `phase` (fixed schedule), `weighted_random`, `adaptive` (epsilon-greedy bandit) | 📄 |
| Adaptive knobs | metric, goal, epsilon, window, patience, burn-in, min-delta, reward source (`client` or `server`) | 📄 |
| Cohort schedule | `sticky`, `sticky_k`, `churn`, `per_round_random` (+ cooldown, churn fraction) | 📄 |
| Malicious fraction | `fixed`, `uniform`, `choice`, plus ramp (`none`, `linear`, `exp`) and cap | 📄 |
| Intensity | base range, ramp, fail-escalation | 📄 |
| Layering | `single`, `fixed`, `sample_k` | 📄 |
| Windows / delayed onset | start and end round | 📄 |
| Stealth norm cap | Applies to ALIE and mean-shift only | ✅ |
| Presets | `custom`, `all`, `update_only`, `data_only`, `noise_only`, `sign_flip_only`, `label_only`, `backdoor_only`, `off` | 📄 |

## 5. Data and models

| Capability | Options | Status |
|---|---|---|
| Vision datasets | MNIST, Fashion-MNIST, CIFAR-10, CIFAR-100, FEMNIST (registry-resolved) | 📄 |
| Other modalities | Text (Sentiment140 verified), tabular, audio (scaffold only) | 📄 |
| Partitioners | `iid`, `dirichlet` (alpha), `natural` | 📄 |
| Models | `simple-cnn` (LeNet-style), `resnet18` (torchvision, random init, stem adapted for small images), text MLP | ✅ |
| Training | Local SGD, momentum 0.9, no weight decay, cross-entropy. No augmentation | ✅ |
| Dataset size caps | `max-train-examples`, `max-val-examples`, `max-central-eval-examples` (0 = no cap) | ✅ |
| Federations | `local-simulation`, `local-simulation-smoke` (2 clients), `local-simulation-gpu`, `supergrid-deployment` | ✅ |

### What the pre-flight check verifies

| Check | Catches | Status |
|---|---|---|
| Dataset resolves (modality, classes, channels, splits) | Unknown or unreachable dataset | ✅ |
| Model matches data type | Vision model on text/tabular data, audio (scaffold only) | ✅ |
| Partitioner valid for the dataset | `natural` on a dataset with no client identity, `dirichlet-alpha <= 0`, unknown partitioner | ✅ |
| `num-total-clients` equals federation `num-supernodes` | Silent mismatch | ✅ |
| Defense name is known | Typos | ✅ built-in names plus plugins in `defenses/` (from the registry) |
| Attack config loads | Bad attack settings | ✅ |
| Samples per client, `natural` client count vs supernodes | Needs the data loaded | 🛠 not checked yet, a warning is printed |

Gotcha: `pyproject.toml` pins `model = "resnet18"`, so switching to a text or tabular dataset also needs `model="auto"`.

## 6. Outputs and analysis

| Capability | Where | Status |
|---|---|---|
| Extended per-run report | `report.html` now also has: resolved settings, macro/weighted F1 with precision and recall, backdoor success rate, per-class accuracy heatmap, per-client accuracy (best/median/worst plus a final-round table, read from `metrics/per_client_metrics.json`, not the DB), attack intensity and malicious share, malicious clients per round, honest vs malicious update norms, and bandit value per attack over time. Sections whose files are missing are skipped | ✅ screenshot checked + 1 unit test |
| Per-run folder | `metrics/`, `rounds/`, `summaries/`, `configs/` (config snapshot), `graphs/`, `checkpoints/`, `meta.json` | ✅ |
| Metrics | accuracy, loss, macro/weighted F1, precision, recall, backdoor ASR, per-class accuracy | 📄 |
| Attack and defense logs | `attack_timeline.csv`, `trust_strategy_by_round.csv`, adaptive bandit state | ✅ |
| Terminal analysis | `scripts/post_run_analysis.py`: 8 weakness patterns plus per-defense suggestions | ✅ imports |
| **HTML report (new)** | `scripts/generate_html_report.py` writes `<run_dir>/report.html`: final/best/lowest accuracy, loss, macro F1, backdoor success rate, accuracy and loss by round, which attack ran each round, what the adaptive attacker learned (per-attack value table), honest vs malicious trust/weight per round, clients rejected by filter defenses, per-round table. Self-contained: stdlib only, inline SVG, no JS, no network, no API key, no DB. Runs automatically in `./run.sh` and prints `Open: .../report.html`. Dark mode follows the OS. Skips any section whose file is missing and says so. States that a single run has no matched clean baseline | ✅ tested on 3 real runs (attacked, clean, filter defense) and 4 unit tests. Not yet run through a full live `./run.sh` |
| Notebook report | `scripts/generate_run_report.py` (needs Jupyter to view). Opt-in: `RUN_NOTEBOOK=1` | ✅ imports |
| LLM report | `scripts/llm_sweep_analysis.py` (needs `ANTHROPIC_API_KEY`). Opt-in: `CALL_LLM_ANALYSIS=1` | ✅ imports |
| Results DB | `db/` SQLite, 13 tables, ATLAS mapping. Created on first ingest. Local DB now holds 577 runs (MNIST + FEMNIST thesis sweeps and 5 dev runs) in 15 sweeps. Pilot, dummy and smoke runs were removed 2026-12-02 | ✅ ⚠ see gaps below |
| Literature knowledge base | Source of truth stays in `db/known_vulnerabilities.json` (205 papers, 27 attacks, 17 defenses, 99 known vulnerabilities, 6 attack-design dimensions) and `db/atlas_mapping.py` (11 ATLAS techniques). `db/kb_loader.py` copies them into 8 new tables defined in `db/schema_kb.sql` (`kb_meta`, `atlas_techniques`, `attack_atlas_map`, `kb_terms`, `kb_papers`, `kb_known_vulnerabilities`, `kb_novel_dimensions`, `findings`) so ATLAS and literature questions are plain SQL joins. Runs automatically on every ingest, repeating it is safe, and it never touches `findings`. All attack-to-ATLAS links are stored as `tentative` (a judgement, not an official classification). Technique IDs, names and tactics were verified against the official ATLAS v2026.11 data on 2026-12-02 (`db/atlas_verified.json`, checked by `tests/test_atlas_mapping.py`) | ✅ 3 unit tests |
| Comparison with the knowledge base | `db/compare.py` groups an experiment by defense and scenario and writes one `findings` row each: paired drop (mean, SD), macro-F1 drop, peak backdoor, attacks actually used, tentative ATLAS IDs, matching literature entries and papers, attack-design dimensions exercised, comparable earlier results in your DB (same settings only) shown separately from other-settings results, and caveats (under 3 seeds, high variance, short run, small federation, no IID control, MAB-RFL is a custom aggregator, bandit tried an arm under 3 times). Status is one of: known_weakness_reproduced, unexpected_robust, known_robust_confirmed, unexpected_weakness (candidate), untested_pair_damaging (candidate), no_effect_observed, no_kb_coverage, no_baseline. Never "confirmed novel". Damage threshold 5 pp. `run_experiment.py` runs it after ingest and writes `findings.json` in the experiment folder (with `database=false` it uses a scratch DB, so there is no history) | ✅ 12 unit tests + real quick-test folder |
| Experiment page findings panel | `index.html` now opens with a card per defense and scenario: status, drop, and an expandable evidence section (ATLAS, literature, your DB history, caveats) plus knowledge-base version and a not-confirmed disclaimer | ✅ screenshot checked, 1 unit test |
| Experiment results into the DB | `db/ingest.py` now ingests `logs/experiments/<name>__<time>/` folders (`ingest_experiment`, also via `python db/ingest.py <folder>`). Reuses the sweep row on re-ingest, skips runs already stored, skips failed runs. `run_experiment.py` calls it automatically when `database` is not false. A DB problem prints a warning and never discards the logs | ✅ unit tests + real quick-test folder ingested into a temp DB |
| Strict baseline matching | A baseline pairs with an attacked run only if defense, dataset, partitioner, alpha, seed, client count, rounds, model, local epochs, learning rate, batch size and fraction-train all match (None matches None). Existing stored comparisons were not recomputed | ✅ 3 unit tests |
| Other database file | Environment variable `DYNAMIC_FL_DB=/path/to/file.sqlite` points `db/ingest.py`, `db/compare.py`, `db/kb_loader.py`, `db/analyze.py`, `db/queries.py`, `scripts/query_run.py` and the notebook report at another DB. `db/create_db.py` / `db/validate.py` deliberately do not (they are destructive) | ✅ 1 unit test |
| DB gaps (found 2026-12-02, not fixed yet) | ~~`db/ingest.py` skips `logs/experiments/` folders~~ (fixed). ~~Baseline matching ignores rounds...~~ (fixed). Per-client accuracy does not reach `client_metrics` for runs made with the current logger: `evaluate_client__eval_acc.csv` is only the mean across clients, and the real per-client values are in `metrics/per_client_metrics.json` (keyed by node id), which `ingest.py` never reads. Needs an ingest path for that JSON, mapping node id to client number via `summaries/client_number_map.csv`. Baselines store `malicious_fraction = -1.0` (a sentinel). `baseline_comparisons` hardcodes `num_seeds=1, is_replicated=0`. ~~No ATLAS or KB tables~~ (added, see above). 458 of 592 recommendations are `candidate_new` (inflated). `trust_metrics` and `client_metrics` are now empty because only the pilots had them ingested. `agent_recommendations` (592 rows) were not touched and may reflect the removed pilot data | ⚠ 🛠 |
| Thesis figures and tables | `scripts/audit_sweeps.py`, `build_comparison_figures.py`, `paper_tables.py`, and others | ✅ |

## 7. Quality checks

| Check | Result | Date |
|---|---|---|
| `../myenv/bin/python scripts/verify_framework.py` | 12 PASS, 1 PARTIAL, 2 initial FAIL fixed and re-run PASS; CUDA NOT APPLICABLE, multi-seed CIs NOT IMPLEMENTED | 2026-12-03 |
| `../myenv/bin/python -m pytest tests/ -q` (2026-12-03) | 411 passed | 2026-12-03 |
| `../myenv/bin/python -m pytest tests/ -q` | 204 passed, 0 failed (6 preflight, 4 html report, 13 experiment plan, 6 experiment runner and index) | 2026-12-02 |
| `./run.sh experiments/quick-test.toml` (MNIST, simple-cnn, 3 rounds, 10 clients, fedmedian + foolsgold, fixed-sign-flip + mab-churn, 30% malicious) | 6/6 runs finished, about 40 s each. Checked in the outputs: 3 rounds each, 10 clients selected, 3 malicious, fixed preset used only `sign_flip`, bandit used 3 different attacks, baselines had no attack, model was `simple-cnn`, each run has `report.html`, `index.html` shows paired drops | 2026-12-02 |
| `--resume` on that finished experiment | Skipped all 6, trained nothing, about 3 s | 2026-12-02 |
| Failure path (nonexistent federation name) | Run reported as failed, exit code nonzero, log kept inside the experiment as `...__FAILED__...`, no stray folder in `logs/` | 2026-12-02 |
| End to end: `./run.sh /tmp/e2e.toml` (1 defense, baseline + mab-churn, `database = "/tmp/e2e.sqlite"`) | Whole chain worked in one command: runs, reports, `index.html`, then "Stored in database". The temp DB held 2 runs, 1 baseline comparison, 120 round-metric rows. Real `db/dynamic_fl.sqlite` unchanged | 2026-12-02 |
| First attempt of the quick test | All 6 runs failed in 3 s because the federation override key must be `options.num-supernodes`. Found by the launcher's own failure reporting, fixed, rerun above | 2026-12-02 |
| `report.html` rendered with headless Chrome on a real FoolsGold adaptive run | Layout checked by eye: KPIs, 2 line charts, attack strip, bandit table, trust chart all render | 2026-12-02 |
| `scripts/resolve_python.sh`: default, bad override, good override, override without flwr, PATH fallback, no Python at all | All six behaved as designed (run by hand, no automated test yet) | 2026-12-02 |

## 8. Planned changes (not built)

Decisions so far: `pyproject.toml` stays the single-run config, and a separate multi-run TOML is added alongside it.
Attack presets use dashed names. We are going one small step at a time.

| Item | Why | Status |
|---|---|---|
| ~~Multi-run experiment TOML~~ | Done 2026-12-02, see section 2b | ✅ |
| ~~Dashed attack preset names~~ | Done: `fixed-*` and `mab-*` in `experiments/presets/attacks.toml` | ✅ |
| ~~Per-defense preset file~~ | Done for experiment mode (`defenses.toml`). The old `run_thesis_sweep.sh` blocks are not removed yet | ✅ partial |
| Per-run timeout and retry in experiment mode | The old sweep script had them, the new launcher does not | 🛠 |
| Make `db/ingest.py` and the older report scripts read `logs/experiments/` | Needed for the database step | 🛠 |
| ~~Defense registry (`@register_defense`)~~ | Built (see section 3). Not yet done: migrating the built-in defenses onto the registry | ✅ |
| ~~`--dry-run` and confirmation above 12 runs~~ | Done in experiment mode | ✅ |
| Opt-in database steps in `run.sh` | Stop rewriting the tracked ATLAS report on every run | 🛠 |
| ~~Clonability cleanup (default sweep conf, `validate.py` guard, README, ignore rules)~~ | Done 2026-12-02, see change log | ✅ |

## Change log

| Date | Change |
|---|---|
| 2026-12-02 | File created from a full repo audit. No code changed. |
| 2026-12-02 | `run.sh` and `run_thesis_sweep.sh` no longer hardcode `../myenv`. New `scripts/resolve_python.sh` picks the interpreter (override with `DYNAMIC_FL_PYTHON`) and checks that `flwr` imports. Behavior on the original setup is unchanged. |
| 2026-12-02 | Unstaged `db/dynamic_fl.sqlite.bak_20260902_152204` (559 MB) from the git index. The file is still on disk. |
| 2026-12-02 | `.gitignore` now ignores `db/*.bak*`, `.DS_Store`, `sweep_run.log`. The three `.DS_Store` files and `sweep_run.log` were removed from the git index only (still on disk). |
| 2026-12-02 | `run_thesis_sweep.sh` default sweep file changed from the untracked `docs/thesis_sweeps.conf` to the tracked pilot `docs/vulnerability_pilot_once.conf`. Usage text corrected (default strategy list is all 8). |
| 2026-12-02 | `db/validate.py` now refuses to run if `db/dynamic_fl.sqlite` exists (it deletes that file). `--force` overrides. Tested on a temp copy: refused, file survived. |
| 2026-12-02 | New `scripts/preflight.py` and `./run.sh --preflight`. `run.sh` now runs the check automatically before training and stops on errors (`SKIP_PREFLIGHT=1` skips). Verified: default config OK, five bad configs rejected with clear messages, a bad launch stopped before any run folder was created. |
| 2026-12-02 | New `scripts/generate_html_report.py`; `./run.sh` now writes `report.html` right after the terminal analysis and prints its path at the end. The DB, notebook and LLM steps are unchanged for now (opt-in comes with the DB step). |
| 2026-12-02 | **Experiment mode.** New `scripts/experiment_plan.py`, `scripts/run_experiment.py`, `scripts/generate_experiment_html.py`; `experiments/template.toml`, `experiments/quick-test.toml`, `experiments/presets/attacks.toml`, `experiments/presets/defenses.toml`. `./run.sh <file>.toml` now routes to it. `scripts/run_simulation_and_log.py` gained `--federation-config` (passed through to `flwr run`) so the client count can differ from `pyproject.toml`. `scripts/preflight.py` refactored into `analyze()` plus `print_report()` so the launcher can reuse it. The old `.conf` sweep and `run_thesis_sweep.sh` are unchanged. |
| 2026-12-02 | **DB cleanup.** Removed 29 runs in 13 sweeps from `db/dynamic_fl.sqlite` (11 `*_pilot_vuln` and `*_pilot_vuln_v2` sweeps, the `pilot_vuln_dummy` sweep with 6 dummy runs, and the `cnn_smoke` run) plus all their dependent rows, in one transaction, after a verified backup (`db/dynamic_fl.sqlite.bak_20261202_before_pilot_removal`, git-ignored). Runs 606 to 577, sweeps 28 to 15, `baseline_comparisons` 622 to 240, integrity ok. Side effect: 360 comparisons that paired real thesis runs (FedMedian, FedTrimmedAvg, Bulyan, Multi-Krum) with a pilot baseline are gone, so those runs have no DB baseline until proper clean baselines are re-run. Files under `logs/` and the knowledge base JSON were not touched. Restore by copying the backup over `db/dynamic_fl.sqlite`. |
| 2026-12-02 | **Experiments now go into the DB.** `db/ingest.py`: `ingest_experiment()`, `DYNAMIC_FL_DB` override, strict baseline matching (see section 6). `scripts/run_experiment.py` stores finished runs after the run unless `[experiment] database = false`. `tests/test_db_ingest.py` (5 tests). Your real DB was not modified by any of the testing (temp DBs only). |
| 2026-12-02 | README: install steps use `requirements.txt` and a venv, documents the interpreter lookup, the two run commands, and links this file. |
| 2026-12-02 | **Knowledge base and findings.** New `db/schema_kb.sql` (8 tables), `db/kb_loader.py`, `db/compare.py`; `db/ingest.py` syncs the KB on every run and now gives each attacked run exactly one baseline comparison (prefers a baseline from the same experiment). `scripts/run_experiment.py` writes `findings.json`; `scripts/generate_experiment_html.py` shows the findings panel. `scripts/run_simulation_and_log.py` gained `--no-png`; experiment mode skips PNG charts unless `[experiment] png_graphs = true`. `tests/test_db_compare.py` (12) and one report test; full suite 222 passed. Still to do: update `docs/DATABASE_WORKFLOW.md` and `db/validate.py` for the 8 new tables, make `db/analyze.py`, `db/queries.py`, `scripts/query_run.py` honor `DYNAMIC_FL_DB`, extend the per-run report. |
| 2026-12-02 | **Extended run report**, `db/validate.py` checks the 8 new tables, `docs/DATABASE_WORKFLOW.md` documents them. Fixed two pre-existing drifts in `db/create_db.py` (the dummy builder was missing the `adaptive_reward_source` column in `runs` and the two discovery columns in `agent_recommendations`, so `validate.py` could not run). Validator passes on a temp copy only. Line charts now use whole-number round ticks. |
| 2026-12-02 | **`./run.sh` with no argument now runs the root `experiment.toml`** (new file, a copy of `experiments/template.toml`: 6 FEMNIST runs). Flags `--dry-run`, `--yes`, `--resume`, `--skip-preflight` also route to it. Delete `experiment.toml` to get the old single run from `pyproject.toml`; `./run.sh --preflight` and `--run-config` passthrough are unchanged. In the single-run path, the DB ingest stays on by default (`STORE_IN_DB=0` skips it, and a failure only warns), while the global DB analysis (`RUN_DB_ANALYSIS=1`), notebook report (`RUN_NOTEBOOK=1`) and LLM analysis (`CALL_LLM_ANALYSIS=1`) are now opt-in. **Behavior change:** the LLM step used to run unless `CALL_LLM_ANALYSIS=0`. |
| 2026-12-02 | **Defense registry.** New `pytorchexample/defense_registry.py` (stdlib only: `BUILTIN_NAMES`, `@register_defense`, plugin loader for `defenses/*.py`, parameter helpers), `pytorchexample/defense_api.py` (`WeightedDefense`), `defenses/example_norm_weighted_mean.py`. `server_app.py` gained one `elif` branch for plugins and loads plugins at start (built-in dispatch untouched). `scripts/preflight.py` uses the registry instead of its hardcoded list. `[defense] params` added to experiment files and `defense-params` declared in `pyproject.toml`. `tests/test_defense_registry.py` (12 tests); full suite 235 passed. **Verified end to end:** a 3-round MNIST / simple-cnn experiment with the custom defense, clean plus sign-flip attacked, through `./run.sh`: attack injected (3 malicious per round), per-client weights logged under the defense's name, 96.3% clean vs 92.4% attacked, finding `no_kb_coverage`. The first attempt failed because Flower rejects quotes inside a run-config string, which is why params use `key=value,key2=value2`. |
| 2026-12-02 | **Per-run timeout and retry; DB path everywhere.** `[experiment] timeout_minutes` and `retries` (and unknown `[experiment]` keys are now errors instead of being silently ignored). `scripts/run_experiment.py` runs each run with `Popen` and, on timeout or Ctrl-C, stops that run's whole process tree with `psutil` (Flower detaches into its own process group, so a plain group kill left it running: found in a real test). Only descendants of the run's own process are touched. Fixed a latent bug: an empty run-folder name became `Path("")` = the current directory and the runner tried to move it into the experiment folder. `DYNAMIC_FL_DB` now honored by analyze, queries, query_run and the notebook report. Verified for real: a 6-second limit with one retry on the 3-round MNIST experiment timed out twice per run, recorded both as failed, carried on, wrote the index, and left no processes behind; a 10-minute limit on the same experiment finished 2/2. 239 tests pass. A timed-out run whose folder was never reported stays under `logs/` (not moved). |
| 2026-12-02 | **ATLAS names and IDs verified and corrected.** Checked all 11 recorded techniques against MITRE's published data (v2026.11). All IDs existed, but 5 names were outdated ("ML" became "AI", e.g. `Evade ML Model` is now `Evade AI Model`), several tactic labels were wrong (e.g. `AML.T0031` is under Impact, not "ML Attack Staging"), and the most important one had moved: ATLAS v2026.11 renumbered "Poison AI Model" from `AML.T0018.000` to `AML.T0147`, and added `AML.T0147.002` **Model Update Poisoning**, the closest official match for client-update attacks. In v2026.11, `AML.T0018.000` now means "Modify AI Model Weights", so the old ID would have been actively wrong. Remapped everywhere: old `AML.T0018.000` to `AML.T0147.002` (the KB's model-poisoning entries, 67 occurrences) and old `AML.T0018` (Backdoor ML Model) to `AML.T0147` (23 occurrences), in `db/known_vulnerabilities.json` (only ATLAS-ID lines changed, vulnerability count unchanged), `db/atlas_mapping.py` (techniques, sub-categories, attack and mechanism maps, new `ATLAS_VERSION`), `db/analyze.py`, `db/create_db.py`, schema comments, the LLM prompt example and `docs/NOVELTY_MAP.md`. New `db/atlas_verified.json` pins the official names and tactics; `tests/test_atlas_mapping.py` (5 tests) fails if a name, tactic or ID drifts or a retired ID returns. `kb_meta` now records `atlas_version` and `atlas_verified_on`, and the report footer says so. **Not changed:** date-stamped history in `docs/updates/` and `docs/reports/vulnerability_report_atlas.md` (generated; regenerates from the DB), and the 592 old `agent_recommendations` rows in the live DB still carry the old IDs. Which of our attacks map to which technique remains a tentative judgement. 244 tests pass. |
| 2026-12-02 | **Bandit, weights and per-attack parameters are now configurable from experiment files** (the repo is now a testbed for others to explore cohort scheduling and bandit attacks, so every `pyproject.toml` knob must be reachable and sweepable). Before this, `adaptive_epsilon`, `adaptive_reward_source`, window, patience, burn-in, metric, goal and target, the attack weights, and the per-attack strengths (`sigma`, `alpha`, `poison_rate`, ...) lived only in `[tool.flwr.attack]` and could not be overridden per run. New run-config keys in `pyproject.toml` (sentinels `""` / `-1` = keep the `[tool.flwr.attack]` value, so existing behavior is unchanged): `attack-adaptive-metric/goal/target/epsilon/min-delta/patience/window/burn-in-rounds/reward-source`, `attack-weights` (`"sign_flip=1,alie=3"`, needs `attack-preset="custom"`; for the bandit it defines the arm set), `attack-params` (`"sign_flip.alpha=2.0"`). `pytorchexample/task.py` `load_attack_config` applies them with strict validation (invalid values raise instead of being ignored; parameter names are checked against `[tool.flwr.attack.attacks.*]`). `scripts/experiment_plan.py`: friendly `[attack]` names (see section 2b), `arms` / `weights` / `params` shortcuts, lists as sweep axes; attack-axis runs get an `atk-<setting><value>` label tag and a descriptive attack name (e.g. `mab-churn adaptive-epsilon=0.1`). **Bug found and fixed on the way:** `db/compare.py` took the scenario from the label's first segment only, so a sweep over epsilon or arm sets would have been averaged into a single finding; it now keeps attack-sweep values as separate scenarios. `scripts/preflight.py` prints the bandit settings and arm set. `experiments/template.toml` documents the new knobs. Verified for real: a 3-round MNIST experiment sweeping epsilon (0.05, 0.5) with arms limited to sign_flip/alie/mean_shift, reward from the server and churn 0.5, through `./run.sh`: the bandit used only those 3 arms, the settings appear in each run's config snapshot, and the two epsilon values became two separate findings. Those 3-round numbers are noise (plumbing check only). 266 tests pass. |
| 2026-12-02 | **Declared-but-ignored keys fixed.** The six `attack-layer-intensity-<attack>` keys were declared in `pyproject.toml` (so an experiment could set them) but nothing read them: they silently did nothing. They now override `layer_intensity_multipliers` (negative = keep the `[tool.flwr.attack]` value). New test `test_every_declared_attack_key_is_actually_read_by_the_code` fails if another attack key is declared but never read. Root `experiment.toml` refreshed with the new commented knobs. Not yet reachable from experiment files: the `[[tool.flwr.attack.phases]]` and `[[tool.flwr.attack.windows]]` tables (use `attack-window-start-round` / `-end-round` for a single window, or edit `pyproject.toml` for `attack-mode = "phase"` schedules). 268 tests pass. |
| 2026-12-02 | **Readiness pass.** New `docs/QUICKSTART.md` (install, dry run, quick test, cohort scheduling example, bandit example, own experiment, own defense, database and literature statuses, troubleshooting); README rewritten around the new flow; two ready-to-run examples `experiments/cohort-scheduling.toml` (sticky vs churn vs per-round-random) and `experiments/bandit-knobs.toml` (epsilon sweep, arm set, server reward), both `database = false`. **Regression found and fixed:** the dashboard launches `./run.sh` with no arguments, which after the `experiment.toml` change would have started the 6-run FEMNIST sweep instead of one run; `run.sh` now has `--single` (one run from `pyproject.toml` even when `experiment.toml` exists) and the dashboard always passes it. Verified for real: `./run.sh --single` ran, wrote `report.html` and ingested into a scratch DB while the live DB stayed untouched. `tests/test_shipped_examples.py` (10 tests) fails if a shipped experiment file stops building a valid plan, a file mentioned in the docs disappears, the template stops documenting a knob, the dashboard stops using `--single`, or `requirements.txt` loses a dependency. |
| 2026-12-03 | **Audit remediation** (full record: `docs/remediation/REMEDIATION.md`, historical effects: `HISTORICAL_IMPACT.md`). New: `trust_config.py` (one place for trust defaults), `effective_config.py` (`summaries/effective_config.json` for every run), `detection_metrics.py`, `scripts/verify_framework.py`, `scripts/kb_audit.py`, `scripts/agent_tools.py` + `agent_analyze.py` (read-only tools, `--live` opt-in). Behavior changes (versioned, not comparable with older runs): backdoor ASR protocol v2, bandit client reward no longer overwritten by server value, cohorts keyed on partition ids, real Krum/Bulyan selection logging, FedProx implemented, strict config validation (zeros respected, unknown presets raise), BatchNorm integer buffers handled for median/trimmed/Bulyan/Krum, FLTrust `fltrust-variant`, FEMNIST `femnist-heldout-writer-fraction`, `defense-assumed-malicious-fraction` (auto-shared by baseline and attacked runs in experiment files). New files per run: `effective_config.json`, `round_execution.csv`, `adaptive_reward_observations.csv`, `runtime_warnings.csv`, `client_identity_map.csv`, `confusion_matrix.csv`, `defense_detection_by_round.csv` or `defense_weight_share_by_round.csv`. DB: 8 new tables, honest run status, NULL instead of sentinels, computed seed counts, `client_metrics` filled. Not done: live DB migration, CUDA verification, live agent call, multi-seed CIs, single unified entry point. |

## 8. Finishing phase (2026-12-03): strategy registry, overrides, logging, ASR, stages

| Capability | Where | Status |
|---|---|---|
| Per-strategy settings registry (names, defaults, ranges, which strategies use the shared trust layer / assume a malicious count). Built-in names derive from it; `build_strategy()` constructs every strategy; an unknown strategy name is now an error (it used to fall back to FedAvg silently) | `pytorchexample/strategy_params.py`, `server_app.build_strategy` | ✅ all 16 strategies trained 2 rounds in `verify_framework.py` (`e2e.all_strategies`) |
| `qfedavg` could not be constructed with Flower 1.25 (constructor mismatch) and had never been run; fixed (`client_learning_rate`, `q`) | `server_app.py` | ✅ built and trained in the harness; results of earlier `qfedavg` runs, if any, did not exist |
| Per-defense overrides `[defense.overrides.<name>]` | `scripts/experiment_plan.py` | ✅ unit tests + `e2e.per_defense_overrides` |
| `pyproject.toml` rewritten as the commented reference; guard tests check defaults against the registry and that every declared key is read | `pyproject.toml`, `tests/test_pyproject_reference.py` | ✅ |
| FEMNIST defaults to `heldout-writers-v1` (10% of writers held out); `femnist-heldout-writer-fraction = 0` selects the legacy protocol; the source (`default` / `explicit` / `explicit-legacy`) is recorded | `task.femnist_heldout_fraction`, `effective_config.json` | ✅ `e2e.femnist_default_protocol` |
| Defense assumption provenance (`explicit` / `auto-resolved` / `derived-from-ground-truth` / `not-applicable`), trust layer recorded only where it applies, known limitations of the attack config, resolved per-strategy settings | `effective_config.json` | ✅ |
| Stacked/layered attacks: explicit components required for `fixed`, unknown layering mode and layering with `phase` rejected, per-round `layers_scheduled`, `update_layers_applied`, `update_layers_overwritten`, `executed_label_flip`, `executed_backdoor`, `round_status` | `round_execution.csv`, DB `round_execution` | ✅ contents checked against a real run (`e2e.stacked_layers`) |
| Round-0 evaluation of the untrained model in its own file/table (`evaluate_server_round0.csv`, `round0_evaluation`), kept out of the per-round series | runner, DB | ✅ |
| Corrupt CSV rows are skipped and recorded as `runtime_warnings` (`ingest_corrupt_row`); unparseable metric lines and attack settings not delivered to a client are recorded too | `db/ingest.py`, runner, `server_app.py` | ✅ unit tests |
| One ASR definition (`scripts/asr_common.py`): triggered target rate, no-trigger rate, reference-adjusted difference, whether poisoning ran, protocol (v2 / legacy-v1); used by the run report, experiment page, sweep summary, LLM analysis input, run notebook and comparison scripts | `scripts/asr_common.py` | ✅ `integration.asr_consistency`; figures built from historical sweeps are labelled as triggered target rate (legacy protocol for old sweeps) |
| Downstream stages configurable (`findings`, `agent`, `database`), `stage_status.json`, optional agent stage never runs without a key and model, failure preserves results | `scripts/run_experiment.py` | ✅ unit tests; the live model call is **not** verified (no paid call was made) |
| Verified examples | `experiments/examples/*.toml` | ✅ each run for real on MNIST (CPU/MPS) |

Not implemented / limits: defense composition; CUDA verification; live agent call; multi-seed confidence intervals in the database;
attribution of the bandit reward to the components of a stack.

Change log: 2026-12-03 finishing phase (this section).
Change log: 2026-12-03 demo preparation: added experiments/demo.toml, docs/DEMO_GUIDE.md, preserved demo results under demo/.
Change log: 2026-12-03 report.html gained value heatmaps, participation/execution/defense/bandit-reward sections and three interactive explorers (client, round/confusion, raw data) via scripts/report_explorer.py; demo reports re-rendered.
Change log: 2026-12-03 report.html raw-data browser gained per-column filters, sorting and clear button.
Change log: 2026-12-03 session handoff written to docs/SESSION_HANDOFF.md.
Change log: 2026-12-03 docs/SHOWCASE_SCRIPT.md (full talk track + settings appendix); pyproject.toml / experiments template and demo comments moved above their settings (data unchanged), every pyproject key now has a comment.
Change log: 2026-12-03 docs/MECHANICS_QA.md (file/function map for 'how does it work' questions); index.html now has an automatic written analysis (scripts/experiment_analysis.py).
Change log: 2026-12-03 docs/KB_AND_DATABASE_EXPLAINED.md.
Change log: 2026-12-03 docs/READING_THE_RESULTS.md (index.html and report.html explained with both demos).
Change log: 2026-12-03 FEMNIST runs now write the 'how the training data is split' artifact (correct label key, held-out-writer filter, data seed; failures go to runtime_warnings.csv); report heatmaps accept character class names.
Change log: 2026-12-03 report raw-data browser has a derived client_accuracy_by_round table (round, client, accuracy, loss, malicious flag).
Change log: 2026-12-03 docs/READING_THE_RESULTS.md updated for scrollable grids, FEMNIST data-split section and derived client accuracy table.
