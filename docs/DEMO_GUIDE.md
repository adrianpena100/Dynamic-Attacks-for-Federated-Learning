# Demo guide (15-20 minutes, with a 5-minute version)

Everything here was run on this machine before it was written down. The demo results are in
`demo/runs/demo__2026-12-03_02-45-52/` (logs) and `demo/demo.sqlite` (scratch database). They come from a **software demonstration**
(MNIST, 10 clients, 5 rounds, one seed). They are not evidence that one defense is better than another and not a discovered
vulnerability. Say so out loud at the start.

Shorthand: `RUN=demo/runs/demo__2026-12-03_02-45-52`

| Run folder inside `$RUN` | What it is |
|---|---|
| `baseline-clean__multikrum__...`, `baseline-clean__flram__...` | clean run, same defense, same data, no attack |
| `fixed-alie__multikrum__...`, `fixed-alie__flram__...` | attacker always uses ALIE; malicious cohort churns |
| `mab-churn__multikrum__...`, `mab-churn__flram__...` | **adaptive** attacker (bandit picks the attack every round); cohort churns |

## 0. Before you start (2 minutes, once)

```bash
cd /Users/adrianpena/Documents/Thesis/Experimental/dynamic_fl
open demo/runs/demo__2026-12-03_02-45-52/index.html        # results page
open demo/runs/demo__2026-12-03_02-45-52/mab-churn__multikrum__s1337__multikrum__ylecun_mnist__noniid__2026-12-03_02-47-27-284/report.html
```

Open these two in a browser tab each, plus `experiments/demo.toml` in your editor. They are your fallback if a live run misbehaves.
Do not run anything against `db/dynamic_fl.sqlite` or `logs/` (historical research data).

## 1. Five-minute version

1. **Config** (1 min). Open `experiments/demo.toml`. Point at `[data]`, `[defense]` (+ `[defense.overrides.*]`), `[attack]`. "One file describes the whole experiment; a list is a sweep."
2. **Plan** (30 s). `./run.sh experiments/demo.toml --dry-run` prints the 6 runs: 2 defenses x (1 clean baseline + 2 attacks). "A clean baseline is added automatically, so damage is always measured against a matched run."
3. **Results page** (1 min). Show the opened `index.html`: damage matrix, status per run, link to each report.
4. **One report** (1.5 min). `mab-churn__multikrum.../report.html`: "Which attack ran each round", "What the adaptive attacker learned", "Clients the defense filtered out".
5. **Evidence** (1 min). `summaries/round_execution.csv` (designated vs executed attackers per round) and `findings.json` (comparison with the literature KB, labelled preliminary).

Live run, if you want one (about 6 minutes, results into a throwaway folder):

```bash
DYNAMIC_FL_EXPERIMENTS_DIR=/tmp/demo_live ./run.sh experiments/demo.toml --yes
```

(That writes to the database `demo/demo.sqlite` named in the file. To keep the preserved demo untouched, copy the file first and change `database = ...` to `/tmp/demo_live.sqlite`.)

## 2. Full walkthrough

### Section 1. Motivation (1 min)
- Say: "Robust aggregation defenses are usually tested against one fixed attack. This testbed lets you vary the attacker (fixed, adaptive, stacked) and *which clients* are malicious over time, then compares each result with a matched clean run."
- Say it is a local simulation (Flower) for studying defense robustness, not a production system.

### Section 2. Architecture in one picture (1 min)
Open the repo root in the editor sidebar and name four things only:
- `experiments/*.toml` what you edit. `pyproject.toml` the commented reference of every setting.
- `pytorchexample/` the Flower app: `server_app.py` (defenses), `task.py` (attack engine, data), `client_app.py`.
- `scripts/run_experiment.py` the one command's engine; runs -> `index.html` -> database -> literature comparison -> optional agent.
- `db/` SQLite schema, ingestion, 205-paper knowledge base, MITRE ATLAS mapping.

### Section 3. Configuration interface (3 min)
Open `experiments/demo.toml`. Walk top to bottom:

| Section | What to say |
|---|---|
| `[data]` dataset `ylecun/mnist`, `partitioner = "dirichlet"`, `alpha = 0.5` | dataset and data distribution (iid / dirichlet / natural; smaller alpha = more skewed). FEMNIST works the same way and evaluates on held-out writers by default. |
| `[model]` `simple-cnn` | `resnet18` is the other option; `auto` lets the dataset choose. |
| `[training]` `rounds`, `clients`, `local_epochs`, `learning_rate`, `batch_size` | `clients` also sets the simulated federation size. Client participation per round is `fraction_train` (default 1.0; all 10 take part). |
| `[experiment]` `seeds`, `database = "demo/demo.sqlite"` | database is a scratch file, not the research database. Optional stages: `findings`, `agent` (paid, off by default). |

Then open `pyproject.toml` and scroll to the section banners ("1. DATASET AND MODEL" ... "7. KRUM / MULTIKRUM / BULYAN"). Say: "Every setting has its default, allowed values and which defenses read it. I do not have to configure what I do not care about."

Command: `./run.sh experiments/demo.toml --dry-run` -> expect `Total runs : 6  (4 attacked + 2 clean baselines)` and the 6 labels.
Useful because: mistakes (unknown defense, bad value, bad combination) are reported here, before any training time is spent.

### Section 4. Supported defenses (3 min)
Stay in `experiments/demo.toml`, `[defense]` block.
- Three families, in plain words:
  - **Standard aggregation**: `fedavg`, `fedavgm`, `fedprox`, `qfedavg`, `fedadagrad`, `fedadam`, `fedyogi`. No defense logic.
  - **Robust aggregation** (decides which updates or coordinates count): `fedmedian`, `fedtrimmedavg`, `krum`, `multikrum`, `bulyan`. `multikrum` here.
  - **Trust-weighted aggregation** (gives each client a weight from a score): `foolsgold`, `flram`, `mab-rfl` (a custom reputation weighting, not the published algorithm), `fltrust` (two variants: `framework` default, `faithful`). `flram` here.
- Common trust defaults: `trust_strength = 1.0`, `trust_min_weight = 0.0`, `trust_warmup_rounds = 0`. They live in one place, `pytorchexample/trust_config.py`; the demo file sets two of them explicitly. They apply only to the trust defenses (multikrum and median ignore them).
- Strategy-specific settings: `[defense.overrides.multikrum]` (`assumed_malicious_fraction = 0.3`: what MultiKrum *assumes*, separate from the attack's real size) and `[defense.overrides.flram]` (`flram_min_score = 0.1`). An override only reaches its own defense; a setting a defense does not read is an error.
- Inherit defaults: delete either override block and the run still works. Per-defense names, defaults and ranges are in `pytorchexample/strategy_params.py`.
- Show what really ran: `$RUN/fixed-alie__flram__*/summaries/effective_config.json` -> `resolved.strategy_settings`, `resolved.trust` (with `sources`: "explicit" vs "shared default"), `resolved.trust_layer_applies`.

### Section 5. Experimental conditions and cohort selection (3 min)
Open `experiments/presets/attacks.toml` and `[attack]` in `experiments/demo.toml`.
- Attack types: gaussian noise, sign flip, ALIE, mean shift (these alter the uploaded update) and label flip, backdoor (these poison the client's local data).
- Modes (`preset = ...`): `none` (clean), `fixed-*` (same attack every round), `mab-*` (adaptive), `stacked-*` (several attacks per round; components are listed explicitly).
- Malicious cohort: `selection = "churn"`, `churn_fraction = 0.5`, `malicious_fraction = 0.3`. Other values: `sticky` (same clients all run), `sticky_k` (keep for k rounds, then resample), `per_round_random` (fresh set each round).
- Motivation: "Real compromises are not a fixed set of clients. If the attacker moves between clients, history-based defenses (FoolsGold, reputation) and any defense that learns who is bad may behave differently from the fixed-cohort case."
- Show it happened: `$RUN/mab-churn__multikrum*/summaries/attack_timeline.csv` column `malicious_client_numbers` (round 1: `5;6;3`, round 2: `8;4;6`; client 6 stayed, half were replaced).
- **Do not demonstrate / say clearly it is unsupported**: layering together with `attack-mode = "phase"`; `fixed` layering without a component list (both are rejected with an error); ALIE and mean-shift replace the whole update, so update-level attacks listed *before* them in a stack have no effect (the log column `update_layers_overwritten` says so); with a stack, the bandit's reward cannot be credited to single components. Defense *composition* (chaining defenses) is not implemented.

### Section 6. Adaptive selection and feedback (3 min)
Open `mab-churn` in `experiments/presets/attacks.toml` and the last lines of `[attack]` in the demo file.
- Concept: an epsilon-greedy multi-armed bandit. Each attack is an arm. After every round the attacker observes a number, turns the change into a reward (lower accuracy = better for the attacker), mostly keeps the best-looking attack and sometimes (`adaptive_epsilon = 0.3`) tries another. First round(s) behave like random choice (`adaptive_burn_in_rounds`).
- Feedback source (`adaptive_reward_source`):
  - `client` (demo setting): the attacker only sees the evaluation results of its own malicious clients, a realistic information assumption.
  - `server`: the attacker sees the global model's accuracy on the server's test set, an attacker with more access. The two are not comparable. (The demo only ran `client`.)
- Objective: `adaptive_metric = "accuracy"`, `adaptive_goal = "minimize"`. Other bandit settings (window, patience, min_delta) are listed in `experiments/bandit-knobs.toml` and `pyproject.toml` section "ADAPTIVE".
- Show the records, in `$RUN/mab-churn__multikrum*/summaries/`:
  - `attack_timeline.csv`: attack picked each round. In this run: backdoor, backdoor, label_flip, alie, mean_shift.
  - `adaptive_reward_observations.csv`: source, previous and current observation, reward, `observed`, `reason` (round 1 shows `no_previous_client_observation`: no reward yet).
  - `adaptive_bandit_state.csv`: per round and per attack, estimated value and times selected.
- In `report.html` open "What the adaptive attacker learned" and "Attack values the bandit learned over time".
- Honest note: with 5 rounds the bandit only gets to try each attack about once; this shows the logging, not learning.

### Section 7. Running an experiment (2 minutes of talking, the run itself takes about 6 minutes)
```bash
./run.sh experiments/demo.toml --dry-run                                     # the plan
DYNAMIC_FL_EXPERIMENTS_DIR=demo/runs ./run.sh experiments/demo.toml --yes    # the real run (this is how the preserved demo was made)
```
Expect, per run, Flower round logs, then at the end:
```
Stages:
  runs       ok        6/6 finished
  report     ok        index.html
  database   ok        .../demo/demo.sqlite
  findings   ok        4 finding(s)
  agent      disabled  [experiment] agent = false
Open your results:  demo/runs/demo__<timestamp>/index.html
```
Say: "That one command did configuration resolution, the Flower simulation, per-run reports, database ingestion and the literature comparison. A stage that fails never deletes the results: `./run.sh <file> --resume <folder> --stages-only` redoes just the stages." Running it again makes a new timestamped folder; the preserved one is never overwritten.

### Section 8. Inspecting artifacts (4 min)
Start with `$RUN/index.html`, then one run folder. Open only these (each was checked non-empty for the run type listed):

| Artifact | Where | What it shows | Applies to |
|---|---|---|---|
| Original config | `$RUN/experiment.toml` | the file as you ran it | experiment |
| Effective config | `<run>/summaries/effective_config.json` | what actually ran: auto-resolved values, defense assumption and how it was obtained (`defense_assumed_malicious_kind`), trust settings and where each came from, git commit, protocol versions | every run |
| Accuracy, loss | `<run>/metrics/evaluate_server__accuracy.csv`, `...__loss.csv` | global model per round (round 1..5) | every run |
| Round 0 | `<run>/metrics/evaluate_server_round0.csv` | the untrained model, kept out of the per-round series | every run |
| Precision, recall, F1 | `<run>/metrics/evaluate_server__f1_macro.csv`, `__precision_macro.csv`, `__recall_macro.csv` (+ weighted) | macro treats every class equally, so it falls faster than accuracy | every run |
| Client participation | `<run>/metrics/sampling.csv`; `summaries/round_execution.csv` columns `num_selected`, `num_replies_ok`, `num_replies_error`, `round_status` | who was asked and who answered | participation: every run; round_execution: attacked runs |
| Cohort membership | `summaries/attack_timeline.csv` (`malicious_client_numbers`), `summaries/malicious_clients_by_round.csv` | designated malicious clients per round (logical numbers 1..10) | attacked runs |
| Execution record | `summaries/round_execution.csv` | designated vs **executed** vs failed attackers; `layers_scheduled`, `update_layers_applied`, `update_layers_overwritten`, `executed_label_flip`, `executed_backdoor` | attacked runs |
| Attack selection | `summaries/attack_timeline.csv` | attack and intensity per round | attacked runs |
| Bandit decisions and rewards | `summaries/adaptive_bandit_state.csv`, `adaptive_reward_observations.csv` | see Section 6 | `mab-churn__*` runs only |
| Defense selection | `summaries/defense_selection_by_round.csv`, `defense_detection_by_round.csv` (tp, fp, tn, fn, precision, recall against the designated malicious clients) | which clients MultiKrum kept and how that compares with ground truth | `*multikrum*` runs |
| Trust scores and weights | `summaries/trust_strategy_by_round.csv` (`trust_score`, `raw_score`, `processed_weight`, `effective_weight`), `defense_weight_share_by_round.csv` (`malicious_weight_share`; `derived_*` columns are derived, not the defense's own decision) | per client per round | `*flram*` runs |
| Confusion matrix | `summaries/confusion_matrix.csv` (round, true_class, pred_class, count; non-zero cells) | which classes get confused | every run |
| Attack success (backdoor) | `metrics/evaluate_server__backdoor_asr.csv` and `...backdoor_clean_target_rate.csv` | triggered target rate and the no-trigger rate on the same inputs; only the gap is caused by the trigger. This demo's bandit tried backdoor in rounds 1-2 and both rates were about 0%, so there is no visible backdoor effect | `mab-churn__*` runs (backdoor only when the bandit picked it) |
| Warnings | `summaries/runtime_warnings.csv` | none in the demo (file absent = nothing reported) | all |
| HTML report | `<run>/report.html` | everything above in one page: value heatmaps (class x round, client x round, client x class data split, and for FLRAM weight / trust / update norm per client), participation and execution tables, defense-versus-ground-truth charts, bandit rewards, plus three interactive explorers (below) | every run (sections depend on the run) |
| Results page | `$RUN/index.html`, `$RUN/stage_status.json` | damage matrix against the matched baseline; what each stage did | experiment |

**Interactive parts of `report.html`** (scroll to the bottom of the page; they are plain inline JavaScript, no internet needed):
- *Inspect one client*: pick a client from the drop-down. You get its accuracy against the median client, evaluation and training loss, poisoned share of its data, the weight/trust/update norm the defense assigned it (trust defenses only), its training label counts, and a table of every value by round. Red bands mark the rounds it was malicious. Good demo: pick client 6 or 3 in `mab-churn__flram` and show the band lining up with a jump in its weight.
- *Inspect one round*: pick a round (round 0 = untrained model) to see per-class accuracy bars and the confusion matrix with counts.
- *Browse the raw data*: pick any CSV, JSON or config file the run wrote. Tables have a search box, a filter under every column heading (drop-downs for columns with few values such as `round` or `is_malicious`, a client drop-down for the semicolon lists like `malicious_client_numbers`, and `>0.5` / `1-3` style ranges for numbers), click-to-sort headings and a Clear filters button. Example: open `summaries/trust_strategy_by_round.csv`, type `>0.5` under `trust_score`, then sort by it. JSON files open as a collapsible tree. Tables embed the first 1500 rows and say so.
The heatmaps print the actual value in each cell when there is room (otherwise a "same grid as a table" drop-down holds the numbers).

Do **not** open: `graphs/` (almost empty: PNG graphs are off by default, `png_graphs = true` turns them on and `report.html` already contains the charts); `trust_strategy_by_round.csv` of MultiKrum runs (header only, MultiKrum is not a trust defense); `defense_detection*` for FLRAM (it is a re-weighting defense, so use the weight-share file).

What this demo run shows, to talk through (software behaviour, one seed, 5 rounds):
- `fixed-alie` against both defenses ended at about 10% accuracy against 96-98% for the clean baseline (findings: drop 86.3 pp MultiKrum, 87.9 pp FLRAM). `mab-churn` hurt MultiKrum (84.7 pp) but FLRAM stayed at 97.0% (drop 0.8 pp). In the MultiKrum bandit run the ALIE round (round 4) drove accuracy from 0.92 to 0.11. Interpretation: none beyond "the logs and the comparison work". The bandit run for FLRAM happened to try ALIE less decisively; five rounds cannot support a conclusion.
- `defense_detection_by_round.csv` for MultiKrum (stage `selection`, ground truth = designated malicious clients): round 1 has tp=1, fp=4, tn=3, fn=2, precision 0.2, recall 0.33. Read it as the file's own columns define them; with 3 malicious of 10 clients and 5 clients kept, MultiKrum did not separate them in this run (one seed, 5 rounds, nothing more to conclude).

### Section 9. Database and research analysis (3 min)
Everything below was run on `demo/demo.sqlite` (6 runs, 580 round-metric rows, 20 execution rows, 15 defense-detection rows, 150 trust rows, 20 bandit observations, 4 baseline comparisons, 4 findings, 205 papers).

1. **How artifacts get in**: automatic at the end of the run (`stages: database ok`). `db/ingest.py` reads each run's CSV/JSON files into 30+ tables (schema: `db/schema.sql`; mapping: `docs/DATABASE_WORKFLOW.md`). Structurally broken CSV rows are skipped and recorded as `runtime_warnings`, never silently dropped. Query it directly:
   ```bash
   sqlite3 -header demo/demo.sqlite "select strategy,scenario,status,n_seeds,round(mean_drop_pp,1) drop_pp,round(mean_clean_accuracy,3) clean,round(mean_attacked_accuracy,3) attacked from findings"
   ```
   Expect 4 rows, for example `multikrum | fixed-alie | known_weakness_reproduced | 1 | 86.3 | 0.961 | 0.097`.
2. **Comparing experiments**: `baseline_comparisons` pairs every attacked run with its matched clean run (same dataset, defense, seed, rounds, assumptions). Runs with different evaluation or backdoor-metric protocols are never paired.
3. **Papers**: `db/known_vulnerabilities.json` and 205 papers are loaded into `kb_papers`/`kb_known_vulnerabilities`; each finding looks up the exact (attack, defense) pair, also through aliases. Show `$RUN/findings.json`: `status` (for example `known_weakness_reproduced`, `known_robust_confirmed`, `untested_pair_damaging`), `evidence_level` ("preliminary" with one seed) and caveats. "Not in the knowledge base" is *not* evidence of novelty, and the guide never claims novelty.
4. **MITRE ATLAS**: each attack is linked to technique ids (`atlas_ids` in the findings; `db/atlas_mapping.py` gives a written rationale per link). Every link is stored as **tentative**: FL attacks have no exact ATLAS equivalent. Technique ids were checked against ATLAS 2026.11 by `python scripts/kb_audit.py` (no network).
5. **Optional agent**: nine read-only tools over the database (`scripts/agent_tools.py`: `list_experiments`, `list_runs`, `get_findings`, `get_baseline_comparison`, `get_run_provenance`, `get_execution_summary`, `get_defense_detection`, `kb_lookup`, `atlas_for_attack`). Dry run, no model call, free:
   ```bash
   ../myenv/bin/python scripts/agent_analyze.py --db demo/demo.sqlite --question "Summarise the demo experiment"
   ```
   Expect `DRY RUN (no model call)` and the list of nine tools. The tools themselves were exercised against the demo database (`list_runs`, `get_findings`, `kb_lookup alie/multikrum`, `atlas_for_attack alie`, `get_run_provenance` all return data). **The live model call has never been verified here** (it needs `ANTHROPIC_API_KEY` and costs money); enable it only with `agent = true` and `agent_model` in `[experiment]`, or `--live`. Say that plainly if asked.

### Section 10. Limitations and next research uses (2 min)
- Demo scale is tiny: one seed, 5 rounds, 10 clients. Real claims need 3+ seeds, longer runs, an IID control. Findings with one seed are labelled preliminary.
- Not implemented: defense composition (chaining defenses), confidence intervals across seeds in the database, bandit reward attribution to the components of a stack, new adaptive methods.
- Not verified: CUDA/GPU runs (verified on CPU/MPS only), the live agent/model call.
- MAB-RFL is a custom reputation weighting, not a reimplementation of the published method. FLTrust's default `framework` variant is not the paper's algorithm (`faithful` is).
- Historical results from before the 2026-12 audit may be affected by fixed measurement problems (backdoor-ASR definition, FEMNIST evaluation overlap, trust defaults); see `docs/remediation/HISTORICAL_IMPACT.md`.
- Use it for: cohort-change studies (sticky vs churn vs random against history-based defenses), adaptive vs fixed attackers, plug-in defenses (`defenses/example_norm_weighted_mean.py`), IID vs non-IID controls, FEMNIST with held-out-writer evaluation.

## 3. Questions you may get

| Question | Answer |
|---|---|
| "Is the adaptive attacker reinforcement learning?" | It is an epsilon-greedy bandit over attack types, with no state. Calling it RL would overstate it. |
| "Does a stack of attacks combine?" | Update-level attacks (noise, sign flip) compose in order; ALIE and mean-shift replace the update. Logged per round. |
| "Are these numbers a finding?" | No. One seed, 5 rounds. They show that every logging and comparison step works. |
| "Can I add my own defense?" | Yes: drop a file in `defenses/` with `@register_defense("name")` (`docs/QUICKSTART.md` section 7). |
| "Where is the full reference?" | `pyproject.toml` (every setting), `docs/QUICKSTART.md` ("At a glance"), `docs/CAPABILITIES.md`. |

## 4. If something goes wrong live
- Run hangs or fails: switch to the preserved results (`index.html` and reports opened in Section 0). Nothing needs to be re-run to show any artifact above.
- A stage failed: the results are intact; `./run.sh experiments/demo.toml --resume <folder> --stages-only`.
- `ModuleNotFoundError: flwr`: the wrong Python is used; `DYNAMIC_FL_PYTHON=../myenv/bin/python ./run.sh ...`.

## 5. Re-creating the preserved demo
`rm -f demo/demo.sqlite && DYNAMIC_FL_EXPERIMENTS_DIR=demo/runs ./run.sh experiments/demo.toml --yes` (about 6 minutes). A new timestamped folder appears next to the preserved one; numbers may differ slightly between runs.
