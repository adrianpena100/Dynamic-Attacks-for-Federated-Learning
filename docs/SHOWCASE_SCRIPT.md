# Showcase script: "This is my framework"

A word-for-word talk track for the demo, with cues. **SAY** = read or paraphrase aloud. **SHOW** = what to have on screen. **RUN** = a command to type. **POINT** = what to highlight. Roughly 30 minutes at a relaxed pace; Part 9 lists what to cut for 10 minutes.

Everything quoted here was checked against the files in this repository. The demo experiment is a software demonstration: MNIST, 10 clients, 5 rounds, one seed. It is not evidence about which defense is better and not a discovered vulnerability. Say that early.

Before you start: have these open. `experiments/demo.toml` in the editor; `pyproject.toml` in a second editor tab; in a normal browser (not an editor preview pane, which can block JavaScript) `demo/runs/demo__2026-12-03_02-45-52/index.html` and the report `mab-churn__flram__.../report.html`; a terminal in the repo root.

---

## Part 1. What this is and why it exists (3 min)

**SAY:**
"This is a testbed for federated learning security. In federated learning many clients train a shared model and a server combines their updates. Some clients can be malicious. A whole family of defenses exists to combine updates in a way that survives those clients, such as the median, trimmed mean, Krum and MultiKrum, Bulyan, and trust-based methods like FoolsGold and FLRAM.

The usual way to evaluate a defense is to attack it with one fixed attack, the same malicious clients every round, and report the final accuracy. My claim is that this overestimates robustness, because a real attacker can change the attack during training, can stack several attacks at once, and can change which clients it controls. So I built a framework where those three things are settings, and where every attacked run is automatically compared against a clean run of the same defense on the same data.

The point is not to say one defense is the best. The point is to make this kind of experiment easy to describe, run, log and analyse."

**SAY (the three levers):**
1. "*What the attacker does*: one fixed attack, an adaptive attacker that picks an attack each round, or several attacks stacked in the same round."
2. "*Which clients are malicious over time*: always the same ones, replaced gradually, or a fresh random set every round."
3. "*What the defense assumes*: for example MultiKrum has to be told how many attackers to expect, and that number can be right or wrong."

**SAY (what it is not):** "It is a simulation on one machine, using Flower. It is a research tool. Nothing here is a claim of a new vulnerability."

---

## Part 2. The architecture and the important files (4 min)

**SHOW:** the repository root in the editor sidebar. Name the folders in this order.

| Where | What it is | Say |
|---|---|---|
| `experiments/` | Experiment files, the thing you edit | "One TOML file describes one experiment." |
| `pyproject.toml` | The catalogue of every setting, with defaults | "Every setting that exists, its default, and a comment. I do not edit this to run an experiment." |
| `run.sh` | The one command | "`./run.sh <file>` is the whole interface." |
| `scripts/run_experiment.py` | What `run.sh` calls | "Plans the runs, launches them, then runs the stages after training." |
| `scripts/experiment_plan.py` | Turns the TOML into runs | "Lists in the TOML become sweeps. It also adds the clean baselines and rejects mistakes before anything trains." |
| `pytorchexample/server_app.py` | All the defenses | "Each defense is a Flower strategy. The attack layer is added on top." |
| `pytorchexample/task.py` | The attack engine, datasets, models | "The attacks, the bandit, and the cohort scheduling live here." |
| `pytorchexample/client_app.py` | The client | "Trains locally, reports metrics." |
| `pytorchexample/strategy_params.py` | The setting registry for the defenses | "Names, defaults and allowed ranges of every defense setting." |
| `pytorchexample/trust_config.py` | Shared trust defaults | "One place for the common trust settings." |
| `defenses/` | Plug-in defenses | "Drop a file here and register it, and it is available like a built-in." |
| `scripts/generate_html_report.py` + `report_explorer.py` | Per-run report | "That is the page I will show you." |
| `db/` | SQLite schema, ingestion, the 205-paper knowledge base, MITRE ATLAS mapping | "Results go into a database so they can be queried and compared." |
| `scripts/agent_tools.py`, `agent_analyze.py` | Optional AI analysis | "Nine read-only tools over the database. Off by default, because it costs money." |
| `scripts/verify_framework.py`, `tests/` | Verification | "A harness and 560 unit tests." |

**SAY (a detail people ask about):** "In `server_app.py` you will see lots of one-line classes like `class AttackMultiKrum(AttackInjectedStrategyMixin, MultiKrum): pass`. The empty body is on purpose. The mixin carries the attack and logging logic; the Flower class carries the real aggregation. That is how one attack engine works against thirteen defenses without copying code."

---

## Part 3. The configuration, in three layers (5 min)

**SAY:** "There are three kinds of files, and only one is yours."

| File | Role | Who edits it |
|---|---|---|
| `pyproject.toml` | Every setting with its default (117 settings) | Nobody, for an experiment |
| `experiments/<name>.toml` | Only the settings you want to change from the default | You |
| `<run>/summaries/effective_config.json` | What the run actually used, with where each value came from | Nobody, it is output |

**SHOW:** `pyproject.toml`. Scroll to `[tool.flwr.app.config]` and then through the section banners.
**SAY:** "Every setting has a comment directly above it saying what it does, the allowed values, and the default. They are grouped into ten sections."

| Section in `pyproject.toml` | What it covers |
|---|---|
| 1. Dataset and model | dataset, modality, splits, model (simple-cnn or resnet18) |
| 2. Partitioning | iid, dirichlet (with alpha), natural; data seed; caps for quick tests |
| 3. Federated training | rounds, local epochs, learning rate, batch size, number of clients |
| 4. Client participation | what fraction of clients is asked to train and evaluate each round |
| 5. Aggregation strategy (the defense) | which defense, plus the settings of the optimiser-style strategies and trimmed mean |
| 6. Trust and reputation defenses | strength, floor and warm-up of the shared trust layer; the FoolsGold, FLRAM, MAB-RFL, FLTrust settings |
| 7. Krum, MultiKrum, Bulyan | what the defense assumes about how many attackers exist |
| 8. Evaluation | the held-out evaluation protocol |
| 9. Reproducibility and logging | seeds and what gets logged |
| 10. Attack overrides | one-run overrides of the attack definition below |
| `[tool.flwr.attack]` | the attack definition: preset, mode, layering, malicious fraction, cohort selection, adaptive bandit, intensity, stealth, windows, per-attack parameters |

**SAY:** "A full alphabetical-by-section list of every key and its default is in the appendix of this document. Each key has its explanation in the file itself."

**SHOW:** `experiments/demo.toml`.
**SAY:** "This is the experiment file. It only lists what I want different from the defaults."

```toml
[experiment]   name, seeds, database, timeout
[data]         dataset = "ylecun/mnist", partitioner = "dirichlet", alpha = 0.5
[model]        name = "simple-cnn"
[training]     rounds = 5, clients = 10, local_epochs = 1, learning_rate = 0.05, batch_size = 32
[defense]      name = ["multikrum", "flram"]   (a list means a sweep)
[defense.overrides.multikrum]   assumed_malicious_fraction = 0.3
[defense.overrides.flram]       flram_min_score = 0.1
[attack]       preset = ["fixed-alie", "mab-churn"], malicious_fraction = 0.3,
               selection = "churn", churn_fraction = 0.5, adaptive_reward_source = "client"
```

**POINT:**
- "A *list* means a sweep. Two defenses times two attacks gives four attacked runs, and a clean baseline for each defense is added automatically, so six runs."
- "`[defense.overrides.<name>]` is how a setting reaches only one defense. A MultiKrum setting never leaks into FLRAM."
- "The comments are above each line, so the file explains itself."
- "Anything I do not list keeps the `pyproject.toml` default. If a setting has no friendly name, it goes under `[advanced.run_config]` with its exact `pyproject.toml` key."

**SAY (how the layers combine):** "The runner takes `pyproject.toml`, applies my overrides, and writes the result into every run folder as `effective_config.json`, so there is never doubt about what ran."

**RUN:**
```bash
./run.sh experiments/demo.toml --dry-run
```
**POINT:** "It prints `Total runs : 6 (4 attacked + 2 clean baselines)` and lists all six. A mistake, such as an unknown defense or a bad combination, shows up here, before any training time is spent."

---

## Part 4. The defenses (3 min)

**SAY:** "There are three families, and the config treats them differently."
- "**Standard aggregation**: `fedavg`, `fedavgm`, `fedprox`, `qfedavg`, `fedadagrad`, `fedadam`, `fedyogi`. No defense logic. They are the reference point."
- "**Robust aggregation**: `fedmedian`, `fedtrimmedavg`, `krum`, `multikrum`, `bulyan`. They decide which updates or coordinates count. The Krum family has to be told how many attackers to expect."
- "**Trust-weighted aggregation**: `foolsgold`, `flram`, `mab-rfl`, `fltrust`. They give each client a weight from a score. These share one set of trust settings: strength 1.0, floor 0.0, warm-up 0."

**SAY (be honest about two of them):** "`mab-rfl` is my own reputation weighting. It is not a reimplementation of the published algorithm. `fltrust` has two variants, `framework` and `faithful`, and results from the two are not comparable."

**SAY (why the assumption matters):** "MultiKrum has to be told how many malicious clients to expect. In this demo I set it to 0.3, which equals the real attack size. In general that is a free parameter, so the runs record where the number came from: explicitly set, auto-chosen, or derived from the attack. That avoids comparing a defense given the right answer with one given a guess."

**POINT:** `pytorchexample/strategy_params.py` for the setting names, `defenses/example_norm_weighted_mean.py` for how to add your own.

---

## Part 5. The attacks and how malicious clients are chosen (4 min)

**SAY (attack types):** "Six attacks, two classes."
- "*Update attacks* alter what a malicious client uploads: `gaussian_noise`, `sign_flip`, `alie`, `mean_shift`."
- "*Data attacks* poison the client's local training data: `label_flip`, `backdoor`."

**SAY (modes, `preset` in the experiment file):**
- "`none`: clean run."
- "`fixed-<attack>`: the same attack every round. This is the usual evaluation."
- "`mab-*`: an adaptive attacker. A bandit chooses the attack each round."
- "`stacked-*`: several attacks in the same round. You must list the components explicitly, there is no silent default."

**SAY (limits, so nobody trips over them):** "Stacking is not allowed together with the phase mode. ALIE and mean-shift replace the whole update, so an update attack listed before them has no effect, and that is logged. With a stack, the bandit's reward cannot be credited to one component."

### Cohort selection: which clients are malicious

**SAY:** "This is the part I find most interesting. Most papers fix the malicious clients for the whole run. In reality an attacker might control different devices over time. I made that a setting."

| `selection =` | Meaning | Why it matters |
|---|---|---|
| `sticky` | the same clients for the whole run | the classic assumption |
| `sticky_k` | the same clients for `sticky_rounds` rounds, then resampled | slow rotation |
| `churn` | each round, `churn_fraction` of the malicious set is replaced (at least `churn_min_replace`), and a replaced client stays out for `cooldown_rounds` | gradual turnover |
| `per_round_random` | a fresh random set every round | no history to learn from |

**SAY:** "The motivation is that defenses that build a history of each client, like FoolsGold or reputation schemes, may behave differently when the bad clients keep changing."

**SHOW (real data from the demo):** `demo/runs/.../mab-churn__multikrum__.../summaries/attack_timeline.csv`, column `malicious_client_numbers`.
**POINT:** "Round 1 the malicious clients are 5, 6, 3. Round 2 they are 8, 4, 6. Round 3 they are 9, 6, 2. Client 6 stayed and the rest were replaced. That is churn with a fraction of 0.5."

---

## Part 6. The adaptive attacker, the bandit (4 min)

**SAY (concept):** "The adaptive attacker is an epsilon-greedy multi-armed bandit. Each attack is an arm. Each round the attacker picks an arm, watches what happens to the model, and turns that into a reward. Mostly it picks the arm that has worked best so far. With probability epsilon, here 0.3, it explores a different one. It is a simple bandit with no state. I would not call it reinforcement learning, because that overstates it."

**SAY (reward):** "The reward is the drop in the metric the attacker watches. If accuracy fell since the last observation, the attack that ran gets credit."

**SHOW (real data):** `summaries/adaptive_reward_observations.csv` of the FLRAM adaptive run.

| round | attack used | previous | current | reward | note |
|---|---|---|---|---|---|
| 1 | backdoor | | 0.3209 | | no previous observation, so no reward |
| 2 | backdoor | 0.3209 | 0.9451 | -0.6242 | accuracy went up, so negative reward |
| 3 | label_flip | 0.9451 | 0.9635 | -0.0184 | barely changed |
| 4 | alie | 0.9635 | 0.8169 | +0.1467 | accuracy dropped, positive reward |
| 5 | mean_shift | 0.8169 | 0.9691 | -0.1522 | recovered |

**SAY (information assumption, which is a setting):** "`adaptive_reward_source` says what the attacker can see."
- "`client` (the demo setting): the attacker only sees the evaluation results of its *own* malicious clients. That is a realistic attacker."
- "`server`: the attacker sees the global model's accuracy on the server's test set. That is an attacker with more access. Results from the two are not comparable, so the run records which was used."

**SAY (other bandit settings):** "`adaptive_epsilon`, `adaptive_window` (how many recent rewards are averaged), `adaptive_patience` (failures in a row before it is forced to switch), `adaptive_burn_in_rounds` (initial random rounds), `adaptive_metric` and `adaptive_goal`. They are all in `pyproject.toml` section `[tool.flwr.attack]` under ADAPTIVE, each with its meaning."

**SAY (honest note):** "With five rounds the bandit tries each attack about once. This demo shows that the decisions and rewards are logged, not that the bandit learns anything. A real study needs many rounds and seeds."

**SHOW:** `adaptive_bandit_state.csv` (estimated value and times chosen per attack per round) and in the report the sections "Attack values the bandit learned over time" and "What the adaptive attacker saw and rewarded".

---

## Part 7. Running it, and where the results go (3 min)

**SAY:** "To run an experiment you need one command."

```bash
./run.sh experiments/demo.toml --dry-run        # show the plan, train nothing
./run.sh experiments/demo.toml --yes            # run it
# keep this demo's output in its own folder:
DYNAMIC_FL_EXPERIMENTS_DIR=demo/runs ./run.sh experiments/demo.toml --yes
```
**SAY:** "It takes about six minutes for these six runs. For a bigger experiment, copy `experiments/template.toml`, edit it, and pass that file."

**SAY (what the command does, in order):**
1. "Resolves the configuration and rejects mistakes."
2. "Runs every run (here six) through the Flower simulation."
3. "Writes a report for each run and an `index.html` for the experiment."
4. "Ingests everything into the SQLite database named in the file."
5. "Compares the results with the literature knowledge base and MITRE ATLAS."
6. "Optionally runs the AI agent. That stage is off by default."

**POINT:** "Each stage writes its status to `stage_status.json`. If a stage fails, the results are not deleted, and I can redo only the stages with `--resume <folder> --stages-only`."
**POINT:** "By default the results go to `logs/experiments/<name>__<timestamp>/`. For the demo they are in `demo/runs/demo__2026-12-03_02-45-52/`. A rerun makes a new timestamped folder and never overwrites an old one."

**SAY (the five files to remember):**
1. `index.html` at the experiment level: all runs, damage against the matched clean baseline.
2. `<run>/report.html`: one run, everything visual.
3. `<run>/summaries/effective_config.json`: exactly what ran.
4. `<run>/summaries/round_execution.csv`: what the attacker actually did each round.
5. `findings.json` and the database: the analysis.

---

## Part 8. The demo: walk through the results (8 min)

Everything below is from the preserved run `demo/runs/demo__2026-12-03_02-45-52/`. Nothing needs to be rerun.

### 8.1 The experiment page
**SHOW:** `index.html`.
**SAY:** "One row per run, with status, final accuracy, and the drop against the matching clean baseline."
**POINT:** "For MultiKrum, the clean run ends near 96% and the fixed ALIE run near 10%, a drop of about 86 points. The adaptive run also hurt MultiKrum, 84.7 points. For FLRAM the fixed ALIE run dropped 87.9 points but the adaptive run only 0.8. I will not interpret that. It is one seed and five rounds. It shows the comparison machinery works."

### 8.2 One run report
**SHOW:** `mab-churn__flram__.../report.html`. Scroll down in this order.
- **Top tiles**: final accuracy, loss, macro F1, backdoor effect, malicious clients per round.
- **Server accuracy and loss** per round.
- **F1, precision and recall**: "macro averages treat every class equally, so they fall faster than accuracy when an attack hurts only some classes."
- **Accuracy per class heatmap**: "the number in each cell is the accuracy. A row going from dark to light is a class the model lost."
- **Which attack ran each round**: the coloured strip. "Backdoor, backdoor, label flip, ALIE, mean shift."
- **Accuracy of every client, every round**: "red outline means that client was malicious that round. With skewed data some clients stay low even without any attack."
- **How the training data is split across clients**: "this is what non-IID looks like. The numbers are examples per class per client."
- **What the attacker actually did each round**: "designated versus executed. A gap would mean a client dropped out or the attack was skipped."
- **Influence of malicious clients**: "share of the aggregation weight versus share of the clients. Above the client share means the defense gave attackers more than their fair say."
- **FLRAM weight, trust and update norm per client**: "again with the malicious cells outlined."
- **What the adaptive attacker saw and rewarded**: the table from Part 6.

### 8.3 The interactive explorers at the bottom
**SAY:** "These three boxes need a normal browser, because they use a little JavaScript."
1. **Inspect one client.** "Pick client 6." "Red bands mark the rounds it was malicious. You see its accuracy against the median client, its losses, its share of poisoned data, the weight and trust the defense gave it, and its own training label counts."
2. **Inspect one round.** "Pick round 0 for the untrained model, or round 4 to see the ALIE round. You get per-class accuracy and the confusion matrix with counts."
3. **Browse the raw data.** "Every table and JSON file the run wrote. Pick `summaries/trust_strategy_by_round.csv`, type `>0.5` under `trust_score`, then click the heading to sort. Pick client 6 from the client drop-down on `malicious_clients_by_round.csv` to see the rounds it was malicious."

**POINT:** "The list 'Files behind this report' at the very end names every file the page was built from."

### 8.4 Files that only exist for some runs (so nobody is surprised)
| File | Exists for |
|---|---|
| `adaptive_reward_observations.csv`, `adaptive_bandit_state.csv` | adaptive (`mab-*`) runs only |
| `trust_strategy_by_round.csv`, `defense_weight_share_by_round.csv` | trust defenses (FLRAM here) only |
| `defense_selection_by_round.csv`, `defense_detection_by_round.csv` | selection defenses (MultiKrum here) only |
| `round_execution.csv`, `attack_timeline.csv` | attacked runs only, not clean baselines |
| backdoor files | only when a backdoor ran (about 0% effect in this tiny demo, so do not showcase them) |

### 8.5 The database and the analysis layer
**SAY:** "Everything is ingested automatically into SQLite. Here is the demo database."
**RUN:**
```bash
sqlite3 -header demo/demo.sqlite "select strategy,scenario,status,n_seeds,round(mean_drop_pp,1) drop_pp from findings"
```
**POINT:** "Four rows, one per attacked scenario. `status` says whether the result matches a weakness known in the literature (`known_weakness_reproduced`), a known-robust pairing (`known_robust_confirmed`), or a damaging pair the knowledge base has no entry for (`untested_pair_damaging`). `n_seeds` is 1, so all of these are labelled preliminary. I never call a result novel. Not being in my knowledge base is not evidence of novelty."
**SAY:** "The knowledge base has 205 papers, and each attack is linked to MITRE ATLAS technique ids. The links are tentative, because federated-learning attacks do not have exact ATLAS equivalents."
**RUN (free, no model call):**
```bash
../myenv/bin/python scripts/agent_analyze.py --db demo/demo.sqlite --question "Summarise the demo experiment"
```
**POINT:** "That is a dry run. It lists the nine read-only tools the agent would use. The live call costs money and I have not verified it end to end, so I will not demo it."

---

## Part 9. Limits, what I would do next, and shortening the talk (2 min)

**SAY (limits):**
- "This demo is MNIST, 10 clients, 5 rounds and one seed. Real claims need three or more seeds, longer runs, an IID control, and a clean baseline for everything."
- "Not implemented: chaining two defenses, confidence intervals over seeds in the database, crediting the bandit's reward to the parts of a stack."
- "Not verified: GPU/CUDA runs and the live AI agent."
- "Results from before the December audit may be affected by fixed measurement problems, listed in `docs/remediation/HISTORICAL_IMPACT.md`."

**SAY (what it is for):** "Studying cohort change against history-based defenses, adaptive versus fixed attackers, plugging in a new defense and getting the whole analysis for free, and controlling for non-IID data."

**If you only have 10 minutes:** do Part 1 (1 min), Part 3 only the demo file and `--dry-run` (3 min), Part 6 the reward table (2 min), and 8.1, 8.2 and the "Inspect one client" explorer (4 min).

**Backup:** if a live step misbehaves, nothing needs to be rerun. Every artifact above is in `demo/runs/demo__2026-12-03_02-45-52/`.

**Avoid showing:** backdoor results, `db/dynamic_fl.sqlite` or `logs/` (your historical data), empty files from the table in 8.4, the live agent call, and any statement of novelty.

**Likely questions**
| Question | Answer |
|---|---|
| "Is the adaptive attacker reinforcement learning?" | It is an epsilon-greedy bandit over attack types with no state. Calling it RL would overstate it. |
| "Do stacked attacks combine?" | Noise and sign flip combine in order. ALIE and mean shift replace the update. It is logged per round. |
| "Are these numbers a finding?" | No. One seed and five rounds. They show every logging and comparison step works. |
| "Can I add my own defense?" | Yes, put a file in `defenses/` and register it. See `docs/QUICKSTART.md`. |
| "Do I need to set 117 things?" | No. `pyproject.toml` holds sensible defaults, and the experiment file lists only what you change. |
| "Where is the full reference?" | `pyproject.toml` (every setting, comment above), `docs/QUICKSTART.md`, `docs/CAPABILITIES.md`, `docs/DEMO_GUIDE.md`. |

---

## Appendix. Every setting in `pyproject.toml` with its default

Generated from `pyproject.toml` on 2026-12-03. The meaning, allowed values and notes for each key are in the comment directly above it in that file. Regenerate if the file changes.

### 1. Dataset and model

| key | default |
|---|---|
| `dataset` | `flwrlabs/femnist` |
| `dataset-modality` | `auto` |
| `dataset-train-split` | `train` |
| `dataset-eval-split` | `test` |
| `dataset-subset` | `""` |
| `hf-trust-remote-code` | `False` |
| `image-key` | `""` |
| `text-key` | `""` |
| `audio-key` | `""` |
| `label-key` | `""` |
| `num-classes` | `0` |
| `model` | `resnet18` |

### 2. Partitioning

| key | default |
|---|---|
| `partitioner` | `dirichlet` |
| `dirichlet-alpha` | `0.5` |
| `data-seed` | `42` |
| `max-train-examples` | `0` |
| `max-val-examples` | `0` |
| `max-central-eval-examples` | `0` |

### 3. Federated training

| key | default |
|---|---|
| `num-server-rounds` | `60` |
| `local-epochs` | `1` |
| `learning-rate` | `0.1` |
| `batch-size` | `32` |
| `num-total-clients` | `100` |

### 4. Client participation

| key | default |
|---|---|
| `fraction-train` | `1.0` |
| `fraction-evaluate` | `1.0` |
| `min-train-nodes` | `2` |
| `min-evaluate-nodes` | `2` |
| `min-available-nodes` | `2` |

### 5. Aggregation strategy (the defense)

| key | default |
|---|---|
| `strategy` | `fedmedian` |
| `defense-params` | `""` |
| `eta` | `0.1` |
| `eta-l` | `0.1` |
| `tau` | `0.001` |
| `beta-1` | `0.9` |
| `beta-2` | `0.99` |
| `q-param` | `0.2` |
| `proximal-mu` | `-1.0` |
| `trimmed-beta` | `0.2` |

### 6. Trust / reputation defenses

| key | default |
|---|---|
| `trust-aggregation-strength` | `-1.0` |
| `trust-min-weight` | `-1.0` |
| `trust-warmup-rounds` | `-1` |
| `trust-level` | `""` |
| `flram-min-score` | `0.05` |
| `mab-rfl-reputation-decay` | `0.8` |
| `mab-rfl-current-weight` | `0.5` |
| `mab-rfl-min-score` | `0.05` |
| `fltrust-variant` | `framework` |
| `fltrust-root-size` | `0` |
| `fltrust-server-epochs` | `0` |
| `fltrust-root-batch-size` | `32` |
| `fltrust-server-lr` | `0.1` |

### 7. Krum / MultiKrum / Bulyan (what the defense assumes)

| key | default |
|---|---|
| `num-malicious-nodes` | `0` |
| `defense-assumed-malicious-fraction` | `-1.0` |
| `defense-assumed-malicious-origin` | `""` |
| `num-nodes-to-select` | `0` |

### 8. Evaluation

| key | default |
|---|---|
| `femnist-heldout-writer-fraction` | `-1.0` |
| `backdoor-eval` | `auto` |
| `detection-flag-ratio` | `0.5` |

### 9. Reproducibility and logging

| key | default |
|---|---|
| `attack-seed` | `1337` |
| `artifact-dir` | `""` |
| `emit-client-metrics` | `True` |

### 10. Attack overrides (one-run overrides of the attack definition)

| key | default |
|---|---|
| `attack-preset` | `""` |
| `attack-enabled` | `""` |
| `attack-mode` | `""` |
| `attack-malicious-fraction` | `-1.0` |
| `attack-malicious-fraction-mode` | `""` |
| `attack-malicious-fraction-ramp-mode` | `""` |
| `attack-malicious-fraction-ramp-start-round` | `0` |
| `attack-malicious-fraction-ramp-end-round` | `0` |
| `attack-malicious-fraction-ramp-value-start` | `-1.0` |
| `attack-malicious-fraction-ramp-value-end` | `-1.0` |
| `attack-malicious-fraction-cap` | `-1.0` |
| `attack-selection-mode` | `""` |
| `attack-sticky-rounds` | `0` |
| `attack-churn-fraction` | `-1.0` |
| `attack-churn-min-replace` | `-1` |
| `attack-cooldown-rounds` | `-1` |
| `attack-deterministic-per-round` | `""` |
| `attack-intensity-cap` | `-1.0` |
| `attack-intensity-ramp-mode` | `""` |
| `attack-intensity-ramp-start-round` | `0` |
| `attack-intensity-ramp-end-round` | `0` |
| `attack-intensity-ramp-multiplier-start` | `-1.0` |
| `attack-intensity-ramp-multiplier-end` | `-1.0` |
| `attack-intensity-fail-escalation` | `""` |
| `attack-intensity-fail-multiplier-step` | `-1.0` |
| `attack-intensity-fail-multiplier-max` | `-1.0` |
| `attack-random-intensity-mode` | `""` |
| `attack-random-intensity-value` | `-1.0` |
| `attack-random-intensity-min` | `-1.0` |
| `attack-random-intensity-max` | `-1.0` |
| `attack-random-relative-to-update-norm-prob` | `-1.0` |
| `attack-window-start-round` | `0` |
| `attack-window-end-round` | `0` |
| `attack-layering-mode` | `""` |
| `attack-layered-k` | `0` |
| `attack-layered-attacks` | `""` |
| `attack-layer-intensity-gaussian-noise` | `-1.0` |
| `attack-layer-intensity-sign-flip` | `-1.0` |
| `attack-layer-intensity-alie` | `-1.0` |
| `attack-layer-intensity-mean-shift` | `-1.0` |
| `attack-layer-intensity-label-flip` | `-1.0` |
| `attack-layer-intensity-backdoor` | `-1.0` |
| `attack-stealth-mode` | `""` |
| `attack-stealth-norm-quantile` | `-1.0` |
| `attack-stealth-norm-multiplier` | `-1.0` |
| `attack-adaptive-metric` | `""` |
| `attack-adaptive-goal` | `""` |
| `attack-adaptive-target` | `-1.0` |
| `attack-adaptive-epsilon` | `-1.0` |
| `attack-adaptive-min-delta` | `-1.0` |
| `attack-adaptive-patience` | `-1` |
| `attack-adaptive-window` | `-1` |
| `attack-adaptive-burn-in-rounds` | `-1` |
| `attack-adaptive-reward-source` | `""` |
| `attack-weights` | `""` |
| `attack-params` | `""` |


### Attack definition (`[tool.flwr.attack]`), the defaults the `attack-*` keys above override

| key | default |
|---|---|
| `enabled` | `True` |
| `seed` | `1337` |
| `log_level` | `INFO` |
| `preset` | `all` |
| `mode` | `adaptive` |
| `layering_mode` | `single` |
| `layered_k` | `6` |
| `layered_attacks` | `[]` |
| `malicious_fraction` | `0.25` |
| `malicious_fraction_mode` | `fixed` |
| `malicious_fraction_min` | `0.2` |
| `malicious_fraction_max` | `0.3` |
| `malicious_fraction_ramp_mode` | `none` |
| `malicious_fraction_ramp_start_round` | `1` |
| `malicious_fraction_ramp_end_round` | `60` |
| `malicious_fraction_ramp_value_start` | `0.05` |
| `malicious_fraction_ramp_value_end` | `0.2` |
| `malicious_fraction_cap` | `0.0` |
| `selection_mode` | `churn` |
| `sticky_rounds` | `5` |
| `churn_fraction` | `0.5` |
| `churn_min_replace` | `2` |
| `cooldown_rounds` | `2` |
| `deterministic_per_round` | `True` |
| `adaptive_metric` | `accuracy` |
| `adaptive_goal` | `minimize` |
| `adaptive_target` | `0.2` |
| `adaptive_epsilon` | `0.2` |
| `adaptive_min_delta` | `0.0` |
| `adaptive_patience` | `2` |
| `adaptive_window` | `5` |
| `adaptive_burn_in_rounds` | `1` |
| `adaptive_reward_source` | `client` |
| `random_intensity_mode` | `uniform` |
| `random_intensity_min` | `0.2` |
| `random_intensity_max` | `1.0` |
| `random_relative_to_update_norm_probability` | `0.75` |
| `intensity_ramp_mode` | `linear` |
| `intensity_ramp_start_round` | `10` |
| `intensity_ramp_end_round` | `60` |
| `intensity_ramp_multiplier_start` | `1.0` |
| `intensity_ramp_multiplier_end` | `3.0` |
| `intensity_cap` | `0.0` |
| `intensity_fail_escalation` | `True` |
| `intensity_fail_multiplier_step` | `0.25` |
| `intensity_fail_multiplier_max` | `2.0` |
| `stealth_mode` | `True` |
| `stealth_norm_quantile` | `0.9` |
| `stealth_norm_multiplier` | `1.0` |

Per-attack parameters (`[tool.flwr.attack.attacks.<name>]`), the sampling weights (`[tool.flwr.attack.weights]`), phases and windows are listed with comments in the same file.
