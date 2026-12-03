# Quickstart

This repo is a testbed for federated learning attacks and defenses. It is built for trying two things in
particular: **cohort scheduling** (which clients are malicious, and when that set changes) and **bandit
attackers** (an attacker that learns, round by round, which attack hurts the defense most). You describe an
experiment in one TOML file, run one command, and get logs, a database entry, a comparison with the
literature, and an HTML report.

Everything below was run end to end before it was written down.

## At a glance

| Question | Answer |
|---|---|
| Which file do I edit? | Your own experiment file, e.g. `experiments/my-experiment.toml` (copy `experiments/template.toml` or one of `experiments/examples/`). You do not edit `pyproject.toml` to run an experiment. |
| Where is every setting explained? | `pyproject.toml`: every setting with default, allowed values, which defenses/modes read it. Per-defense names, defaults and ranges: `pytorchexample/strategy_params.py`. |
| Run it | `./run.sh experiments/my-experiment.toml` (add `--dry-run` first to see the runs). One file may describe one run or a whole sweep; lists are sweep axes. |
| Results | `logs/experiments/<name>__<time>/index.html`, `stage_status.json` (what each stage did), one folder per run with `report.html`, `summaries/`, `metrics/`. |
| Inspect logs | per run: `summaries/effective_config.json` (what really ran), `round_execution.csv` (per round: replies, designated vs executed attackers, attack components), `attack_timeline.csv`, `trust_strategy_by_round.csv` / `defense_detection_by_round.csv`, `confusion_matrix.csv`, `runtime_warnings.csv`; `metrics/evaluate_server_round0.csv` is the untrained model. |
| Verify the framework | `python scripts/verify_framework.py --quick` (no training) or without `--quick` (real small runs). |

**Defenses** (`[defense] name = ...`; settings go in `[defense.overrides.<name>]`, so one defense's setting can never reach another):

| Defense | Own settings (default) | Notes |
|---|---|---|
| `fedavg`, `fedavgm` | none | no defense |
| `fedprox` | `proximal_mu` (required, > 0) | no default on purpose: 0 is plain FedAvg |
| `qfedavg` | `q_param` (0.2) | |
| `fedadagrad`, `fedadam`, `fedyogi` | `eta` 0.1, `eta_l` 0.1, `tau` 0.001 (+ `beta_1` 0.9, `beta_2` 0.99 for adam/yogi) | |
| `fedmedian` | none | no trust layer, no detection log |
| `fedtrimmedavg` | `trimmed_beta` (0.2; 0.24 in experiment files) | must exceed the malicious fraction to help |
| `krum`, `multikrum`, `bulyan` | `assumed_malicious_fraction` (or `num-malicious-nodes`), `num-nodes-to-select` (multikrum) | resolved automatically when unset; recorded as explicit / auto-resolved / derived-from-ground-truth |
| `foolsgold` | none | shared trust settings |
| `flram` | `flram_min_score` (0.05) | shared trust settings |
| `mab-rfl` | `mab_rfl_reputation_decay` 0.8, `mab_rfl_current_weight` 0.5, `mab_rfl_min_score` 0.05 | a custom reputation weighting, not the published algorithm |
| `fltrust` | `fltrust_variant` (`framework` or `faithful`), root size / epochs / batch size / lr | shared trust settings apply to `framework` only |

Shared trust settings (`trust_strength` 1.0, `trust_min_weight` 0.0, `trust_warmup_rounds` 0, or `trust_level`) apply only to
FoolsGold, FLRAM, MAB-RFL and FLTrust `framework`; they are ignored (and not recorded) for the other defenses.
Several defenses in one file are evaluated **independently**; composing defenses is not implemented.

**Attack modes** (`[attack] preset = ...`, names in `experiments/presets/attacks.toml`): `none` (clean), `fixed-*` (one attack every
round), `mab-sticky|churn|random` (epsilon-greedy bandit picks the attack), `stacked-*` (several attacks per round, components listed
explicitly). Cohort selection: `per_round_random`, `sticky`, `sticky_k`, `churn`. Unsupported combinations are rejected with a message:
layering with `phase` mode, `fixed` layering without a component list, unknown names. Known limits: `alie`/`mean_shift` replace the whole
update (components listed before them have no effect, `round_execution.csv` shows it) and the bandit reward cannot be attributed to the
components of a stack.

**Optional stages** (`[experiment]`): `database = true|false|"path"`, `findings = true|false` (literature and ATLAS comparison, free),
`agent = true` (paid model analysis through nine read-only tools; needs `ANTHROPIC_API_KEY` and `agent_model`; **off by default**; without
a key it is skipped and nothing is called). A stage that fails never removes results; redo it with
`./run.sh <file> --resume <folder> --stages-only`. Each stage's status is in `stage_status.json` and printed at the end.

**FEMNIST** now evaluates on held-out writers by default (`heldout-writers-v1`, 10% of the writers). For the older evaluation on the
clients' own training data set `femnist-heldout-writer-fraction = 0` under `[advanced.run_config]`. The two protocols are never paired or pooled.

Verified examples (each ran end to end on CPU/MPS with MNIST): `experiments/examples/` has `clean`, `fixed-attack`, `trust-defense`,
`krum-trimmed`, `adaptive`, `stacked` and `sweep`.

## 1. Install (once)

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Python 3.10 or newer. `./run.sh` finds Python in this order: `$DYNAMIC_FL_PYTHON`, `../myenv/bin/python`,
`./.venv/bin/python`, then `python3`. The first run downloads the dataset from Hugging Face, so it needs
network access (you may see a harmless "unauthenticated requests" warning).

## 2. Check your setup without training anything

```bash
./run.sh experiments/quick-test.toml --dry-run
```

This validates the file, shows every run that would start (one clean baseline per defense, plus the attacked
runs), and stops. Mistakes such as an unknown defense, a bad value, or a dataset and model that do not fit
together are reported here, before any time is spent.

To check that the whole framework works on your machine (static checks, unit tests, and real 2-3 round runs of a clean
baseline, a fixed attack, the bandit, a changing cohort, a selection defense, a trust defense and a small sweep):

```bash
python scripts/verify_framework.py --quick     # about a minute, no training
python scripts/verify_framework.py             # about 10 minutes, trains small MNIST runs in a temporary folder
```

It prints one status per check (PASS, FAIL, PARTIAL, SKIPPED, BLOCKED, NOT IMPLEMENTED, NOT APPLICABLE) and exits 1 only when
something FAILs. `--json out.json` writes the same result for scripts. It uses a scratch database and never calls a paid model.

## 3. Run a small experiment

```bash
./run.sh experiments/quick-test.toml
```

Two defenses, two attacks, 3 rounds, 10 clients. Expect roughly a minute or two per run on a laptop. When it
finishes it prints the path of the results page:

```
logs/experiments/quick-test__<timestamp>/index.html
```

Open it. The top shows one card per defense and attack with a plain-language status, then a damage matrix
(accuracy lost against the matching clean baseline, in percentage points), then every run with a link to its
own report. Each run folder also holds its raw CSVs, its config snapshot, and `report.html` (accuracy, F1,
precision, recall, per-class accuracy, per-client accuracy, which attack ran each round, what the bandit
learned, defense trust scores, and the settings that were used).

3 rounds and 10 clients are far too small to say anything about robustness. They only prove the pipeline works.

## 4. Try cohort scheduling

```bash
./run.sh experiments/cohort-scheduling.toml
```

One fixed attack (ALIE) against FedMedian, with the malicious clients chosen three different ways: `sticky`
(the same clients all run), `churn` (some replaced every round), and `per_round_random` (a fresh set each
round). The sweep is just a list in the file:

```toml
[attack]
preset = "fixed-alie"
selection = ["sticky", "churn", "per_round_random"]
churn_fraction = 0.5
```

Each value becomes its own run and its own finding. Other cohort knobs: `churn_min_replace`,
`cooldown_rounds`, `sticky_rounds`, `malicious_fraction`, `start_round` (delayed onset).

## 5. Try a bandit attacker

```bash
./run.sh experiments/bandit-knobs.toml
```

The attacker picks one of its attacks each round with an epsilon-greedy bandit. The file sweeps the
exploration rate, limits the attacks it may choose from, and reads its reward from the global test accuracy:

```toml
[attack]
preset = "mab-churn"
epsilon = [0.05, 0.5]
arms = ["sign_flip", "alie", "mean_shift"]
reward_source = "server"
```

Open a run's `report.html` and look at "What the adaptive attacker learned" and "Attack values the bandit
learned over time". Other bandit knobs: `window`, `patience`, `burn_in_rounds`, `min_delta`, `metric`,
`goal`, `target`. To change how strong an individual attack is, use `params = { sign_flip = { alpha = 2.0 } }`.

## 6. Write your own experiment

```bash
cp experiments/template.toml my-experiment.toml      # the commented lines list every knob
./run.sh my-experiment.toml --dry-run
./run.sh my-experiment.toml
```

Or edit `experiment.toml` in the repo root and just type `./run.sh` (delete that file and `./run.sh` goes back
to one run from `pyproject.toml`). Rules of thumb:

- Write one value, or a **list to sweep**. Lists are combined, and a clean baseline is added for every
  defense and seed, so damage is always measured against a matched clean run.
- Use 3 or more `seeds` before drawing conclusions. One seed shows what happened once.
- Anything in `pyproject.toml` can be reached: `[advanced.run_config]` takes raw key names, and any
  `attack-*` key works in `[attack]` with underscores and no prefix.
- Hangs: the shipped examples set `timeout_minutes = 10` and `retries = 1`, so a run that stops making progress is stopped and retried instead of blocking the experiment forever. Your own files have no limit unless you set one.

## 7. Add your own defense

Create a file in `defenses/` (for example `defenses/my_defense.py`):

```python
from pytorchexample.defense_api import WeightedDefense
from pytorchexample.defense_registry import register_defense

@register_defense("my-defense")
class MyDefense(WeightedDefense):
    def client_weights(self, server_round, clients):
        # clients: [{"client_id", "norm", "delta", "num_examples"}, ...]
        return {c["client_id"]: 1.0 for c in clients}   # a weight from 0 to 1 per client; 0 = excluded
```

Then use it by name: `[defense] name = "my-defense"`. Attacks are injected into it automatically, and its
weights show up in the report's trust charts. `defenses/example_norm_weighted_mean.py` is a complete working
example (`name = "norm-weighted-mean"`). For anything that is not a weighted average (a median, clustering),
subclass Flower's `FedAvg` and override `aggregate_train`; `@register_defense` works for any such class.
Settings for your defense go in `[defense] params = { clip_factor = 1.5 }`.

## 8. The database and the literature comparison

By default results are stored in `db/dynamic_fl.sqlite` (set `database = false` in the experiment to skip it,
or give a path to use another file, or set `DYNAMIC_FL_DB`). The database also holds a knowledge base of 205
papers and the MITRE ATLAS techniques this project maps to. After each experiment, every defense and attack
pair gets a status in `findings.json` and on the results page:

| Status | Meaning |
|---|---|
| known weakness reproduced | the literature says this attack beats this defense, and damage was seen |
| more robust than literature suggests | the literature says it should hurt, but little damage was seen |
| robust, as literature suggests | reported robust, and little damage was seen |
| candidate weakness | damage was seen where the literature says robust, or the pair is not in the knowledge base |
| not in knowledge base | no literature entry (this is what your own defense gets), which is not evidence of novelty |
| no clean baseline | damage cannot be measured |

These are descriptions of one experiment, not claims. The page lists caveats on every card (few seeds, short
runs, small federation, no IID control). A confirmed finding needs several seeds, longer runs, an IID
control, and a check against the literature. The ATLAS mapping from attack to technique is a tentative
judgement; technique names and tactics were verified against ATLAS v2026.11.

### Where each stage lives and how to retry one

| Stage | Command | Paid? |
|---|---|---|
| Training, per-run report | `./run.sh <file>.toml` | no |
| Database store, findings, results page | part of the same command; redo only these with `./run.sh <file>.toml --resume <folder> --stages-only` (nothing is retrained) | no |
| Old-style sweep into the database | `./run_thesis_sweep.sh ... --ingest-db` (off by default) | no |
| Knowledge base / ATLAS audit | `python scripts/kb_audit.py` | no |
| Agent analysis with read-only tools | `[experiment] agent = true` in the file (needs `ANTHROPIC_API_KEY` + `agent_model`), or by hand `python scripts/agent_analyze.py --db db/dynamic_fl.sqlite --question "..."` (prints the tools only; add `--live` for a real call) | **yes, only when enabled / `--live`** |
| Old LLM sweep analysis | `./run_thesis_sweep.sh ... --llm-analysis` or `CALL_LLM_ANALYSIS=1 ./run.sh` | **yes, opt-in** |

What is recorded for each run: `summaries/effective_config.json` (what the run really used, incl. auto-computed values, git
commit, protocol versions), `round_execution.csv` (attacks designated vs executed), `defense_detection_by_round.csv` or
`defense_weight_share_by_round.csv`, `confusion_matrix.csv`, `runtime_warnings.csv`. Defenses that assume a number of malicious
clients (Krum, MultiKrum, Bulyan) should get `assumed_malicious_fraction` in `[defense]` so the clean baseline and the attacked
runs use the same defense. FEMNIST evaluates on held-out writers by default; `femnist-heldout-writer-fraction = 0` selects the older protocol (see "At a glance").

## 9. Troubleshooting

| What you see | What to do |
|---|---|
| `Pre-flight check failed` | read the ERROR lines; they name the setting and the allowed values |
| `not declared in pyproject.toml [tool.flwr.app.config]` | the key must be declared there before it can be overridden |
| `num-total-clients ... must match` | set `clients` in `[training]`; the launcher sets the federation size for you |
| a run shows `failed` in `runs.csv` | open that run's folder (marked `__FAILED__`) and read `stdout.log` |
| the experiment was interrupted | `./run.sh <file> --resume logs/experiments/<folder>`; finished runs are skipped |
| `ModuleNotFoundError: flwr` | the interpreter is wrong; see step 1 or set `DYNAMIC_FL_PYTHON` |

For the full inventory of what the framework does and how each piece is configured, see `CAPABILITIES.md`.
