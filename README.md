# Federated Learning Project (Simple Guide)

This repo runs a small federated learning setup in Python.
It also saves logs and metrics so you can compare runs.

## What you need

- Python 3.10+
- A virtual environment (optional but recommended)

## Install

From the project root:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

`./run.sh` and `./run_thesis_sweep.sh` look for Python in this order: `$DYNAMIC_FL_PYTHON`,
`../myenv/bin/python`, `./.venv/bin/python`, then `python3`. The chosen one must be able to
`import flwr`. To use a specific interpreter: `DYNAMIC_FL_PYTHON=/path/to/python ./run.sh`.

## Start here

This repo is a testbed for federated learning attacks and defenses, built for trying **cohort scheduling**
(which clients are malicious and when that set changes) and **bandit attackers** (an attacker that learns which
attack hurts a defense most). New here? Read `docs/QUICKSTART.md`: install, a 3-minute check, then one
example for cohort scheduling and one for bandit knobs.

```bash
./run.sh experiments/my-experiment.toml --dry-run   # validate and show the plan, run nothing
./run.sh experiments/my-experiment.toml             # run it; the file decides single run or sweep; prints the results page path
./run.sh                                            # run the experiment.toml in the repo root
```

**The short version.** Edit an experiment file (copy one of `experiments/examples/`: `clean`, `fixed-attack`, `trust-defense`,
`krum-trimmed`, `adaptive`, `stacked`, `sweep`), run it with the command above, open `logs/experiments/<name>__<time>/index.html`.
Every setting, its allowed values and which defenses read it is documented in `pyproject.toml`; per-defense settings go in
`[defense.overrides.<name>]`. Supported defenses, attack modes, optional stages (database, literature comparison, paid agent analysis,
all off or free by default) and how to verify are listed in `docs/QUICKSTART.md` ("At a glance") and `docs/CAPABILITIES.md`.

You describe an experiment in one TOML file: write a single value or a list for any setting (lists become a
sweep, and a clean baseline is added for every defense and seed). `experiments/template.toml` lists every
knob; `experiments/cohort-scheduling.toml` and `experiments/bandit-knobs.toml` are small ready-to-run
examples. One command then produces the logs (one folder per run), a database entry, a comparison with a
205-paper literature knowledge base and the MITRE ATLAS techniques, and an HTML report:
`logs/experiments/<name>__<time>/index.html`.

Check that everything works on your machine with `python scripts/verify_framework.py --quick` (about a minute) or without
`--quick` (real 2-3 round runs, about 10 minutes). Each check reports PASS, FAIL, PARTIAL, SKIPPED, BLOCKED, NOT IMPLEMENTED or
NOT APPLICABLE. Honest caveats of the current state are in `docs/remediation/REMEDIATION.md` and `docs/remediation/HISTORICAL_IMPACT.md`
(which earlier results may be affected by the 2026-12 audit).

Other ways to run:

```bash
./run.sh --preflight                     # check pyproject.toml's single-run config without training
./run.sh --single                        # one run from pyproject.toml even if experiment.toml exists
./run_thesis_sweep.sh --name my_sweep    # the older pipe-delimited sweep format (defaults to the small pilot file)
```

Add your own defense by dropping a file in `defenses/` with `@register_defense("my-defense")` (see
`defenses/example_norm_weighted_mean.py`). `pyproject.toml` is still the base configuration that every run
starts from, and Flower requires it; experiment files override it per run.

After a single run, `./run.sh` stores it in the database and writes `report.html`. Extras are opt-in:
`RUN_DB_ANALYSIS=1`, `RUN_NOTEBOOK=1`, `CALL_LLM_ANALYSIS=1` (needs `ANTHROPIC_API_KEY`); `STORE_IN_DB=0`
skips the database. For the full inventory of what the framework can do, see `docs/CAPABILITIES.md`.

## Run a basic experiment (plain Flower)

```bash
flwr run .
```

The checked-in defaults are an attacked research configuration, not a clean
baseline: FedMedian on non-IID FEMNIST for 60 rounds with a 25% adaptive churn
attacker. Use `attack-enabled=false` or `attack-preset="off"` for a clean run.
The default seed is fixed at 1337 so an unmodified run is reproducible.

## Launch the Dashboard

The dashboard keeps the current `pyproject.toml` defaults and launches experiments
through `./run.sh`, then streams live progress and exposes artifacts in the browser.

Install the optional dashboard dependencies:

```bash
pip install -e ".[dashboard]"
```

Start the app:

```bash
dynamic-fl-dashboard
```

Then open:

```text
http://127.0.0.1:8000
```

## Save logs and metrics per run

This script runs a training job and writes a folder under `logs/`.

```bash
python scripts/run_simulation_and_log.py
```

Optional options:

```bash
python scripts/run_simulation_and_log.py --federation local-simulation-gpu
python scripts/run_simulation_and_log.py --run-config "num-server-rounds=5 local-epochs=2"
```

When launched through the runner, the final checkpoint is saved at
`logs/<run-name>/checkpoints/final_model.pt` with the rest of that run's
artifacts.

A single run through `./run.sh --single` (or `./run.sh` when there is no `experiment.toml`) does local
analysis, writes `report.html`, and stores the run in the database. Everything that needs a network or extra
software is opt-in, so nothing leaves your machine by default:

```bash
RUN_NOTEBOOK=1 ./run.sh --single        # also write a Jupyter notebook report
CALL_LLM_ANALYSIS=1 ./run.sh --single   # also call the Claude API (needs ANTHROPIC_API_KEY)
STORE_IN_DB=0 ./run.sh --single         # skip the database
```


## Run a sweep (multiple strategies, automated analysis)

The main workflow is automated with `run_thesis_sweep.sh`:

```bash
./run_thesis_sweep.sh --name my_sweep
```

Key options:
- `--strategies "bulyan,multikrum,fedtrimmedavg"` (comma-separated list)
- `--sweeps-file docs/thesis_sweeps.conf` (custom sweep scenarios)
- `--llm-analysis` (run LLM analysis after each strategy)
- `--llm-model claude-opus-4-6` (specify LLM model)

Example (all strategies, with LLM analysis):

```bash
./run_thesis_sweep.sh --name thesis --strategies "bulyan,multikrum,fedtrimmedavg" --llm-analysis --llm-model claude-opus-4-6
```

For each strategy, the script writes:
- `sweep_settings.csv` (run configs)
- `sweep_summary.txt` (metrics summary)
- `llm_comprehensive_payload.json` (LLM input)
- `llm_comprehensive_analysis.md` (LLM markdown report)

See all options with:
```bash
./run_thesis_sweep.sh --help
```

## LLM Vulnerability Analysis

You can generate comprehensive, vulnerability-focused reports from all sweep results using an LLM (Claude via Anthropic/Azure).

**Setup:**
1. Install the SDK:
  ```bash
  pip install anthropic
  ```
2. Fill your credentials in `.env` at the project root:
  ```bash
  ANTHROPIC_API_KEY=...
  ANTHROPIC_BASE_URL=...
  ANTHROPIC_MODEL=claude-opus-4-6
  ```

**Manual analysis:**
```bash
python scripts/llm_sweep_analysis.py --sweeps-root logs/sweeps/FEMNIST_2026-04-02 --call-api
```
Replace the path with your sweep folder as needed.

**Automatic analysis:**
Add `--llm-analysis` to your sweep command (see above). This will run the LLM analysis after each strategy completes.

**Outputs:**
- `llm_comprehensive_payload.json` (per-strategy LLM input)
- `llm_comprehensive_analysis.md` (per-strategy LLM markdown report)
- `llm_global_analysis.md` (cross-strategy synthesis, if multiple strategies)

**How it works:**
- The script aggregates all metrics, summaries, and attack logs for each strategy.
- It sends a single request per strategy to the LLM (Claude), with a max token limit (default 7000 output tokens).
- Only strategies that support explicit malicious client selection (e.g., MultiKrum, Krum) will report `malicious_selected_fraction`.
- All results are written as markdown for easy review.

**Tip:** You can preview markdown files in VS Code by right-clicking the file and selecting "Open Preview" or pressing `Cmd+Shift+V` (Mac) or `Ctrl+Shift+V` (Windows/Linux).

See also: [docs/how_to_run_llm_sweep_analysis.md](docs/how_to_run_llm_sweep_analysis.md)

## Change settings

`pyproject.toml` is the commented reference of every setting (defaults, allowed values, which defenses and modes use each one).
To run an experiment you write an experiment file instead (see "Start here"); edit `pyproject.toml` only to change the defaults of plain
`flwr run` / `./run.sh --single` runs.

## Where outputs go

Each run creates a folder like this:

```text
logs/<run-name>/
  stdout.log
  stderr.log
  meta.json
  metrics/
  graphs/
  summaries/
```

## Project layout

```text
dynamic_fl/
  experiment.toml            your experiment (./run.sh with no argument runs this)
  experiments/               template.toml, ready-to-run examples, presets/ (attack and defense bundles)
  defenses/                  your own defenses (plugins, see example_norm_weighted_mean.py)
  pytorchexample/
    client_app.py, server_app.py, task.py   the Flower app, attack engine, built-in defenses
    defense_registry.py, defense_api.py     the plugin system
  scripts/
    run_experiment.py        runs an experiment file; experiment_plan.py expands it into runs
    preflight.py             validation before training
    generate_html_report.py  per-run report; generate_experiment_html.py = results page
    run_simulation_and_log.py   runs one simulation and writes its log folder
  db/                        SQLite schema, ingest, knowledge base (205 papers), ATLAS mapping, comparison
  docs/QUICKSTART.md         start here; docs/CAPABILITIES.md = full inventory
  tests/
  pyproject.toml             base configuration (Flower requires it)
  run.sh, run_thesis_sweep.sh
```
