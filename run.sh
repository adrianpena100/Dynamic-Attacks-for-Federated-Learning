#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Silence Ray's recurring FutureWarning about accelerator env vars.
export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO="${RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO:-0}"

# Preserve per-client metric logs (Ray log dedup breaks per-client time series).
export RAY_DEDUP_LOGS="${RAY_DEDUP_LOGS:-0}"

# Pick the Python interpreter (override with DYNAMIC_FL_PYTHON=/path/to/python).
source "$ROOT_DIR/scripts/resolve_python.sh"
resolve_python "$ROOT_DIR" || exit 1

# --- Experiment mode: ./run.sh experiments/foo.toml [--dry-run] [--yes] [--resume DIR] ---
# One file, many runs: lists in the file become a sweep and clean baselines are added automatically.
if [[ "${1:-}" == *.toml ]]; then
  exec "$PYTHON_BIN" "$ROOT_DIR/scripts/run_experiment.py" "$@"
fi

# --- No arguments, or only experiment flags, and an experiment.toml at the repo root: run that experiment ---
# Delete experiment.toml to get the old behavior (one run from pyproject.toml).
# ./run.sh --single [--run-config "..."]  forces one run from pyproject.toml even when experiment.toml exists
# (the dashboard uses this).
SINGLE_RUN=0
for a in "$@"; do if [[ "$a" == "--single" ]]; then SINGLE_RUN=1; fi; done
if [[ "$SINGLE_RUN" == "1" ]]; then
  ARGS_NO_SINGLE=()
  for a in "$@"; do if [[ "$a" != "--single" ]]; then ARGS_NO_SINGLE+=("$a"); fi; done
  set -- ${ARGS_NO_SINGLE[@]+"${ARGS_NO_SINGLE[@]}"}
elif [[ -f "$ROOT_DIR/experiment.toml" ]]; then
  case "${1:-}" in
    ""|--dry-run|--yes|--resume|--skip-preflight)
      exec "$PYTHON_BIN" "$ROOT_DIR/scripts/run_experiment.py" "$ROOT_DIR/experiment.toml" "$@" ;;
  esac
fi

# --- Pre-flight check: validate dataset / model / partitioner / attack before training ---
# ./run.sh --preflight [--run-config "..."]   checks only, trains nothing.
# SKIP_PREFLIGHT=1 ./run.sh                   skips the automatic check.
PREFLIGHT_ONLY=0
ARGS=()
for a in "$@"; do
  if [[ "$a" == "--preflight" ]]; then PREFLIGHT_ONLY=1; else ARGS+=("$a"); fi
done
set -- ${ARGS[@]+"${ARGS[@]}"}

PF_ARGS=()
prev=""
for a in "$@"; do
  if [[ "$prev" == "--run-config" ]]; then PF_ARGS+=(--run-config "$a"); fi
  if [[ "$prev" == "--federation" ]]; then PF_ARGS+=(--federation "$a"); fi
  prev="$a"
done

if [[ "$PREFLIGHT_ONLY" == "1" || "${SKIP_PREFLIGHT:-0}" != "1" ]]; then
  "$PYTHON_BIN" "$ROOT_DIR/scripts/preflight.py" ${PF_ARGS[@]+"${PF_ARGS[@]}"} || {
    echo "Pre-flight check failed. Fix the errors above (or SKIP_PREFLIGHT=1 to override)." >&2
    exit 1
  }
fi
if [[ "$PREFLIGHT_ONLY" == "1" ]]; then exit 0; fi

# --- Run simulation and capture output directory ---
RUN_OUTPUT_DIR=""
if [[ "$#" -eq 0 ]]; then
  # Default run: use only pyproject.toml config.
  # This keeps "./run.sh" as the simplest entrypoint; override via args if needed.
  RUN_OUTPUT_DIR=$("$PYTHON_BIN" "$ROOT_DIR/scripts/run_simulation_and_log.py" \
    --project-root "$ROOT_DIR" --print-log-dir)
else
  # Passthrough mode (keeps backwards compatibility).
  RUN_OUTPUT_DIR=$("$PYTHON_BIN" "$ROOT_DIR/scripts/run_simulation_and_log.py" \
    --project-root "$ROOT_DIR" --print-log-dir "$@")
fi

# If the simulation script does not print the log dir, fallback to latest log dir
if [[ ! -d "$RUN_OUTPUT_DIR" ]]; then
  RUN_OUTPUT_DIR=$(ls -td "$ROOT_DIR"/logs/*__*__*__* 2>/dev/null | head -n1)
fi

if [[ -d "$RUN_OUTPUT_DIR" ]]; then
  # 1. Per-run terminal analysis (reads CSVs, no DB dependency)
  "$PYTHON_BIN" "$ROOT_DIR/scripts/post_run_analysis.py" "$RUN_OUTPUT_DIR"

  # 1b. Self-contained HTML report (no API key, no database, works offline)
  "$PYTHON_BIN" "$ROOT_DIR/scripts/generate_html_report.py" "$RUN_OUTPUT_DIR" \
    || echo "Warning: HTML report could not be generated." >&2

  # 2. Store the run in the results database (STORE_IN_DB=0 to skip). A problem here never discards the logs.
  if [[ "${STORE_IN_DB:-1}" != "0" ]]; then
    "$PYTHON_BIN" "$ROOT_DIR/db/ingest.py" "$RUN_OUTPUT_DIR" \
      || echo "Warning: could not store the run in the database. Logs are intact; retry: python db/ingest.py $RUN_OUTPUT_DIR" >&2
  fi

  # Optional extras, all off by default (they need Jupyter, an API key, or take a while):
  #   RUN_DB_ANALYSIS=1   rebuild the global vulnerability report from the whole database
  #   RUN_NOTEBOOK=1      write a Jupyter notebook report for this run
  #   CALL_LLM_ANALYSIS=1 LLM analysis (needs ANTHROPIC_API_KEY)
  if [[ "${RUN_DB_ANALYSIS:-0}" == "1" ]]; then
    "$PYTHON_BIN" "$ROOT_DIR/db/analyze.py" || echo "Warning: DB analysis had issues." >&2
  fi
  if [[ "${RUN_NOTEBOOK:-0}" == "1" ]]; then
    "$PYTHON_BIN" "$ROOT_DIR/scripts/generate_run_report.py" "$RUN_OUTPUT_DIR" \
      || echo "Warning: notebook report failed." >&2
  fi
  if [[ "${CALL_LLM_ANALYSIS:-0}" == "1" ]]; then
    "$PYTHON_BIN" "$ROOT_DIR/scripts/llm_sweep_analysis.py" \
      --sweeps-root "$RUN_OUTPUT_DIR" --call-api \
      || echo "Warning: LLM analysis failed (API key or network issue)." >&2
  fi
  if [[ -f "$RUN_OUTPUT_DIR/report.html" ]]; then
    echo ""
    echo "Done. Open your results:  $RUN_OUTPUT_DIR/report.html"
  fi
else
  echo "Warning: Could not determine run output directory for analysis." >&2
fi
