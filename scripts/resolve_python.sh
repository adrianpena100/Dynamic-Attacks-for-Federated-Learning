#!/usr/bin/env bash
# Picks the Python interpreter used by run.sh and run_thesis_sweep.sh.
#
# Usage, from a script that has already set ROOT_DIR:
#   source "$ROOT_DIR/scripts/resolve_python.sh"
#   resolve_python "$ROOT_DIR" || exit 1
#   "$PYTHON_BIN" ...
#
# Order of preference:
#   1. $DYNAMIC_FL_PYTHON  (explicit override)
#   2. ../myenv/bin/python (the original layout)
#   3. ./.venv/bin/python  (the usual location for a venv inside the repo)
#   4. python3 on PATH
# The chosen interpreter must be able to import flwr, otherwise a fix-it message is printed.

resolve_python() {
  local root="$1"
  local candidate=""

  if [[ -n "${DYNAMIC_FL_PYTHON:-}" ]]; then
    candidate="$DYNAMIC_FL_PYTHON"
    if [[ ! -x "$candidate" ]]; then
      echo "Error: DYNAMIC_FL_PYTHON is set but is not an executable file: $candidate" >&2
      return 1
    fi
  elif [[ -x "$root/../myenv/bin/python" ]]; then
    candidate="$root/../myenv/bin/python"
  elif [[ -x "$root/.venv/bin/python" ]]; then
    candidate="$root/.venv/bin/python"
  elif command -v python3 >/dev/null 2>&1; then
    candidate="$(command -v python3)"
  else
    echo "Error: no Python interpreter found." >&2
    echo "  Create a venv (python3 -m venv .venv) and run: .venv/bin/pip install -r requirements.txt" >&2
    echo "  Or point to one: DYNAMIC_FL_PYTHON=/path/to/python ./run.sh" >&2
    return 1
  fi

  if ! "$candidate" -c "import flwr" >/dev/null 2>&1; then
    echo "Error: $candidate cannot import flwr, so the environment is not set up." >&2
    echo "  Install the dependencies: $candidate -m pip install -r requirements.txt" >&2
    echo "  Or point to another interpreter: DYNAMIC_FL_PYTHON=/path/to/python ./run.sh" >&2
    return 1
  fi

  PYTHON_BIN="$candidate"
}
