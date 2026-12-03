#!/usr/bin/env python3
"""Pre-flight check: show what a run WILL do and catch bad combinations before training.

Read-only. It merges the pyproject.toml defaults with optional overrides, asks
pytorchexample/task.py to resolve the dataset / model / partitioner / attack, and
runs a few extra compatibility checks. It does not train and it does not download
data for the registered datasets (unregistered datasets are probed with a tiny
HF sample, which needs network access).

Usage:
  python scripts/preflight.py
  python scripts/preflight.py --run-config 'dataset="uoft-cs/cifar10" partitioner="iid" model="resnet18"'
  ./run.sh --preflight               (same thing through the launcher)

Exit code: 0 = no errors (warnings are fine), 1 = at least one error.
"""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    import tomllib  # py3.11+
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore

KNOWN_PARTITIONERS = {"iid", "dirichlet", "natural"}


def _parse_value(raw: str) -> Any:
    """Parse an override value the way TOML would (numbers, bools, quoted strings)."""
    raw = raw.strip()
    try:
        return tomllib.loads(f"v = {raw}")["v"]
    except Exception:
        return raw.strip('"').strip("'")


def parse_overrides(text: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for token in shlex.split(text or ""):
        if "=" not in token:
            continue
        k, v = token.split("=", 1)
        if k.strip():
            out[k.strip()] = _parse_value(v)
    return out


def load_config(overrides: Dict[str, Any], federation: str | None) -> Tuple[Dict[str, Any], str, int]:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    flwr = data.get("tool", {}).get("flwr", {})
    cfg: Dict[str, Any] = dict(flwr.get("app", {}).get("config", {}))
    cfg.update(overrides)
    feds = flwr.get("federations", {})
    fed_name = federation or feds.get("default", "local-simulation")
    supernodes = int(feds.get(fed_name, {}).get("options", {}).get("num-supernodes", 0) or 0)
    return cfg, fed_name, supernodes


def analyze(overrides: Dict[str, Any], federation: str | None = None,
            federation_overrides: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Resolve and check one run config. Returns a dict; never prints. Used by main() and run_experiment.py."""
    errors: List[str] = []
    warnings: List[str] = []

    cfg, fed_name, supernodes = load_config(overrides, federation)
    for k, v in (federation_overrides or {}).items():
        if k.split(".")[-1] == "num-supernodes":      # accept "options.num-supernodes" or the short form
            supernodes = int(v)

    # Heavy import (torch) happens here, so --help stays fast.
    from pytorchexample import task

    dataset = str(cfg.get("dataset", ""))
    partitioner = str(cfg.get("partitioner", "iid")).strip().lower()
    strategy = str(cfg.get("strategy", "")).strip().lower()
    num_clients = int(cfg.get("num-total-clients", 0) or 0)
    rounds = int(cfg.get("num-server-rounds", 0) or 0)

    # 1. Dataset + model resolution (reuses the code the real run uses).
    spec = None
    resolved: Dict[str, Any] = {}
    try:
        resolved = task.describe_resolution(cfg)
        spec, _ = task.get_task_from_run_config(cfg)
    except task.ConfigurationError as e:
        errors.append(f"Dataset/model: {e}")
    except RuntimeError as e:
        errors.append(f"Dataset/model: {e}")
    except Exception as e:  # report, never hide: the real run would hit the same error
        errors.append(f"Could not resolve dataset {dataset!r}: {type(e).__name__}: {e}")

    # 2. Partitioner checks.
    if partitioner not in KNOWN_PARTITIONERS:
        errors.append(f"partitioner={partitioner!r} is not one of {sorted(KNOWN_PARTITIONERS)}")
    if partitioner == "natural" and spec is not None and not spec.natural_partition_key:
        errors.append(
            f"partitioner='natural' needs a dataset with real client identity, but {dataset!r} has none. "
            "Use 'dirichlet' or 'iid'."
        )
    if partitioner == "dirichlet":
        alpha = float(cfg.get("dirichlet-alpha", 0) or 0)
        if alpha <= 0:
            errors.append(f"dirichlet-alpha must be > 0 (got {alpha})")
        elif alpha < 0.1:
            warnings.append(f"dirichlet-alpha={alpha} is extremely non-IID; some clients may get almost no data.")
    if partitioner == "natural" and spec is not None and spec.natural_partition_key:
        warnings.append(
            "partitioner='natural': the number of clients is fixed by the dataset (e.g. FEMNIST writers). "
            "The real run checks num-supernodes against it; this pre-flight cannot without loading the data."
        )

    # 3. Federation / strategy / sizes.
    if supernodes and num_clients and supernodes != num_clients:
        errors.append(
            f"num-total-clients={num_clients} but federation {fed_name!r} has num-supernodes={supernodes}. They must match."
        )
    from pytorchexample import defense_registry
    for msg in defense_registry.load_plugins():
        errors.append(f"custom defense could not be loaded: {msg}")
    known = defense_registry.all_known_names()
    if strategy not in known:
        errors.append(f"strategy={strategy!r} is not a known defense. Built-in: {sorted(defense_registry.BUILTIN_NAMES)}. "
                      f"Custom (defenses/ folder): {defense_registry.custom_names() or 'none found'}")
    elif defense_registry.is_custom(strategy):
        try:
            defense_registry.defense_params(cfg)
        except defense_registry.DefenseRegistryError as e:
            errors.append(str(e))
    if rounds <= 0:
        errors.append(f"num-server-rounds must be > 0 (got {rounds})")

    # 4. Attack summary.
    attack_lines: List[str] = []
    try:
        ac = task.load_attack_config(run_config=cfg)
        if not ac.enabled:
            attack_lines.append("attack: OFF (clean baseline)")
        else:
            attack_lines.append(
                f"attack: ON, mode={ac.mode}, cohort={ac.selection_mode}, "
                f"malicious fraction={ac.malicious_fraction} ({ac.malicious_fraction_mode})"
            )
            if ac.mode == "adaptive":
                arms = sorted(k for k, w in (ac.weights or {}).items() if w and w > 0)
                attack_lines.append(
                    f"bandit: epsilon={ac.adaptive_epsilon}, reward from {ac.adaptive_reward_source}, "
                    f"metric={ac.adaptive_metric} ({ac.adaptive_goal}), window={ac.adaptive_window}, "
                    f"patience={ac.adaptive_patience}, burn-in={ac.adaptive_burn_in_rounds}, arms={arms}"
                )
            if ac.malicious_fraction >= 0.5:
                warnings.append("Malicious fraction >= 50%: most defenses are not designed for a malicious majority.")
            if strategy in {"multikrum", "multi-krum", "krum", "bulyan"} and num_clients:
                _cnt = int(cfg.get("num-malicious-nodes", 0) or 0)
                _frac = float(cfg.get("defense-assumed-malicious-fraction", -1) or -1)
                if _cnt > 0:
                    attack_lines.append(f"{strategy} assumes {_cnt} malicious client(s) per round (explicit num-malicious-nodes)")
                elif _frac >= 0:
                    attack_lines.append(f"{strategy} assumes {_frac:.0%} of the clients per round are malicious "
                                        f"({'chosen by the experiment runner, shared by the clean baseline and attacked runs' if cfg.get('defense-assumed-malicious-origin') == 'experiment-auto' else 'explicit'})")
                else:
                    warnings.append(
                        f"{strategy} assumes a number of malicious clients and none was set: it will be derived from the attack's own "
                        "fraction (an oracle) and a clean run assumes 0, so clean and attacked runs use different defenses. "
                        "Set defense-assumed-malicious-fraction (experiment file: assumed_malicious_fraction) to avoid this."
                    )
    except Exception as e:
        errors.append(f"Attack config: {type(e).__name__}: {e}")

    return {
        "cfg": cfg, "fed_name": fed_name, "supernodes": supernodes, "dataset": dataset,
        "partitioner": partitioner, "strategy": strategy, "num_clients": num_clients, "rounds": rounds,
        "resolved": resolved, "attack_lines": attack_lines, "warnings": warnings, "errors": errors,
    }


def print_report(r: Dict[str, Any]) -> None:
    cfg, resolved = r["cfg"], r["resolved"]
    print("=" * 64)
    print("PRE-FLIGHT CHECK (read-only, nothing was trained)")
    print("=" * 64)
    print(f"dataset      : {r['dataset']}")
    if resolved:
        print(f"  modality   : {resolved['resolved_modality']}")
        print(f"  classes    : {resolved['resolved_num_classes']}")
        print(f"  channels   : {resolved['resolved_input_channels']}")
        print(f"  splits     : train={resolved['train_split']}  eval={resolved['central_eval_split']}")
        model_label = resolved["resolved_model"]
        if resolved["resolved_modality"] in {"text", "tabular"}:
            model_label = "TextClassifier (2-layer MLP on hashed bag-of-words; fixed for this modality)"
        print(f"model        : {model_label}  (requested: {cfg.get('model', 'auto')!r})")
    part = r["partitioner"]
    print(f"partitioner  : {part}" + (f" (alpha={cfg.get('dirichlet-alpha')})" if part == "dirichlet" else ""))
    print(f"defense      : {r['strategy']}")
    print(f"federation   : {r['fed_name']} ({r['supernodes'] or 'n/a'} supernodes), num-total-clients={r['num_clients']}")
    print(f"training     : {r['rounds']} rounds, {cfg.get('local-epochs')} local epochs, lr={cfg.get('learning-rate')}, "
          f"batch={cfg.get('batch-size')}, seed(data)={cfg.get('data-seed')}")
    for line in r["attack_lines"]:
        print(line)
    print("-" * 64)
    for w in r["warnings"]:
        print(f"WARNING: {w}")
    for e in r["errors"]:
        print(f"ERROR  : {e}")
    if r["errors"]:
        print(f"\nResult: {len(r['errors'])} error(s). The run would fail or give invalid results.")
    else:
        print("\nResult: OK" + (f" ({len(r['warnings'])} warning(s))" if r["warnings"] else ""))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-config", default="", help="Overrides, same format as run.sh: 'k=v k2=v2'")
    ap.add_argument("--federation", default=None, help="Federation profile name (default: pyproject default)")
    ap.add_argument("--federation-config", default="", help="Federation overrides, e.g. 'options.num-supernodes=10'")
    args = ap.parse_args()
    result = analyze(parse_overrides(args.run_config), args.federation, parse_overrides(args.federation_config))
    print_report(result)
    return 1 if result["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
