"""Canonical effective configuration of one run (audit: configuration provenance).

`summaries/effective_config.json` is written by the server at the start of every run (clean baselines included).
It answers "what did this run actually use?" without having to re-derive auto values from pyproject.toml:

    requested   the run-config exactly as received (values may be sentinels such as -1 or 0 = auto)
    resolved    the values the run used after auto-resolution, with the source of each (no sentinels left)
    environment software versions, git commit (+ dirty flag), device, hash of pyproject.toml
    protocols   versions of evaluation/logging protocols whose numbers are not comparable across versions

Pure functions only, so the content can be unit-tested without starting a federation.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional

# Bump when the meaning of a logged number changes. Rows with different versions must not be pooled.
PROTOCOLS = {
    "backdoor_asr": 2,            # v1 (legacy): counted target-class samples; v2: non-target samples only (audit H1)
    "defense_decision_log": 2,    # v1 (legacy): re-simulated selection; v2: real defense decision (audit H3/H4)
    "client_identity": 2,         # v1 (legacy): cohorts keyed on random Flower node ids; v2: partition ids (audit H8)
    "trust_weighting": 2,         # v2: shared defaults 1.0/0.0/0 with provenance (audit H2)
    "baseline_matching": 2,       # v2: defense assumption can be fixed explicitly (audit H10)
}

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_git(*args: str) -> Optional[str]:
    try:
        out = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def git_info() -> Dict[str, Any]:
    commit = _run_git("rev-parse", "HEAD")
    status = _run_git("status", "--porcelain")
    return {"commit": commit, "dirty": (bool(status) if status is not None else None)}


def _pyproject_hash() -> Optional[str]:
    p = REPO_ROOT / "pyproject.toml"
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def _versions() -> Dict[str, Optional[str]]:
    out: Dict[str, Optional[str]] = {"python": platform.python_version(), "platform": platform.platform()}
    for mod in ("flwr", "torch", "numpy", "sklearn", "datasets"):
        try:
            out[mod] = getattr(__import__(mod), "__version__", None)
        except Exception:                                   # a missing optional package is recorded, not hidden
            out[mod] = None
    return out


def _device() -> Dict[str, Any]:
    try:
        import torch
        return {"cuda": bool(torch.cuda.is_available()),
                "mps": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())}
    except Exception as exc:
        return {"error": str(exc)}


def build_effective_config(
    *,
    requested: Dict[str, Any],
    strategy: str,
    total_clients: int,
    selected_per_round: int,
    assumed_malicious_nodes: int,
    assumed_source: str,
    assumed_kind: str = "",
    limitations: Optional[list] = None,
    byzantine_cap: Optional[int],
    num_nodes_to_select: int,
    num_nodes_to_select_source: str,
    attack_enabled: bool,
    actual_malicious_fraction: float,
    trust: Dict[str, Any],
    seed: Any,
    eval_protocol: Optional[Dict[str, Any]] = None,
    include_environment: bool = True,
) -> Dict[str, Any]:
    """Assemble the record. `requested` is JSON-sanitised so the file can always be written."""
    from pytorchexample import strategy_params           # local import: keeps this module importable on its own
    spec = strategy_params.spec_for(strategy)
    run_cfg = {k: v for k, v in requested.items()} if isinstance(requested, dict) else {}
    byz = bool(spec and spec.byzantine_assumption)
    trust_applies = strategy_params.uses_trust_layer(strategy, run_cfg)
    actual_malicious = round(actual_malicious_fraction * selected_per_round) if attack_enabled else 0
    resolved = {
        "strategy": strategy,
        "seed": seed,
        "total_clients": int(total_clients),
        "selected_per_round": int(selected_per_round),
        # What the defense ASSUMES vs what the attack really uses. They differ unless the oracle is used.
        "defense_assumption_applicable": byz,          # only Krum, MultiKrum and Bulyan use an assumed malicious count
        "defense_assumed_malicious_nodes": int(assumed_malicious_nodes),
        "defense_assumed_malicious_source": assumed_source,
        # explicit = given by the researcher; auto-resolved = chosen by the runner/auto rule; derived-from-ground-truth = oracle
        "defense_assumed_malicious_kind": assumed_kind if byz else "not-applicable",
        "strategy_settings": strategy_params.resolved_params(strategy, run_cfg),
        "defense_assumption_is_oracle": assumed_source == "legacy-oracle-auto" and attack_enabled,
        "byzantine_cap": byzantine_cap,
        "num_nodes_to_select": int(num_nodes_to_select),
        "num_nodes_to_select_source": num_nodes_to_select_source,
        "attack_enabled": bool(attack_enabled),
        "actual_malicious_nodes_per_round": int(actual_malicious),
        # shared trust settings only change strategies that use the common trust layer (FLTrust 'faithful' ignores them)
        "trust_layer_applies": trust_applies,
        "trust": trust if trust_applies else None,
        "known_limitations": list(limitations or []),
        "evaluation": eval_protocol or {},
    }
    doc: Dict[str, Any] = {
        "schema_version": 1,
        "requested": json.loads(json.dumps(requested, default=str)),
        "resolved": resolved,
        "protocols": dict(PROTOCOLS),
    }
    if include_environment:
        doc["environment"] = {
            "versions": _versions(), "git": git_info(), "device": _device(),
            "pyproject_sha256": _pyproject_hash(), "argv": list(sys.argv),
        }
    return doc


def write_effective_config(artifact_dir: Optional[Path], doc: Dict[str, Any]) -> Optional[Path]:
    """Write summaries/effective_config.json. Raises on I/O errors (a run without provenance should be loud)."""
    if artifact_dir is None:
        return None
    path = Path(artifact_dir) / "summaries" / "effective_config.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, sort_keys=True), encoding="utf-8")
    return path
