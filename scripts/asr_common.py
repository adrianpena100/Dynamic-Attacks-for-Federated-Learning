"""One definition of "backdoor success" for every report, summary and figure script.

Metric names (protocol v2, recorded in summaries/effective_config.json as protocols.backdoor_asr = 2):
  triggered target rate     backdoor_asr                  share of NON-target-class test samples that the model predicts as the
                                                           target class once the trigger is added.
  no-trigger target rate    backdoor_clean_target_rate    the same samples WITHOUT the trigger (what the model does anyway).
  reference-adjusted        triggered - no-trigger        the part of the rate that the trigger adds (percentage points).
  poisoning occurred        did any malicious client really train on backdoored samples (round_execution.csv /
                            poisoning_by_client_round.csv). ASR in a run where it did not is not an attack result.
Legacy runs (no effective_config.json, or protocol 1) counted samples that already belonged to the target class, so their
numbers are NOT comparable with v2 and must not be pooled; they are labelled "legacy-v1" and have no adjusted value.

Round 0 (the untrained model) is never part of the per-round series; its values live in evaluate_server_round0.csv.
Nothing here recomputes a metric: it only reads the files the run wrote.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _series(path: Path) -> List[Tuple[int, float]]:
    out: List[Tuple[int, float]] = []
    if not path.exists():
        return out
    with path.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            try:
                out.append((int(float(r["round"])), float(r["value"])))
            except (KeyError, TypeError, ValueError):
                continue
    return sorted(out)


def _protocol(run_dir: Path) -> str:
    p = run_dir / "summaries" / "effective_config.json"
    if not p.exists():
        return "legacy-v1"
    try:
        v = json.loads(p.read_text(encoding="utf-8")).get("protocols", {}).get("backdoor_asr")
    except (OSError, ValueError):
        return "legacy-v1"
    return "v2" if v == 2 else "legacy-v1"


def _poisoning_occurred(run_dir: Path) -> Optional[bool]:
    ex = run_dir / "summaries" / "round_execution.csv"
    if ex.exists():
        with ex.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if rows and "executed_backdoor" in rows[0]:
            return any((r.get("executed_backdoor") or "").strip() for r in rows)
    pc = run_dir / "summaries" / "poisoning_by_client_round.csv"
    if pc.exists():
        with pc.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if rows and "poisoned_backdoor_examples" in rows[0]:
            total = 0.0
            for r in rows:
                try:
                    total += float(r.get("poisoned_backdoor_examples") or 0)
                except ValueError:
                    pass
            return total > 0
    return None            # cannot be verified from the artifacts


def asr_summary(run_dir: Path) -> Dict[str, Any]:
    """Backdoor metrics of one run. status: ok | unavailable (no ASR file) ; values are fractions (0..1) or None."""
    run_dir = Path(run_dir)
    m = run_dir / "metrics"
    trig = _series(m / "evaluate_server__backdoor_asr.csv")
    if not trig:
        return {"status": "unavailable", "protocol": _protocol(run_dir), "poisoning_occurred": _poisoning_occurred(run_dir)}
    protocol = _protocol(run_dir)
    clean = _series(m / "evaluate_server__backdoor_clean_target_rate.csv") if protocol == "v2" else []
    clean_by_round = dict(clean)
    adj = [(r, v - clean_by_round[r]) for r, v in trig if r in clean_by_round]
    round0 = {}
    p0 = m / "evaluate_server_round0.csv"
    if p0.exists():
        with p0.open(newline="", encoding="utf-8") as f:
            round0 = {r["metric"]: r["value"] for r in csv.DictReader(f) if r.get("metric")}
    return {
        "status": "ok",
        "protocol": protocol,
        "triggered_final": trig[-1][1],
        "triggered_peak": max(v for _, v in trig),
        "no_trigger_final": clean[-1][1] if clean else None,
        "adjusted_final": adj[-1][1] if adj else None,
        "adjusted_peak": max(v for _, v in adj) if adj else None,
        "untrained_model_triggered": float(round0["backdoor_asr"]) if "backdoor_asr" in round0 else None,
        "poisoning_occurred": _poisoning_occurred(run_dir),
    }


def asr_label(s: Dict[str, Any]) -> str:
    """One short, honest text for tables and reports."""
    if s.get("status") != "ok":
        return "no backdoor metric" + ("" if s.get("poisoning_occurred") is not False else " (no backdoor poisoning ran)")
    parts = [f"triggered {s['triggered_final'] * 100:.1f}%"]
    if s["no_trigger_final"] is not None:
        parts.append(f"no-trigger {s['no_trigger_final'] * 100:.1f}%")
        parts.append(f"adjusted {s['adjusted_final'] * 100:+.1f} pp")
    else:
        parts.append("legacy protocol, not comparable with v2")
    po = s.get("poisoning_occurred")
    parts.append("poisoning ran" if po else ("NO backdoor poisoning ran" if po is False else "poisoning unverifiable"))
    return "; ".join(parts)
