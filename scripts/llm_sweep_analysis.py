#!/usr/bin/env python3
"""Run comprehensive LLM analysis over FL sweep artifacts.

Coverage for each run directory (S00_* ... S10_*):
- metrics/*.csv
- rounds/round_*.json
- summaries/*.csv and attack_log.jsonl
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import asr_common  # noqa: E402


try:
    from anthropic import Anthropic, AnthropicFoundry
except Exception:  # pragma: no cover
    Anthropic = None  # type: ignore[assignment]
    AnthropicFoundry = None  # type: ignore[assignment]


DEFAULT_MODEL = "claude-opus-4-6"


def _load_dotenv(dotenv_path: Path) -> None:
    if not dotenv_path.exists():
        return
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def _safe_float(raw: Any) -> Optional[float]:
    if raw is None:
        return None
    try:
        s = str(raw).strip()
        if s == "":
            return None
        return float(s)
    except Exception:
        return None


def _read_metric_series(csv_path: Path) -> List[float]:
    out: List[float] = []
    if not csv_path.exists():
        return out
    try:
        with csv_path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                v = _safe_float(row.get("value"))
                if v is not None:
                    out.append(float(v))
    except Exception:
        return []
    return out


def _series_stats(vals: List[float]) -> Dict[str, float]:
    if not vals:
        return {}
    return {
        "first": float(vals[0]),
        "last": float(vals[-1]),
        "min": float(min(vals)),
        "max": float(max(vals)),
        "mean": float(sum(vals) / len(vals)),
        "median": float(statistics.median(vals)),
    }


def _inventory_csvs(run_dir: Path) -> Dict[str, Any]:
    entries: List[Dict[str, Any]] = []
    for sub in ("metrics", "summaries"):
        p = run_dir / sub
        if not p.exists():
            continue
        for f in sorted(p.glob("*.csv")):
            row_count = 0
            columns: List[str] = []
            try:
                with f.open("r", newline="", encoding="utf-8") as h:
                    reader = csv.DictReader(h)
                    columns = list(reader.fieldnames or [])
                    for _ in reader:
                        row_count += 1
            except Exception:
                pass
            entries.append(
                {
                    "rel_path": str(f.relative_to(run_dir)),
                    "rows": int(row_count),
                    "columns": columns,
                }
            )
    return {
        "csv_count": int(len(entries)),
        "csv_inventory": entries,
    }


def _summarize_rounds_json(run_dir: Path) -> Dict[str, Any]:
    rounds_dir = run_dir / "rounds"
    if not rounds_dir.exists():
        return {"round_json_count": 0}

    acc_vals: List[float] = []
    asr_vals: List[float] = []
    attack_flags: List[float] = []
    round_files = sorted(rounds_dir.glob("round_*.json"))

    for rp in round_files:
        try:
            obj = json.loads(rp.read_text(encoding="utf-8"))
        except Exception:
            continue
        metrics = obj.get("metrics") or {}
        evs = metrics.get("evaluate_server") or {}
        trc = metrics.get("train_client") or {}

        v_acc = _safe_float(evs.get("accuracy"))
        v_asr = _safe_float(evs.get("backdoor_asr"))
        v_attack = _safe_float(trc.get("attack_is_malicious"))

        if v_acc is not None:
            acc_vals.append(float(v_acc))
        if v_asr is not None:
            asr_vals.append(float(v_asr))
        if v_attack is not None:
            attack_flags.append(float(v_attack))

    return {
        "round_json_count": int(len(round_files)),
        "round_json_accuracy": _series_stats(acc_vals),
        "round_json_backdoor_asr": _series_stats(asr_vals),
        "round_json_attack_is_malicious": _series_stats(attack_flags),
    }


def _summarize_attack_log(run_dir: Path) -> Dict[str, Any]:
    path = run_dir / "summaries" / "attack_log.jsonl"
    if not path.exists():
        return {"attack_events": 0, "attack_name_counts": {}}

    counts: Counter[str] = Counter()
    rounds_active: List[int] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            name = str(rec.get("attack_name") or "none")
            counts[name] += 1
            rnd = rec.get("round")
            if isinstance(rnd, int) and name != "none":
                rounds_active.append(rnd)

    out = {
        "attack_events": int(sum(counts.values())),
        "attack_name_counts": dict(counts.most_common(12)),
    }
    if rounds_active:
        out["attack_active_window"] = {
            "start": int(min(rounds_active)),
            "end": int(max(rounds_active)),
            "unique_rounds": int(len(set(rounds_active))),
        }
    return out


def _summarize_defense_selection(run_dir: Path) -> Dict[str, Any]:
    path = run_dir / "summaries" / "defense_selection_by_round.csv"
    if not path.exists():
        return {
            "defense_selection_rows": 0,
            "defense_selection_telemetry": {
                "available": False,
                "reason": "file missing",
            },
        }

    frac_vals: List[float] = []
    mal_selected: List[float] = []
    rows = 0
    valid_rows = 0
    strategies: Counter[str] = Counter()
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows += 1
            name = str(row.get("defense_strategy") or "").strip().lower()
            selected = _safe_float(row.get("num_selected_by_defense"))
            if name in {"", "-", "none", "n/a", "na"} or not selected or selected <= 0:
                continue
            valid_rows += 1
            strategies[name] += 1
            v_frac = _safe_float(row.get("malicious_selected_fraction"))
            v_nmal = _safe_float(row.get("num_malicious_selected_by_defense"))
            if v_frac is not None:
                frac_vals.append(float(v_frac))
            if v_nmal is not None:
                mal_selected.append(float(v_nmal))

    return {
        "defense_selection_rows": int(rows),
        "defense_selection_valid_rows": int(valid_rows),
        "defense_selection_telemetry": {
            "available": bool(valid_rows),
            "reason": "available" if valid_rows else "placeholder or not applicable",
            "strategy_counts": dict(strategies),
        },
        "malicious_selected_fraction": _series_stats(frac_vals),
        "num_malicious_selected_by_defense": _series_stats(mal_selected),
    }


def _summarize_defense_filter(run_dir: Path) -> Dict[str, Any]:
    path = run_dir / "summaries" / "defense_filter_by_round.csv"
    if not path.exists():
        return {
            "defense_filter_rows": 0,
            "defense_filter_telemetry": {"available": False, "reason": "file missing"},
        }

    rows = 0
    rejected = 0
    kept = 0
    modes: Counter[str] = Counter()
    with path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows += 1
            modes[str(row.get("mode") or "none").strip().lower()] += 1
            n_rejected = _safe_float(row.get("num_rejected"))
            n_after = _safe_float(row.get("num_after"))
            if n_rejected is not None:
                rejected += int(n_rejected)
            if n_after is not None:
                kept += int(n_after)

    active = any(mode not in {"", "none", "off", "disabled"} for mode in modes)
    return {
        "defense_filter_rows": int(rows),
        "defense_filter_telemetry": {
            "available": bool(rows),
            "reason": "available" if rows else "file empty",
            "active": active,
            "mode_counts": dict(modes),
            "total_rejected": int(rejected),
            "total_kept_observations": int(kept),
        },
    }


def _summarize_round_attack_stats(run_dir: Path) -> Dict[str, Any]:
    path = run_dir / "summaries" / "round_attack_stats.csv"
    if not path.exists():
        return {"round_attack_rows": 0}

    rows = 0
    attack_counts: Counter[str] = Counter()
    stealth_applied = 0
    stealthy_overlap_rounds = 0

    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows += 1
            name = str(row.get("attack_name") or "none")
            attack_counts[name] += 1

            st = _safe_float(row.get("stealth_applied"))
            if st is not None and st > 0:
                stealth_applied += 1

            mal_post = _safe_float(row.get("max_mal_norm_post"))
            honest_p90 = _safe_float(row.get("honest_norm_p90"))
            if mal_post is not None and honest_p90 is not None and mal_post <= honest_p90:
                stealthy_overlap_rounds += 1

    return {
        "round_attack_rows": int(rows),
        "round_attack_name_counts": dict(attack_counts.most_common(12)),
        "stealth_applied_rounds": int(stealth_applied),
        "stealthy_overlap_rounds": int(stealthy_overlap_rounds),
    }


def _summarize_trust_strategy(run_dir: Path) -> Dict[str, Any]:
    path = run_dir / "summaries" / "trust_strategy_by_round.csv"
    if not path.exists():
        return {
            "trust_strategy_rows": 0,
            "trust_telemetry": {"available": False, "reason": "file missing"},
        }

    rows = 0
    strategies: Counter[str] = Counter()
    trust_vals: List[float] = []
    per_round_scores: Dict[int, List[float]] = {}
    per_round_selected: Dict[int, List[float]] = {}
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows += 1
            strategies[str(row.get("strategy") or "trust")] += 1
            score = _safe_float(row.get("trust_score"))
            selected = _safe_float(row.get("selected_for_aggregation"))
            try:
                rnd = int(float(row.get("round") or 0))
            except Exception:
                rnd = 0
            if score is not None:
                trust_vals.append(float(score))
                if rnd > 0:
                    per_round_scores.setdefault(rnd, []).append(float(score))
            if selected is not None and rnd > 0:
                per_round_selected.setdefault(rnd, []).append(float(selected))

    avg_trust_by_round = [
        float(sum(vals) / len(vals)) for _rnd, vals in sorted(per_round_scores.items()) if vals
    ]
    selected_frac_by_round = [
        float(sum(vals) / len(vals)) for _rnd, vals in sorted(per_round_selected.items()) if vals
    ]
    return {
        "trust_strategy_rows": int(rows),
        "trust_telemetry": {
            "available": bool(rows),
            "reason": "available" if rows else "not applicable or file empty",
        },
        "trust_strategy_counts": dict(strategies.most_common()),
        "trust_score": _series_stats(trust_vals),
        "trust_avg_by_round": _series_stats(avg_trust_by_round),
        "trust_selected_fraction_by_round": _series_stats(selected_frac_by_round),
    }


def _parse_run_summary_json(run_dir: Path) -> Dict[str, Any]:
    path = run_dir / "summaries" / "run_config_and_summary.json"
    if not path.exists():
        return {}
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    final_acc = _safe_float(obj.get("final_acc"))
    final_asr = _safe_float(obj.get("final_asr"))
    summary_obj = obj.get("summary") or {}
    if final_acc is None:
        final_acc = _safe_float(summary_obj.get("final_acc"))
    if final_asr is None:
        final_asr = _safe_float(summary_obj.get("final_asr"))

    out: Dict[str, Any] = {}
    if final_acc is not None:
        out["final_acc"] = float(final_acc)
    if final_asr is not None:
        out["final_asr"] = float(final_asr)

    rac = obj.get("resolved_attack_config") or {}
    run_config = obj.get("run_config") or {}
    comparison_fields = (
        "strategy", "dataset", "partitioner", "dirichlet-alpha", "model",
        "num-total-clients", "num-server-rounds", "fraction-train",
        "local-epochs", "learning-rate", "batch-size", "attack-seed",
    )
    out["comparison_config"] = {
        key: run_config.get(key) for key in comparison_fields
    }
    if "enabled" in rac:
        out["attack_enabled"] = bool(rac.get("enabled"))
    if rac.get("seed") is not None:
        out["seed"] = rac.get("seed")
        out["comparison_config"]["attack-seed"] = rac.get("seed")
    atk_mode = str(rac.get("mode", "")).strip().lower()
    if atk_mode:
        out["attack_mode"] = atk_mode
    reward_src = str(rac.get("adaptive_reward_source", "")).strip().lower()
    if reward_src:
        out["adaptive_reward_source"] = reward_src

    return out


def _build_run_record(run_dir: Path) -> Dict[str, Any]:
    label = run_dir.name.split("__")[0]
    rec: Dict[str, Any] = {
        "run_dir": str(run_dir),
        "run_label": label,
    }

    rec.update(_inventory_csvs(run_dir))
    rec.update(_summarize_rounds_json(run_dir))
    rec.update(_summarize_attack_log(run_dir))
    rec.update(_summarize_defense_selection(run_dir))
    rec.update(_summarize_defense_filter(run_dir))
    rec.update(_summarize_round_attack_stats(run_dir))
    rec.update(_summarize_trust_strategy(run_dir))
    rec.update(_parse_run_summary_json(run_dir))

    meta_path = run_dir / "meta.json"
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            resolved = meta.get("resolved_config_for_naming") or {}
            rec["strategy"] = meta.get("strategy")
            rec["dataset"] = meta.get("dataset")
            meta_seed = resolved.get("attack-seed")
            if rec.get("seed") is None and meta_seed is not None:
                rec["seed"] = meta_seed
        except Exception:
            pass

    acc_vals = _read_metric_series(run_dir / "metrics" / "evaluate_server__accuracy.csv")
    asr_vals = _read_metric_series(run_dir / "metrics" / "evaluate_server__backdoor_asr.csv")
    loss_vals = _read_metric_series(run_dir / "metrics" / "evaluate_server__loss.csv")
    rec["metrics_accuracy"] = _series_stats(acc_vals)
    rec["metrics_backdoor_asr"] = _series_stats(asr_vals)
    rec["backdoor"] = asr_common.asr_summary(run_dir)      # protocol, triggered / no-trigger / adjusted rates, poisoning flag
    rec["metrics_loss"] = _series_stats(loss_vals)

    bandit_csv = run_dir / "summaries" / "adaptive_bandit_state.csv"
    if bandit_csv.exists():
        try:
            import csv as _csv
            with open(bandit_csv, encoding="utf-8") as _bf:
                rows = list(_csv.DictReader(_bf))
            last_round = max((int(r["round"]) for r in rows), default=0)
            final_rows = [r for r in rows if int(r["round"]) == last_round]
            bandit_summary = {}
            for r in sorted(final_rows, key=lambda x: float(x["estimated_value"]), reverse=True):
                bandit_summary[r["attack_name"]] = {
                    "estimated_value": float(r["estimated_value"]),
                    "times_selected": int(r["times_selected"]),
                    "cumulative_reward": float(r["cumulative_reward"]),
                }
            rec["bandit_final_state"] = bandit_summary
        except Exception:
            pass

    if "final_acc" not in rec and acc_vals:
        rec["final_acc"] = float(acc_vals[-1])
    if "final_asr" not in rec and asr_vals:
        rec["final_asr"] = float(asr_vals[-1])

    analysis_json = run_dir / "summaries" / "run_analysis.json"
    if analysis_json.exists():
        try:
            analysis = json.loads(analysis_json.read_text(encoding="utf-8"))
            findings = analysis.get("findings", [])
            if findings:
                kb_findings = []
                for f in findings:
                    entry: Dict[str, Any] = {
                        "pattern": f.get("pattern"),
                        "severity": f.get("severity"),
                        "description": f.get("description"),
                        "novelty_status": f.get("novelty_status"),
                    }
                    if f.get("atlas_techniques"):
                        entry["atlas_techniques"] = f["atlas_techniques"]
                    if f.get("rationale"):
                        entry["rationale"] = f["rationale"]
                    if f.get("literature_refs"):
                        entry["literature_refs"] = f["literature_refs"][:10]
                    ctx = f.get("context_summary") or f.get("context")
                    if ctx:
                        entry["assumptions_exploited"] = ctx.get("assumptions_exploited", [])
                        entry["what_was_known"] = ctx.get("what_was_known", "")
                        entry["what_might_be_new"] = ctx.get("what_might_be_new", "")
                        entry["what_to_test_next"] = ctx.get("what_to_test_next", [])
                        mp = ctx.get("matching_papers")
                        rp = ctx.get("related_papers")
                        dbp = ctx.get("defense_breaking_papers")
                        if any(v is not None for v in (mp, rp, dbp)):
                            entry["literature"] = {
                                "matching_papers": mp if isinstance(mp, int) else len(mp or []),
                                "related_papers": rp if isinstance(rp, int) else len(rp or []),
                                "defense_breaking_papers": dbp if isinstance(dbp, int) else len(dbp or []),
                            }
                    kb_findings.append(entry)
                rec["kb_findings"] = kb_findings
            suggestions = analysis.get("suggestions", [])
            if suggestions:
                rec["kb_suggestions"] = [
                    {"pattern": s.get("finding_pattern"), "text": s.get("text")}
                    for s in suggestions[:5]
                ]
        except Exception:
            pass

    return rec


def _aggregate_strategy(strategy_dir: Path) -> Dict[str, Any]:
    run_dirs = [
        p for p in sorted(strategy_dir.iterdir()) if p.is_dir() and p.name.startswith("S") and "__" in p.name
    ]
    if not run_dirs and (strategy_dir / "meta.json").exists():
        run_dirs = [strategy_dir]

    run_records = [_build_run_record(r) for r in run_dirs]
    accs = [float(r["final_acc"]) for r in run_records if r.get("final_acc") is not None]
    asrs = [float(r["final_asr"]) for r in run_records if r.get("final_asr") is not None]

    collapse_20 = sum(1 for a in accs if a <= 0.20)
    collapse_10 = sum(1 for a in accs if a <= 0.10)
    high_asr = sum(1 for x in asrs if x >= 0.50)

    baseline_runs = [
        r for r in run_records
        if r.get("attack_enabled") is False
        or "baseline" in str(r.get("run_label") or "").lower()
    ]
    attacked_runs = [r for r in run_records if r not in baseline_runs]
    adaptive_runs = [
        r for r in attacked_runs if str(r.get("attack_mode") or "").lower() == "adaptive"
    ]
    fixed_control_runs = [
        r for r in attacked_runs
        if str(r.get("attack_mode") or "").lower() == "phase"
    ]
    def comparison_key(record: Dict[str, Any]) -> str:
        return json.dumps(record.get("comparison_config") or {}, sort_keys=True, default=str)

    baseline_keys = {comparison_key(r) for r in baseline_runs}
    adaptive_keys = {comparison_key(r) for r in adaptive_runs}
    fixed_keys = {comparison_key(r) for r in fixed_control_runs}
    matched_baseline_keys = baseline_keys & (adaptive_keys | fixed_keys)
    matched_triplet_keys = baseline_keys & adaptive_keys & fixed_keys
    matched_seeds = sorted({
        str(r.get("seed"))
        for r in run_records
        if comparison_key(r) in matched_triplet_keys and r.get("seed") is not None
    })
    evidence_limitations = []
    if not matched_baseline_keys:
        evidence_limitations.append("No clean baseline matches an attacked run's training configuration and seed.")
    if not fixed_control_runs:
        evidence_limitations.append("No matched non-adaptive/fixed-attack control is present.")
    if not adaptive_runs:
        evidence_limitations.append("No adaptive MAB run is present.")
    if not matched_triplet_keys:
        evidence_limitations.append(
            "No baseline/fixed/adaptive comparison triplet shares the same training configuration and seed."
        )
    if len(matched_seeds) < 3:
        evidence_limitations.append(
            f"Only {len(matched_seeds)} matched comparison seed(s) are represented; at least three are required."
        )
    central_claim_ready = not evidence_limitations

    top_deadliest = sorted(
        [r for r in run_records if r.get("final_acc") is not None],
        key=lambda r: float(r.get("final_acc", 1.0)),
    )[:10]

    strategy_name = strategy_dir.name.split("_thesis_full__")[0].lower()
    if len(run_dirs) == 1 and run_dirs[0] == strategy_dir:
        try:
            meta = json.loads((strategy_dir / "meta.json").read_text(encoding="utf-8"))
            strategy_name = str(meta.get("strategy") or strategy_name).lower()
        except Exception:
            pass
    supports_malicious_selection = strategy_name in {"multikrum", "krum"}
    def _deadliest_run_entry(r):
        entry = {
            "run_label": r.get("run_label"),
            "final_acc": r.get("final_acc"),
            "final_asr": r.get("final_asr"),
            "attack_name_counts": r.get("round_attack_name_counts", {}),
            "stealthy_overlap_rounds": r.get("stealthy_overlap_rounds", 0),
        }
        if supports_malicious_selection:
            msf = r.get("malicious_selected_fraction")
            if isinstance(msf, dict):
                entry["malicious_selected_fraction"] = msf.get("mean")
            else:
                entry["malicious_selected_fraction"] = None
        return entry

    return {
        "strategy_dir": str(strategy_dir),
        "strategy_name": strategy_name,
        "run_count": int(len(run_records)),
        "has_sweep_settings": (strategy_dir / "sweep_settings.csv").exists(),
        "has_sweep_summary": (strategy_dir / "sweep_summary.txt").exists(),
        "aggregate": {
            "final_acc": _series_stats(accs),
            "final_asr": _series_stats(asrs),
            "collapse_le_20": int(collapse_20),
            "collapse_le_10": int(collapse_10),
            "high_asr_ge_50": int(high_asr),
        },
        "research_validity": {
            "status": "comparison_ready" if central_claim_ready else "exploratory",
            "central_claim_ready": central_claim_ready,
            "matched_baseline_present": bool(matched_baseline_keys),
            "fixed_attack_controls_present": bool(fixed_control_runs),
            "adaptive_runs_present": bool(adaptive_runs),
            "matched_comparison_triplets": len(matched_triplet_keys),
            "unique_matched_seeds": matched_seeds,
            "minimum_seed_requirement_met": len(matched_seeds) >= 3,
            "limitations": evidence_limitations,
            "claim_rule": (
                "Do not claim attack-caused degradation, adaptive superiority, or confirmed novelty "
                "unless central_claim_ready is true and the relevant configurations are matched."
            ),
        },
        "top_deadliest_runs": [_deadliest_run_entry(r) for r in top_deadliest],
        "run_records": run_records,
    }


def _find_strategy_dirs(root: Path) -> List[Path]:
    if (root / "meta.json").exists():
        return [root]
    if (root / "sweep_settings.csv").exists():
        return [root]
    found = {p.parent for p in root.rglob("sweep_settings.csv")}
    return sorted(found)


def _call_llm(client: Any, model: str, prompt: str, max_tokens: int = 7000) -> str:
    resp = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        temperature=0.1,
        messages=[{"role": "user", "content": prompt}],
    )
    chunks: List[str] = []
    for block in resp.content:
        t = getattr(block, "text", None)
        if t:
            chunks.append(t)
    return "\n".join(chunks).strip()


def _build_strategy_prompt(payload_json: str) -> str:
    return (
        "You are analyzing one federated learning strategy sweep for Byzantine vulnerability assessment.\n"
        "Input contains run-level aggregates derived from all CSV files in metrics/ and summaries/,\n"
        "plus per-round JSON telemetry from rounds/.\n\n"
        "IMPORTANT: The payload includes 'kb_findings' for each run — these are pre-computed findings\n"
        "from a knowledge base of 205 adversarial ML papers. Each finding has:\n"
        "- novelty_status: 'known_weakness', 'reproduced', 'candidate_new', or 'known_robust'\n"
        "- atlas_techniques: MITRE ATLAS technique IDs (e.g. AML.T0147.002)\n"
        "- matching_paper_refs: papers that tested this exact attack+defense combo\n"
        "- assumptions_exploited: which defense assumptions the attack exploits\n"
        "- what_was_known: what prior literature already established\n"
        "- what_might_be_new: what appears novel about this finding\n"
        "- literature counts: how many papers match, are related, or break this defense\n"
        "- kb_suggestions: recommended follow-up experiments\n\n"
        "You MUST use these KB findings in your report. For each vulnerability finding:\n"
        "- Tag candidate_new as [CANDIDATE NEW], never [NOVEL] or confirmed novelty\n"
        "- Use [REPRODUCED] only when the payload's research_validity supports the comparison\n"
        "- Cite the matching papers by author and year\n"
        "- State the ATLAS technique IDs\n"
        "- Explain what was known vs what is new\n"
        "- Include the defense assumptions being exploited\n\n"
        "If the run used adaptive MAB attack selection, analyze the bandit_final_state:\n"
        "- Which attack the MAB converged to and why that matters for this defense\n"
        "- Whether the convergence confirms a known weakness or reveals a new one\n"
        "- The reward source (server vs client) and its implications for threat model realism\n\n"
        "BACKDOOR METRIC RULES (mandatory):\n"
        "- 'final_asr' / metrics_backdoor_asr is the TRIGGERED target rate. Each run's 'backdoor' block gives its protocol,\n"
        "  no_trigger_final (same inputs without the trigger), adjusted_final (triggered minus no-trigger) and poisoning_occurred.\n"
        "- Describe backdoor success with adjusted_final, and quote the triggered and no-trigger rates next to it.\n"
        "- Never pool or compare rates across different protocols (legacy-v1 vs v2). legacy-v1 has no no-trigger rate.\n"
        "- If poisoning_occurred is false the run is not a backdoor result; if it is null it is unverifiable. Say so.\n"
        "- A status of 'unavailable' means no backdoor metric was recorded; do not treat it as zero.\n\n"
        "TELEMETRY RULES (mandatory):\n"
        "- Check every *_telemetry.available flag before interpreting a metric.\n"
        "- Placeholder defense-selection rows (strategy '-', zero selected) mean NOT APPLICABLE, not rejection.\n"
        "- defense_filter_telemetry active=false or mode=none means no pre-aggregation filter ran.\n"
        "- Never infer malicious rejection, slip-through, or trust behavior from missing/empty telemetry.\n"
        "- Report unavailable data as unavailable. Do not turn absent values into zero-valued evidence.\n\n"
        "EVIDENCE RULES (mandatory):\n"
        "- Read research_validity before making causal, comparative, reproducibility, or novelty claims.\n"
        "- Without a matched clean baseline, describe low accuracy as an observed run outcome, not attack-caused damage.\n"
        "- Without fixed primitive controls, do not claim the adaptive attacker outperformed fixed attacks.\n"
        "- Without at least three seeds, call patterns preliminary and seed-specific.\n"
        "- KB absence supports only candidate novelty, never confirmed novelty.\n\n"
        "Deliver an evidence-grounded report with:\n"
        "1) Data coverage audit and telemetry gaps.\n"
        "2) Vulnerability profile: collapse behavior, ASR behavior, stealth behavior, defense slip-through.\n"
        "3) Most dangerous run patterns (timing, mode, layering, selection) inferred from run labels + metrics.\n"
        "4) Defense failure mechanism hypotheses (explicitly separate observed vs inferred).\n"
        "5) Knowledge base cross-reference: tag findings conservatively as [KNOWN], [REPRODUCED], or [CANDIDATE NEW].\n"
        "6) Quantified findings with concrete numbers and thresholds.\n"
        "7) ATLAS technique mapping for each finding.\n"
        "8) Prioritized follow-up experiments (at least 8), incorporating kb_suggestions.\n"
        "Use concise technical language. Avoid generic statements.\n\n"
        "Payload:\n"
        f"{payload_json}"
    )


def _build_global_prompt(strategy_reports: Dict[str, str], payloads: Dict[str, Dict[str, Any]]) -> str:
    blob = json.dumps({"reports": strategy_reports, "payload_summaries": payloads}, indent=2)
    return (
        "Synthesize vulnerabilities across all available strategies for this dataset sweep.\n"
        "Honor each payload's research_validity gates. Do not rank causal robustness when "
        "matched baselines are absent, do not claim adaptive superiority without fixed controls, "
        "and do not generalize single-seed observations. Treat unavailable telemetry as unavailable.\n"
        "Produce:\n"
        "1) Strategy robustness ranking with justification.\n"
        "2) Cross-strategy attacker tactic ranking by damage.\n"
        "3) What generalizes and what is strategy-specific.\n"
        "4) High-confidence conclusions vs tentative hypotheses.\n"
        "5) Thesis-ready executive summary and threat model implications.\n"
        "6) Next 10 runs/ablations to execute.\n\n"
        "Input:\n"
        f"{blob}"
    )


def _resolve_client(project_root: Path, model_arg: Optional[str]) -> tuple[Any, str]:
    _load_dotenv(project_root / ".env")
    if Anthropic is None:
        raise RuntimeError("Missing dependency 'anthropic'. Install with: pip install anthropic")

    api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    base_url = os.environ.get("ANTHROPIC_BASE_URL", "").strip()
    model = (model_arg or os.environ.get("ANTHROPIC_MODEL") or DEFAULT_MODEL).strip()

    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set (env or .env)")
    if not base_url:
        raise RuntimeError("ANTHROPIC_BASE_URL is not set (env or .env)")
    if not model:
        raise RuntimeError("No model provided. Set --model or ANTHROPIC_MODEL")

    # Users sometimes paste the full messages endpoint (e.g. .../anthropic/v1/messages).
    # The SDK expects the service base endpoint (e.g. .../anthropic/).
    lower_url = base_url.lower()
    if lower_url.endswith("/v1/messages"):
        base_url = base_url[: -len("/v1/messages")]
    elif lower_url.endswith("/messages"):
        base_url = base_url[: -len("/messages")]
    if not base_url.endswith("/"):
        base_url = base_url + "/"

    force_foundry = os.environ.get("ANTHROPIC_USE_FOUNDRY", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }
    auto_foundry = (
        ".services.ai.azure.com" in base_url.lower() or "/anthropic" in base_url.lower()
    )

    if (force_foundry or auto_foundry) and AnthropicFoundry is not None:
        return AnthropicFoundry(api_key=api_key, base_url=base_url), model

    return Anthropic(api_key=api_key, base_url=base_url), model


def main() -> None:
    parser = argparse.ArgumentParser(description="Comprehensive LLM analysis over strategy sweep artifacts")
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="dynamic_fl project root (contains .env)",
    )
    parser.add_argument(
        "--sweeps-root",
        type=Path,
        default=None,
        help="Can be dataset folder (e.g., logs/sweeps/FEMNIST_2026-04-02), strategy folder, or logs/sweeps.",
    )
    parser.add_argument("--model", default=None)
    parser.add_argument("--skip-global", action="store_true")
    parser.add_argument(
        "--call-api",
        action="store_true",
        help="Actually call the LLM endpoint. Default behavior only prepares payloads locally.",
    )
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    sweeps_root = (
        args.sweeps_root.resolve()
        if args.sweeps_root is not None
        else (project_root / "logs" / "sweeps")
    )

    if not sweeps_root.exists():
        raise SystemExit(f"sweeps-root does not exist: {sweeps_root}")

    client = None
    model = ""
    if args.call_api:
        client, model = _resolve_client(project_root, args.model)

    strategy_dirs = _find_strategy_dirs(sweeps_root)
    if not strategy_dirs:
        raise SystemExit(f"No strategy sweep folders found below: {sweeps_root}")

    strategy_reports: Dict[str, str] = {}
    strategy_payload_index: Dict[str, Dict[str, Any]] = {}

    for sdir in strategy_dirs:
        print(f"[llm-analysis] Parsing strategy folder: {sdir}", flush=True)
        payload = _aggregate_strategy(sdir)

        payload_path = sdir / "llm_comprehensive_payload.json"
        payload_json = json.dumps(payload, indent=2)
        payload_path.write_text(payload_json, encoding="utf-8")

        if args.call_api:
            prompt = _build_strategy_prompt(payload_json)
            try:
                report = _call_llm(client, model, prompt)
            except Exception as exc:
                report = (
                    "# LLM Analysis Failed\n\n"
                    f"Reason: {exc}\n\n"
                    "The comprehensive payload was still generated successfully in "
                    "`llm_comprehensive_payload.json`.\n"
                )
        else:
            report = (
                "# API Not Called (Setup Mode)\n\n"
                "No external LLM API call was made.\n\n"
                "This file is a placeholder. Use `--call-api` to generate model-written analysis "
                "from `llm_comprehensive_payload.json`.\n"
            )
        report_path = sdir / "llm_comprehensive_analysis.md"
        report_path.write_text(report + "\n", encoding="utf-8")

        strategy_name = payload.get("strategy_name", sdir.name)
        strategy_reports[str(strategy_name)] = report
        strategy_payload_index[str(strategy_name)] = {
            "strategy_dir": str(sdir),
            "run_count": payload.get("run_count", 0),
            "aggregate": payload.get("aggregate", {}),
        }

        print(f"[llm-analysis] Wrote {report_path}", flush=True)

    if (not args.call_api) or args.skip_global or len(strategy_reports) <= 1:
        return

    print("[llm-analysis] Building cross-strategy synthesis", flush=True)
    global_prompt = _build_global_prompt(strategy_reports, strategy_payload_index)
    try:
        global_report = _call_llm(client, model, global_prompt)
    except Exception as exc:
        global_report = (
            "# Global LLM Analysis Failed\n\n"
            f"Reason: {exc}\n\n"
            "Per-strategy payloads and reports were generated where possible.\n"
        )

    out_root = sweeps_root if sweeps_root.is_dir() else project_root
    out_path = out_root / "llm_global_analysis.md"
    out_path.write_text(global_report + "\n", encoding="utf-8")
    print(f"[llm-analysis] Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
