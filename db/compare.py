"""Compare one experiment's results with the literature knowledge base and with what is already in the database.

For every defense x attack scenario of an experiment it works out:
  - how much damage was observed (clean minus attacked accuracy, in percentage points, per seed)
  - which attack primitives were actually run (the bandit's arms, for adaptive scenarios)
  - which ATLAS techniques those relate to (tentative mappings)
  - what the literature knowledge base says about that attack against that defense
  - what comparable results are already stored from other experiments
  - a conservative status and a list of caveats
and stores one row per scenario in the `findings` table.

Wording rule: a status is an observation compared with the knowledge base, never a confirmed
vulnerability and never "novel". "Candidate" statuses need replication and a literature check first.

Usage:  python db/compare.py <experiment folder name or sweep id>   (prints a summary)
"""

from __future__ import annotations

import json
import math
import sqlite3
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DB_DIR = Path(__file__).parent
sys.path.insert(0, str(DB_DIR))
import kb_loader  # noqa: E402

DAMAGE_PP = 5.0          # a drop at or above this many percentage points counts as "damage observed"
MIN_SEEDS = 3            # fewer seeds than this is never called replicated
FEW_ROUNDS = 30
FEW_CLIENTS = 50

STATUS_TEXT = {
    "known_weakness_reproduced": "Literature reports this attack beats this defense, and damage was observed here.",
    "unexpected_robust": "Literature reports a weakness, but little damage was observed here. Check settings and strength before drawing conclusions.",
    "known_robust_confirmed": "Literature reports this defense resists the attack, and little damage was observed here.",
    "unexpected_weakness": "Candidate: literature reports robustness, but damage was observed here. Needs replication and a literature check.",
    "untested_pair_damaging": "Candidate: the knowledge base covers this defense and attack but not this pairing, and damage was observed. Needs replication and a literature check.",
    "no_effect_observed": "No literature entry for this pairing, and little damage was observed.",
    "no_kb_coverage": "The defense or the attack is not in the knowledge base, so no literature comparison is possible. This is not evidence of novelty.",
    "no_baseline": "No matched clean baseline (same data, model, defense, seed, rounds, clients), so damage cannot be measured.",
}


def _uid() -> str:
    return uuid.uuid4().hex[:12]


def _mean_sd(v: List[float]) -> Tuple[Optional[float], Optional[float]]:
    if not v:
        return None, None
    m = sum(v) / len(v)
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) if len(v) >= 2 else None
    return m, sd


def _loads(s: Optional[str]) -> list:
    try:
        return json.loads(s) if s else []
    except (TypeError, ValueError):
        return []


def _scenario(label: Optional[str]) -> str:
    parts = (label or "").split("__")
    # attack-setting sweeps (epsilon, arms, ...) are tagged "atk-..." and must stay separate findings
    return "__".join([parts[0] or "unknown"] + [p for p in parts[1:] if p.startswith("atk-")])


def _canonical(conn, kind: str, name: str) -> Optional[str]:
    """Resolve a defense or attack name to the knowledge base's canonical name, or None."""
    for variant in {name.lower(), name.lower().replace("_", "-"), name.lower().replace("-", "_")}:
        row = conn.execute("SELECT canonical FROM kb_terms WHERE kind=? AND alias=?", (kind, variant)).fetchone()
        if row:
            return row[0]
    return None


def _primitives(conn, run_ids: List[str]) -> Dict[str, int]:
    """Attack primitives actually run, with the number of active rounds each, across the given runs."""
    counts: Dict[str, int] = {}
    q = ",".join("?" * len(run_ids))
    for name, n in conn.execute(
            f"SELECT attack_name, COUNT(*) FROM attack_events WHERE run_id IN ({q}) "
            f"AND COALESCE(attack_active, 1) = 1 AND attack_name IS NOT NULL AND attack_name NOT IN ('', '-', 'none') "
            f"GROUP BY attack_name", run_ids):
        for part in str(name).split("+"):
            part = part.strip()
            if part:
                counts[part] = counts.get(part, 0) + n
    return counts


def _novel_dimensions(conn, mode, selection, layering, win_start, ramp_end) -> List[dict]:
    wanted = []
    if mode == "adaptive":
        wanted.append("ND-001")
    if layering in ("fixed", "sample_k"):
        wanted.append("ND-002")
    if selection == "churn":
        wanted.append("ND-003")
    if selection == "sticky":
        wanted.append("ND-004")
    if (win_start or 0) > 0:
        wanted.append("ND-005")
    if (ramp_end or 0) > 1.0:
        wanted.append("ND-006")
    out = []
    for nd in wanted:
        r = conn.execute("SELECT nd_id, dimension, papers_found, papers_searched FROM kb_novel_dimensions WHERE nd_id=?", (nd,)).fetchone()
        if r:
            out.append({"id": r[0], "dimension": r[1], "papers_found": r[2], "papers_searched": r[3]})
    return out


def compare_sweep(conn: sqlite3.Connection, sweep_id: str, write: bool = True) -> List[dict]:
    """Build (and store) one finding per defense x scenario x settings group of the sweep."""
    kb_loader.apply_schema(conn)
    if conn.execute("SELECT COUNT(*) FROM kb_known_vulnerabilities").fetchone()[0] == 0:
        kb_loader.sync_kb(conn)

    sweep_name = conn.execute("SELECT sweep_name FROM sweeps WHERE sweep_id=?", (sweep_id,)).fetchone()
    sweep_name = sweep_name[0] if sweep_name else sweep_id

    cols = ("r.run_id, r.strategy, r.label, r.seed, r.attack_mode, r.selection_mode, r.layering_mode, r.dataset, "
            "r.partitioner, r.dirichlet_alpha, r.num_rounds, r.num_clients, r.model_architecture, r.malicious_fraction, "
            "r.attack_window_start, r.ramp_end, r.is_iid")
    attacked = conn.execute(f"SELECT {cols} FROM runs r WHERE r.sweep_id=? AND r.is_baseline=0 AND r.status='completed'", (sweep_id,)).fetchall()
    names = [c.strip().split(".")[1] for c in cols.split(",")]

    # group attacked runs into cells: same defense, scenario and settings
    cells: Dict[tuple, List[dict]] = {}
    for row in attacked:
        r = dict(zip(names, row))
        key = (r["strategy"], _scenario(r["label"]), r["dataset"], r["partitioner"], r["dirichlet_alpha"],
               r["num_rounds"], r["num_clients"], r["model_architecture"])
        cells.setdefault(key, []).append(r)

    findings: List[dict] = []
    for key, runs in cells.items():
        strategy, scenario = key[0], key[1]
        ids = [r["run_id"] for r in runs]
        q = ",".join("?" * len(ids))
        cmp_rows = conn.execute(
            f"SELECT attacked_run_id, clean_final_accuracy, attacked_final_accuracy, accuracy_drop, f1_macro_drop, "
            f"attacked_final_backdoor_asr, collapse_detected FROM baseline_comparisons WHERE attacked_run_id IN ({q})", ids).fetchall()
        drops = [c[3] * 100 for c in cmp_rows if c[3] is not None]
        mean_drop, sd_drop = _mean_sd(drops)
        clean = [c[1] for c in cmp_rows if c[1] is not None]
        att = [c[2] for c in cmp_rows if c[2] is not None]
        f1d = [c[4] * 100 for c in cmp_rows if c[4] is not None]
        asr = [c[5] for c in cmp_rows if c[5] is not None]
        per_seed = []
        seed_by_run = {r["run_id"]: r["seed"] for r in runs}
        for c in cmp_rows:
            per_seed.append({"seed": seed_by_run.get(c[0]), "clean": c[1], "attacked": c[2],
                             "drop_pp": None if c[3] is None else c[3] * 100,
                             "f1_macro_drop_pp": None if c[4] is None else c[4] * 100, "backdoor_asr": c[5]})

        first = runs[0]
        prim = _primitives(conn, ids)

        # --- ATLAS (tentative)
        atlas: Dict[str, str] = {}
        sources = list(prim) + (["adaptive_mab"] if first["attack_mode"] == "adaptive" else [])
        for src in sources:
            for tid, name in conn.execute(
                    "SELECT t.technique_id, t.name FROM attack_atlas_map m JOIN atlas_techniques t USING(technique_id) "
                    "WHERE m.attack_name=?", (src,)):
                atlas[tid] = name

        # --- literature
        defense_kb = _canonical(conn, "defense", strategy)
        attack_kb = {p: _canonical(conn, "attack", p) for p in prim}
        recognised = [a for a in attack_kb.values() if a]
        kv: List[tuple] = []
        for a in set(recognised):
            if defense_kb:
                kv += conn.execute("SELECT kv_id, attack, defense, effective, first_demonstrated, confirmed_by, mechanism "
                                   "FROM kb_known_vulnerabilities WHERE attack=? AND defense=?", (a, defense_kb)).fetchall()
        any_weak = any(v[3] == 1 for v in kv)
        any_robust = any(v[3] == 0 for v in kv)
        expected = "weak" if any_weak else ("robust" if any_robust else "untested")

        paper_keys: List[str] = []
        for v in kv:
            if v[4]:
                paper_keys.append(v[4])
            paper_keys += _loads(v[5])
        if defense_kb:
            for a in set(recognised):
                for (k,) in conn.execute(
                        "SELECT paper_key FROM kb_papers WHERE defenses_tested LIKE ? AND attacks_tested LIKE ? "
                        "ORDER BY year DESC LIMIT 6", (f'%"{defense_kb}"%', f'%"{a}"%')):
                    paper_keys.append(k)
        paper_keys = list(dict.fromkeys(paper_keys))[:12]
        papers = []
        for k in paper_keys:
            row = conn.execute("SELECT paper_key, title, year, venue, url, scope FROM kb_papers WHERE paper_key=?", (k,)).fetchone()
            if row:
                papers.append(dict(zip(("key", "title", "year", "venue", "url", "scope"), row)))

        # --- status (conservative)
        damaging = mean_drop is not None and mean_drop >= DAMAGE_PP
        if mean_drop is None:
            status, reason = "no_baseline", "No baseline comparison exists for these runs."
        elif defense_kb is None or not recognised:
            missing = []
            if defense_kb is None:
                missing.append(f"defense '{strategy}'")
            if not recognised:
                missing.append("attack(s) " + ", ".join(sorted(prim)) if prim else "attack primitives")
            status, reason = "no_kb_coverage", "Not found in the knowledge base: " + "; ".join(missing) + "."
        elif expected == "weak":
            status = "known_weakness_reproduced" if damaging else "unexpected_robust"
            reason = f"Observed mean drop {mean_drop:.1f} pp against a {DAMAGE_PP:.0f} pp damage threshold."
        elif expected == "robust":
            status = "unexpected_weakness" if damaging else "known_robust_confirmed"
            reason = f"Observed mean drop {mean_drop:.1f} pp against a {DAMAGE_PP:.0f} pp damage threshold."
        else:
            status = "untested_pair_damaging" if damaging else "no_effect_observed"
            reason = f"No knowledge-base entry for this pairing. Observed mean drop {mean_drop:.1f} pp."

        # --- prior results already in the database (other experiments), comparable settings only
        prior = conn.execute(
            "SELECT s.sweep_name, COUNT(*), AVG(bc.accuracy_drop) * 100 FROM baseline_comparisons bc "
            "JOIN runs a ON a.run_id = bc.attacked_run_id JOIN sweeps s ON s.sweep_id = a.sweep_id "
            "WHERE a.sweep_id != ? AND a.strategy=? AND a.dataset=? AND COALESCE(a.partitioner,'')=COALESCE(?,'') "
            "AND COALESCE(a.dirichlet_alpha,-1)=COALESCE(?,-1) AND COALESCE(a.num_rounds,-1)=COALESCE(?,-1) "
            "AND COALESCE(a.num_clients,-1)=COALESCE(?,-1) AND COALESCE(a.model_architecture,'')=COALESCE(?,'') "
            "AND COALESCE(a.attack_mode,'')=COALESCE(?,'') AND COALESCE(a.selection_mode,'')=COALESCE(?,'') "
            "AND COALESCE(a.layering_mode,'')=COALESCE(?,'') GROUP BY s.sweep_name ORDER BY s.sweep_name",
            (sweep_id, strategy, first["dataset"], first["partitioner"], first["dirichlet_alpha"], first["num_rounds"],
             first["num_clients"], first["model_architecture"], first["attack_mode"], first["selection_mode"],
             first["layering_mode"])).fetchall()
        prior_n = sum(p[1] for p in prior)
        prior_mean = (sum(p[1] * p[2] for p in prior) / prior_n) if prior_n else None
        related = conn.execute(
            "SELECT s.sweep_name, a.dataset, a.num_rounds, a.num_clients, COUNT(*), AVG(bc.accuracy_drop) * 100 "
            "FROM baseline_comparisons bc JOIN runs a ON a.run_id = bc.attacked_run_id JOIN sweeps s ON s.sweep_id = a.sweep_id "
            "WHERE a.sweep_id != ? AND a.strategy=? AND COALESCE(a.attack_mode,'')=COALESCE(?,'') "
            "AND COALESCE(a.selection_mode,'')=COALESCE(?,'') "
            "AND NOT (a.dataset=? AND COALESCE(a.num_rounds,-1)=COALESCE(?,-1) AND COALESCE(a.num_clients,-1)=COALESCE(?,-1)) "
            "GROUP BY s.sweep_name, a.dataset, a.num_rounds, a.num_clients ORDER BY 5 DESC LIMIT 5",
            (sweep_id, strategy, first["attack_mode"], first["selection_mode"], first["dataset"], first["num_rounds"],
             first["num_clients"])).fetchall()

        # --- caveats
        caveats: List[str] = []
        # Replication is counted from MATCHED attacked/baseline pairs only, never from the number of attacked runs.
        n_seeds = len({seed_by_run[c[0]] for c in cmp_rows})
        prov = conn.execute(
            f"SELECT run_id, eval_protocol, backdoor_asr_protocol, eval_overlaps_training FROM run_provenance WHERE run_id IN ({q})",
            ids).fetchall()
        if len(prov) < len(ids):
            caveats.append(f"{len(ids) - len(prov)} of {len(ids)} attacked run(s) have no recorded effective configuration, "
                           "so their evaluation and backdoor-metric protocols are unknown")
        if len({p_[1] for p_ in prov}) > 1 or len({p_[2] for p_ in prov}) > 1:
            caveats.append("the runs in this group used different evaluation or backdoor-ASR protocols and should not be pooled")
        if any(p_[3] for p_ in prov):
            caveats.append("the server evaluation set overlaps the clients' training data (legacy FEMNIST protocol), so accuracy is not held-out accuracy")
        if "backdoor" in prim and any(p_[2] is None for p_ in prov) and len(prov) < len(ids):
            caveats.append("backdoor ASR of runs without provenance is the legacy protocol (counts samples already of the target class)")
        if n_seeds < MIN_SEEDS:
            caveats.append(f"{n_seeds} seed(s): needs {MIN_SEEDS}+ before it can be called replicated")
        if sd_drop is not None and mean_drop is not None and sd_drop >= max(5.0, 0.5 * abs(mean_drop)):
            caveats.append(f"high variance across seeds (SD {sd_drop:.1f} pp)")
        if first["num_rounds"] and first["num_rounds"] < FEW_ROUNDS:
            caveats.append(f"short run ({first['num_rounds']} rounds)")
        if first["num_clients"] and first["num_clients"] < FEW_CLIENTS:
            caveats.append(f"small federation ({first['num_clients']} clients)")
        if first["partitioner"] == "dirichlet":
            has_iid = conn.execute(
                "SELECT 1 FROM runs WHERE is_iid=1 AND is_baseline=0 AND strategy=? AND dataset=? "
                "AND COALESCE(attack_mode,'')=COALESCE(?,'') LIMIT 1", (strategy, first["dataset"], first["attack_mode"])).fetchone()
            if not has_iid:
                caveats.append("no IID control in the database, so non-IID effects are not separated from the attack")
        if strategy == "mab-rfl":
            caveats.append("this repository's MAB-RFL is a MAB-RFL-inspired reputation weighting, not a reimplementation, so literature results may not transfer")
        if first["attack_mode"] == "adaptive" and prim and min(prim.values()) / max(1, len(runs)) < 3:
            caveats.append("the bandit tried at least one attack fewer than 3 times per run, so per-attack literature expectations are weak evidence here")
        if "backdoor" in prim:
            caveats.append("backdoor success depends on the trigger and target class used here")

        nd = _novel_dimensions(conn, first["attack_mode"], first["selection_mode"], first["layering_mode"],
                               first["attack_window_start"], first["ramp_end"])

        finding = {
            "finding_id": f"fnd_{_uid()}", "sweep_id": sweep_id, "sweep_name": sweep_name,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "strategy": strategy, "scenario": scenario,
            "attack_primitives": prim, "n_seeds": n_seeds,
            "mean_drop_pp": mean_drop, "sd_drop_pp": sd_drop,
            "mean_clean_accuracy": (sum(clean) / len(clean)) if clean else None,
            "mean_attacked_accuracy": (sum(att) / len(att)) if att else None,
            "status": status, "status_reason": reason,
            "evidence_level": ("replicated" if n_seeds >= MIN_SEEDS else f"preliminary ({n_seeds} matched seed(s), below {MIN_SEEDS})"),
            "status_text": ("" if n_seeds >= MIN_SEEDS else f"Preliminary, {n_seeds} matched seed(s): ") + STATUS_TEXT[status],
            "atlas": [{"id": k, "name": v} for k, v in sorted(atlas.items())],
            "kb_defense": defense_kb, "kb_attacks": attack_kb, "kb_expectation": expected,
            "kb_vulns": [{"id": v[0], "attack": v[1], "defense": v[2], "effective": bool(v[3]),
                          "first_demonstrated": v[4], "mechanism": v[6]} for v in kv],
            "papers": papers, "novel_dimensions": nd,
            "prior_runs": prior_n, "prior_mean_drop_pp": prior_mean,
            "prior_by_experiment": [{"experiment": p[0], "n": p[1], "mean_drop_pp": p[2]} for p in prior],
            "related_other_settings": [{"experiment": r[0], "dataset": r[1], "rounds": r[2], "clients": r[3],
                                        "n": r[4], "mean_drop_pp": r[5]} for r in related],
            "caveats": caveats, "per_seed": per_seed,
            "mean_f1_macro_drop_pp": (sum(f1d) / len(f1d)) if f1d else None,
            "peak_backdoor_asr": max(asr) if asr else None,
            "settings": {k: first[k] for k in ("dataset", "partitioner", "dirichlet_alpha", "num_rounds", "num_clients",
                                               "model_architecture", "malicious_fraction", "attack_mode",
                                               "selection_mode", "layering_mode")},
        }
        findings.append(finding)

    if write:
        with conn:
            conn.execute("DELETE FROM findings WHERE sweep_id=?", (sweep_id,))
            for f in findings:
                conn.execute(
                    "INSERT INTO findings VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (f["finding_id"], sweep_id, f["created_at"], f["strategy"], f["scenario"],
                     json.dumps(f["attack_primitives"]), f["n_seeds"], f["mean_drop_pp"], f["sd_drop_pp"],
                     f["mean_clean_accuracy"], f["mean_attacked_accuracy"], f["status"], f["status_reason"],
                     json.dumps([a["id"] for a in f["atlas"]]), json.dumps([v["id"] for v in f["kb_vulns"]]),
                     json.dumps([p["key"] for p in f["papers"]]), json.dumps([n["id"] for n in f["novel_dimensions"]]),
                     f["prior_runs"], f["prior_mean_drop_pp"], json.dumps(f["caveats"]),
                     json.dumps({"per_seed": f["per_seed"], "kb_expectation": f["kb_expectation"],
                                 "prior_by_experiment": f["prior_by_experiment"],
                                 "related_other_settings": f["related_other_settings"]})))
    return findings


def kb_summary(conn: sqlite3.Connection) -> dict:
    out = dict(conn.execute("SELECT key, value FROM kb_meta").fetchall())
    out["papers"] = conn.execute("SELECT COUNT(*) FROM kb_papers").fetchone()[0]
    out["known_vulnerabilities"] = conn.execute("SELECT COUNT(*) FROM kb_known_vulnerabilities").fetchone()[0]
    return out


def main() -> int:
    import os
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    db_path = Path(os.environ.get("DYNAMIC_FL_DB") or DB_DIR / "dynamic_fl.sqlite")
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA foreign_keys = ON")
    row = conn.execute("SELECT sweep_id FROM sweeps WHERE sweep_name=? OR sweep_id=?", (sys.argv[1], sys.argv[1])).fetchone()
    if not row:
        print(f"No sweep or experiment named {sys.argv[1]!r} in {db_path}")
        return 1
    for f in compare_sweep(conn, row[0]):
        d = "n/a" if f["mean_drop_pp"] is None else f"{f['mean_drop_pp']:.1f} pp"
        print(f"{f['strategy']:14s} {f['scenario']:22s} drop {d:>9s}  {f['status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
