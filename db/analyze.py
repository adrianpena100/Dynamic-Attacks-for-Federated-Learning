"""
MITRE ATLAS vulnerability analysis pipeline for Dynamic FL.

Queries the database, classifies findings via ATLAS mapping, scores severity,
populates the agent_recommendations table, and generates a markdown report.

Usage:
    python db/analyze.py                  # analyze + generate report
    python db/analyze.py --report-only    # just regenerate the report from existing recommendations
"""

import json
import os
import sqlite3
import sys
import uuid
from datetime import datetime
from pathlib import Path

DB_DIR = Path(__file__).parent
DB_PATH = Path(os.environ.get("DYNAMIC_FL_DB") or DB_DIR / "dynamic_fl.sqlite")
REPORT_PATH = DB_DIR.parent / "docs" / "reports"

sys.path.insert(0, str(DB_DIR))
from atlas_mapping import (
    ATLAS_TECHNIQUES,
    build_finding_context,
    classify_finding,
    get_attack_techniques,
    get_novelty_summary,
    is_novel_dimension,
    lookup_known_vulnerability,
)


def _uid():
    return uuid.uuid4().hex[:12]


def get_conn():
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


# ---------------------------------------------------------------------------
# Analysis queries — extract findings from the database
# ---------------------------------------------------------------------------

def find_defense_collapses(conn):
    """Find defenses where accuracy collapsed below 5% under attack."""
    rows = conn.execute("""
        SELECT
            bc.strategy,
            r.attack_mode,
            r.layering_mode,
            r.selection_mode,
            bc.accuracy_drop,
            bc.attacked_final_accuracy,
            bc.clean_final_accuracy,
            bc.f1_macro_drop,
            bc.collapse_detected,
            ae.attack_name AS final_attack
        FROM baseline_comparisons bc
        JOIN runs r ON r.run_id = bc.attacked_run_id
        LEFT JOIN attack_events ae ON ae.run_id = bc.attacked_run_id
            AND ae.round = (SELECT MAX(round) FROM attack_events WHERE run_id = ae.run_id)
        WHERE bc.collapse_detected = 1
        ORDER BY bc.accuracy_drop DESC
    """).fetchall()
    return [dict(r) for r in rows]


def find_accuracy_degradations(conn):
    """Find significant accuracy drops (>10pp) without full collapse."""
    rows = conn.execute("""
        SELECT
            bc.strategy,
            r.attack_mode,
            r.layering_mode,
            r.selection_mode,
            bc.accuracy_drop,
            bc.attacked_final_accuracy,
            bc.clean_final_accuracy,
            bc.f1_macro_drop,
            bc.collapse_detected,
            ae.attack_name AS final_attack
        FROM baseline_comparisons bc
        JOIN runs r ON r.run_id = bc.attacked_run_id
        LEFT JOIN attack_events ae ON ae.run_id = bc.attacked_run_id
            AND ae.round = (SELECT MAX(round) FROM attack_events WHERE run_id = ae.run_id)
        WHERE bc.accuracy_drop > 0.1 AND bc.collapse_detected = 0
        ORDER BY bc.accuracy_drop DESC
    """).fetchall()
    return [dict(r) for r in rows]


def find_slipthrough_rates(conn):
    """Find strategies with high malicious client slipthrough."""
    rows = conn.execute("""
        SELECT
            r.strategy,
            SUM(CASE WHEN ds.is_malicious = 1 AND ds.selected_for_aggregation = 1 THEN 1 ELSE 0 END) AS mal_selected,
            SUM(CASE WHEN ds.is_malicious = 1 THEN 1 ELSE 0 END) AS mal_total,
            ROUND(
                SUM(CASE WHEN ds.is_malicious = 1 AND ds.selected_for_aggregation = 1 THEN 1 ELSE 0 END) * 1.0
                / MAX(SUM(CASE WHEN ds.is_malicious = 1 THEN 1 ELSE 0 END), 1),
            3) AS slip_rate
        FROM defense_selection ds
        JOIN runs r ON r.run_id = ds.run_id
        WHERE r.is_baseline = 0
        GROUP BY r.strategy
        HAVING slip_rate > 0.3
        ORDER BY slip_rate DESC
    """).fetchall()
    return [dict(r) for r in rows]


def find_trust_failures(conn):
    """Find malicious clients with trust scores > 0.5."""
    rows = conn.execute("""
        SELECT
            r.strategy,
            tm.round,
            tm.client_id,
            tm.trust_score,
            tm.effective_weight,
            tm.reputation,
            COUNT(*) AS occurrences
        FROM trust_metrics tm
        JOIN runs r ON r.run_id = tm.run_id
        JOIN client_attack_events cae
          ON cae.run_id = tm.run_id AND cae.round = tm.round
             AND CAST(cae.src_node_id AS TEXT) = CAST(tm.client_id AS TEXT)
        WHERE cae.is_malicious = 1
          AND r.is_baseline = 0
          AND tm.trust_score > 0.5
        GROUP BY r.strategy
        ORDER BY tm.trust_score DESC
    """).fetchall()
    return [dict(r) for r in rows]


def find_trust_separation(conn):
    """Find strategies with poor trust score separation between benign and malicious."""
    rows = conn.execute("""
        SELECT
            r.strategy,
            cae.is_malicious,
            AVG(tm.trust_score) AS avg_trust,
            MIN(tm.trust_score) AS min_trust,
            MAX(tm.trust_score) AS max_trust,
            COUNT(*) AS n
        FROM trust_metrics tm
        JOIN runs r ON r.run_id = tm.run_id
        JOIN client_attack_events cae
          ON cae.run_id = tm.run_id AND cae.round = tm.round
             AND CAST(cae.src_node_id AS TEXT) = CAST(tm.client_id AS TEXT)
        WHERE r.is_baseline = 0
        GROUP BY r.strategy, cae.is_malicious
        ORDER BY r.strategy, cae.is_malicious
    """).fetchall()

    findings = []
    by_strategy = {}
    for r in rows:
        d = dict(r)
        by_strategy.setdefault(d["strategy"], {})[d["is_malicious"]] = d

    for strategy, groups in by_strategy.items():
        if 0 in groups and 1 in groups:
            benign_avg = groups[0]["avg_trust"]
            mal_avg = groups[1]["avg_trust"]
            separation = benign_avg - mal_avg
            if separation < 0.1:
                findings.append({
                    "strategy": strategy,
                    "benign_avg_trust": benign_avg,
                    "malicious_avg_trust": mal_avg,
                    "separation": separation,
                })
    return findings


def find_stealth_evasion(conn):
    """Find rounds where stealth-capped malicious norms evade detection."""
    rows = conn.execute("""
        SELECT
            r.strategy,
            ae.attack_name,
            COUNT(*) AS evasion_rounds,
            r.num_rounds
        FROM attack_events ae
        JOIN runs r ON r.run_id = ae.run_id
        WHERE ae.stealth_applied = 1
          AND ae.max_mal_norm_post <= ae.honest_norm_p90
        GROUP BY r.strategy, ae.attack_name
        ORDER BY evasion_rounds DESC
    """).fetchall()
    return [dict(r) for r in rows]


def find_adaptive_convergence(conn):
    """Find dominant attacks per defense (MAB convergence patterns)."""
    rows = conn.execute("""
        SELECT
            r.strategy,
            ae.attack_name,
            COUNT(*) AS rounds_selected
        FROM attack_events ae
        JOIN runs r ON r.run_id = ae.run_id
        WHERE r.is_baseline = 0
        GROUP BY r.strategy, ae.attack_name
        ORDER BY r.strategy, rounds_selected DESC
    """).fetchall()

    # Get total attacked rounds per strategy
    totals = conn.execute("""
        SELECT r.strategy, COUNT(*) AS total_rounds
        FROM attack_events ae
        JOIN runs r ON r.run_id = ae.run_id
        WHERE r.is_baseline = 0
        GROUP BY r.strategy
    """).fetchall()
    total_by_strategy = {t["strategy"]: t["total_rounds"] for t in totals}

    findings = []
    by_strategy = {}
    for r in rows:
        d = dict(r)
        by_strategy.setdefault(d["strategy"], []).append(d)

    for strategy, attacks in by_strategy.items():
        if not attacks:
            continue
        total = total_by_strategy.get(strategy, 30)
        for a in attacks:
            a["fraction"] = round(a["rounds_selected"] / max(total, 1), 3)
        attacks.sort(key=lambda x: x["fraction"], reverse=True)
        if attacks[0]["fraction"] > 0.3:
            findings.append({
                "strategy": strategy,
                "dominant_attack": attacks[0]["attack_name"],
                "fraction": attacks[0]["fraction"],
                "all_attacks": attacks,
            })
    return findings


def find_resilient_defenses(conn):
    """Find defenses that showed minimal accuracy degradation."""
    rows = conn.execute("""
        SELECT
            bc.strategy,
            bc.accuracy_drop,
            bc.attacked_final_accuracy,
            bc.clean_final_accuracy,
            bc.collapse_detected
        FROM baseline_comparisons bc
        WHERE bc.accuracy_drop < 0.05 AND bc.accuracy_drop > -0.05
        ORDER BY ABS(bc.accuracy_drop) ASC
    """).fetchall()
    return [dict(r) for r in rows]


def find_backdoor_success(conn):
    """Find runs where backdoor ASR increased significantly."""
    rows = conn.execute("""
        SELECT
            bc.strategy,
            r.attack_mode,
            r.layering_mode,
            r.selection_mode,
            bc.backdoor_asr_increase,
            bc.attacked_final_backdoor_asr,
            bc.accuracy_drop,
            bc.attacked_final_accuracy,
            bc.clean_final_accuracy,
            ae.attack_name AS final_attack
        FROM baseline_comparisons bc
        JOIN runs r ON r.run_id = bc.attacked_run_id
        LEFT JOIN attack_events ae ON ae.run_id = bc.attacked_run_id
            AND ae.round = (SELECT MAX(round) FROM attack_events WHERE run_id = ae.run_id)
        WHERE bc.backdoor_asr_increase > 0.1
        ORDER BY bc.backdoor_asr_increase DESC
    """).fetchall()
    return [dict(r) for r in rows]


def find_composite_synergies(conn):
    """Find composite attacks that are significantly more damaging than single attacks."""
    rows = conn.execute("""
        SELECT
            bc.strategy,
            r.layering_mode,
            ae.attack_name AS final_attack,
            AVG(bc.accuracy_drop) AS avg_drop,
            SUM(bc.collapse_detected) AS collapse_count,
            COUNT(*) AS run_count,
            r.selection_mode,
            r.attack_mode
        FROM baseline_comparisons bc
        JOIN runs r ON r.run_id = bc.attacked_run_id
        LEFT JOIN attack_events ae ON ae.run_id = bc.attacked_run_id
            AND ae.round = (SELECT MAX(round) FROM attack_events WHERE run_id = ae.run_id)
        WHERE r.is_baseline = 0
          AND ae.attack_name LIKE '%+%'
        GROUP BY bc.strategy, r.layering_mode
        HAVING collapse_count > 0 OR avg_drop > 0.2
        ORDER BY avg_drop DESC
    """).fetchall()
    return [dict(r) for r in rows]


def find_scheduling_sensitivity(conn):
    """Find cases where scheduling mode significantly changes attack outcome."""
    rows = conn.execute("""
        SELECT
            bc.strategy,
            r.selection_mode,
            AVG(bc.accuracy_drop) AS avg_drop,
            SUM(bc.collapse_detected) AS collapse_count,
            COUNT(*) AS run_count,
            r.attack_mode,
            r.layering_mode
        FROM baseline_comparisons bc
        JOIN runs r ON r.run_id = bc.attacked_run_id
        WHERE r.is_baseline = 0
        GROUP BY bc.strategy, r.selection_mode
        ORDER BY bc.strategy, avg_drop DESC
    """).fetchall()

    findings = []
    by_strategy = {}
    for r in rows:
        d = dict(r)
        by_strategy.setdefault(d["strategy"], []).append(d)

    for strategy, modes in by_strategy.items():
        if len(modes) < 2:
            continue
        modes.sort(key=lambda x: x["avg_drop"] or 0, reverse=True)
        worst = modes[0]
        best = modes[-1]
        gap = (worst["avg_drop"] or 0) - (best["avg_drop"] or 0)
        if gap > 0.1 or (worst["collapse_count"] and not best["collapse_count"]):
            findings.append({
                "strategy": strategy,
                "worst_mode": worst["selection_mode"],
                "worst_drop": worst["avg_drop"],
                "worst_collapses": worst["collapse_count"],
                "best_mode": best["selection_mode"],
                "best_drop": best["avg_drop"],
                "gap": gap,
                "attack_mode": worst.get("attack_mode"),
                "layering_mode": worst.get("layering_mode"),
            })
    return findings


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def score_finding(finding_type, data, discovery_type=None):
    """Score a finding for defense_weakness, attack_effectiveness, evidence_strength."""

    if finding_type == "defense_collapse":
        weakness = min(1.0, 0.7 + (data.get("accuracy_drop", 0) or 0))
        effectiveness = 0.9 if data.get("collapse_detected") else 0.7
        evidence = 0.6  # single seed
    elif finding_type == "accuracy_degradation":
        drop = data.get("accuracy_drop", 0) or 0
        weakness = min(1.0, 0.3 + drop * 2)
        effectiveness = min(1.0, 0.3 + drop * 2)
        evidence = 0.5
    elif finding_type == "high_slipthrough":
        rate = data.get("slip_rate", 0) or 0
        weakness = min(1.0, rate)
        effectiveness = min(1.0, rate * 0.8)
        evidence = 0.6
    elif finding_type == "trust_failure":
        weakness = 0.8
        effectiveness = 0.7
        evidence = 0.5
    elif finding_type == "poor_trust_separation":
        weakness = 0.6
        effectiveness = 0.5
        evidence = 0.5
    elif finding_type == "stealth_evasion":
        weakness = 0.5
        effectiveness = 0.6
        evidence = 0.5
    elif finding_type == "adaptive_convergence":
        weakness = 0.5
        effectiveness = 0.5
        evidence = 0.7
    elif finding_type == "resilient_defense":
        weakness = 0.1
        effectiveness = 0.1
        evidence = 0.6
    elif finding_type == "backdoor_success":
        asr = data.get("backdoor_asr_increase", 0) or 0
        weakness = min(1.0, 0.5 + asr)
        effectiveness = min(1.0, 0.5 + asr)
        evidence = 0.6
    else:
        weakness = 0.3
        effectiveness = 0.3
        evidence = 0.3

    # Boost evidence when an automated discovery was flagged
    if discovery_type:
        evidence = min(1.0, evidence + 0.15)
        weakness = min(1.0, weakness + 0.1)

    priority = 0.4 * weakness + 0.3 * effectiveness + 0.3 * evidence
    return {
        "defense_weakness_score": round(weakness, 2),
        "attack_effectiveness_score": round(effectiveness, 2),
        "evidence_strength": round(evidence, 2),
        "priority_score": round(priority, 2),
    }


# ---------------------------------------------------------------------------
# Write recommendations to database
# ---------------------------------------------------------------------------

def write_recommendations(conn, findings):
    """Write classified findings to the agent_recommendations table."""
    conn.execute("DELETE FROM agent_recommendations")

    now = datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")

    for f in findings:
        atlas_ids = ",".join(f["classification"]["atlas_technique_ids"])
        novelty = f["classification"]["novelty_status"]
        scores = f["scores"]

        config = json.dumps({
            "strategy": f.get("strategy", ""),
            "attack": f.get("attack", ""),
            "pattern": f.get("pattern", ""),
        })

        discovery_type = f["classification"].get("discovery_type")
        assumption_violated = f["classification"].get("assumption_violated")

        conn.execute(
            """INSERT INTO agent_recommendations VALUES
               (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                f"rec_{_uid()}",
                now,
                None,  # run_id (could be linked but not critical)
                f.get("strategy", ""),
                f.get("attack", ""),
                "flwrlabs/femnist",
                f.get("attack_mode", ""),
                f.get("selection_mode", ""),
                f.get("layering_mode", ""),
                scores["defense_weakness_score"],
                scores["attack_effectiveness_score"],
                scores["evidence_strength"],
                scores["priority_score"],
                config,
                f["classification"]["rationale"],
                atlas_ids,
                novelty,
                discovery_type,
                assumption_violated,
            ),
        )
    conn.commit()


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------

def generate_report(conn, findings):
    """Generate a markdown vulnerability report with ATLAS mappings."""

    lines = []
    lines.append("# Dynamic FL Vulnerability Analysis Report — MITRE ATLAS Mapped")
    lines.append("")
    lines.append(f"Generated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}")
    lines.append("")

    # --- Database summary ---
    total_runs = conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
    strategies = conn.execute(
        "SELECT DISTINCT strategy FROM runs ORDER BY strategy"
    ).fetchall()
    strategy_list = [s[0] for s in strategies]
    total_comparisons = conn.execute("SELECT COUNT(*) FROM baseline_comparisons").fetchone()[0]
    datasets = conn.execute(
        "SELECT dataset, COUNT(*) FROM runs GROUP BY dataset ORDER BY dataset"
    ).fetchall()
    max_seeds_per_config = conn.execute(
        """
        SELECT COALESCE(MAX(seed_count), 0) FROM (
            SELECT COUNT(DISTINCT seed) AS seed_count
            FROM runs
            GROUP BY strategy, dataset, partitioner, dirichlet_alpha,
                     is_baseline, attack_mode, selection_mode, layering_mode
        )
        """
    ).fetchone()[0]
    fixed_control_count = conn.execute(
        "SELECT COUNT(*) FROM runs WHERE attack_enabled = 1 AND attack_mode = 'phase'"
    ).fetchone()[0]

    lines.append("## Database Summary")
    lines.append("")
    lines.append(f"- **Runs ingested:** {total_runs}")
    lines.append(f"- **Strategies tested:** {', '.join(strategy_list)}")
    lines.append(f"- **Baseline comparisons:** {total_comparisons}")
    lines.append(
        "- **Datasets:** " + ", ".join(f"{name} ({count} runs)" for name, count in datasets)
    )
    lines.append(f"- **Maximum distinct seeds in a matched configuration:** {max_seeds_per_config}")
    lines.append(f"- **Fixed primitive control runs (`attack_mode=phase`):** {fixed_control_count}")
    lines.append("")

    lines.append("## Evidence Policy")
    lines.append("")
    lines.append(
        "This report contains candidate observations. A finding is not replicated unless "
        "the same matched configuration has at least three seeds. Attack-caused degradation "
        "requires a matched clean baseline, and adaptive superiority requires matched fixed "
        "primitive controls. Candidate novelty means only that the interaction was not found "
        "in the current knowledge base; it is not confirmed novelty."
    )
    if max_seeds_per_config < 3:
        lines.append("")
        lines.append(
            f"**Current gate:** no configuration reaches the three-seed requirement "
            f"(maximum observed: {max_seeds_per_config}). Cross-seed claims remain preliminary."
        )
    if fixed_control_count == 0:
        lines.append("")
        lines.append(
            "**Current gate:** no fixed primitive control runs are stored, so the database "
            "cannot support a claim that adaptive MAB outperforms fixed attacks."
        )
    lines.append("")

    # --- Executive summary ---
    lines.append("## Executive Summary")
    lines.append("")

    collapses = [f for f in findings if f["pattern"] == "defense_collapse"]
    resilient = [f for f in findings if f["pattern"] == "resilient_defense"]
    degraded = [f for f in findings if f["pattern"] == "accuracy_degradation"]

    if collapses:
        collapsed_defenses = sorted(set(f["strategy"] for f in collapses))
        lines.append(f"**Collapsed under attack:** {', '.join(collapsed_defenses)}")
        for f in collapses:
            lines.append(
                f"  - {f['strategy']}: {f.get('clean_final_accuracy', 0):.1%} → "
                f"{f.get('attacked_final_accuracy', 0):.1%} "
                f"(drop: {f.get('accuracy_drop', 0):.1%}) "
                f"under {f.get('attack', 'unknown')}"
            )
        lines.append("")

    if resilient:
        resilient_defenses = sorted(set(f["strategy"] for f in resilient))
        lines.append(f"**Resilient (minimal degradation):** {', '.join(resilient_defenses)}")
        for f in resilient:
            lines.append(
                f"  - {f['strategy']}: {f.get('clean_final_accuracy', 0):.1%} → "
                f"{f.get('attacked_final_accuracy', 0):.1%} "
                f"(drop: {f.get('accuracy_drop', 0):.1%})"
            )
        lines.append("")

    if degraded:
        degraded_defenses = sorted(set(f["strategy"] for f in degraded))
        lines.append(f"**Significant degradation (no collapse):** {', '.join(degraded_defenses)}")
        lines.append("")

    # --- Per-finding analysis ---
    lines.append("## Findings with MITRE ATLAS Mapping")
    lines.append("")

    for i, f in enumerate(findings, 1):
        c = f["classification"]
        s = f["scores"]
        atlas_str = ", ".join(
            f'{t["id"]} ({t["name"]})'
            for t in c["atlas_techniques"]
        )

        ctx = build_finding_context(
            attack=f.get("attack", "unknown"),
            defense=f.get("strategy", "unknown"),
            pattern=f["pattern"],
            accuracy_drop=f.get("accuracy_drop"),
            slipthrough_rate=f.get("slipthrough_rate"),
            trust_score=f.get("trust_score"),
            dominant_attack_fraction=f.get("fraction"),
            selection_mode=f.get("selection_mode"),
            layering_mode=f.get("layering_mode"),
        )

        lines.append(f"### Finding {i}: {f['pattern'].replace('_', ' ').title()} — {f['strategy']}")
        lines.append("")
        lines.append(f"| Field | Value |")
        lines.append(f"|-------|-------|")
        lines.append(f"| Defense | {f['strategy']} ({ctx['defense_profile']['category']}) |")
        lines.append(f"| Attack | {f.get('attack', 'N/A')} ({ctx['attack_profile']['category']}) |")
        lines.append(f"| Pattern | {f['pattern']} |")
        lines.append(f"| ATLAS Techniques | {atlas_str} |")
        lines.append(f"| Novelty Status | **{c['novelty_status']}** |")
        if c.get("discovery_type"):
            lines.append(f"| Discovery Type | **{c['discovery_type']}** |")
            if c.get("assumption_violated"):
                lines.append(f"| Assumption Violated | {c['assumption_violated']} |")
        lines.append(f"| Severity | {c['severity']} |")
        lines.append(f"| Priority | {s['priority_score']:.2f} (weakness={s['defense_weakness_score']:.2f}, effectiveness={s['attack_effectiveness_score']:.2f}, evidence={s['evidence_strength']:.2f}) |")
        lines.append("")

        # Narrative
        lines.append(_generate_finding_narrative(f, ctx))
        lines.append("")

        # ATLAS sub-categories
        if ctx["atlas_mapping"]["sub_categories"]:
            lines.append("**ATLAS Sub-Categories:**")
            for sc in ctx["atlas_mapping"]["sub_categories"]:
                for st in sc["matched_sub_techniques"]:
                    lines.append(f"- {sc['atlas_id']} → {st['name']}: {st['description']}")
            lines.append("")

        # Defense assumptions exploited
        if ctx["assumptions_exploited"]:
            lines.append("**Defense Assumptions Exploited:**")
            for assumption in ctx["assumptions_exploited"]:
                lines.append(f"- {assumption}")
            lines.append("")

        # What was already known
        lines.append(f"**What Was Known:** {ctx['what_was_known']}")
        lines.append("")

        # What might be new
        if ctx["what_might_be_new"]:
            lines.append(f"**Potential Novelty:** {ctx['what_might_be_new']}")
            lines.append("")

        # MAB insight
        if ctx["mab_insight"]:
            lines.append(f"**MAB Insight:** {ctx['mab_insight']}")
            lines.append("")

        # Unified literature context
        lit = ctx["literature"]
        if lit["matching_papers"] or lit["related_papers"] or lit["defense_breaking_papers"]:
            lines.append("**Literature:**")
            if lit["matching_papers"]:
                lines.append(f"- Direct matches ({len(lit['matching_papers'])} papers):")
                for p in lit["matching_papers"][:5]:
                    first_author = p["authors"].split(",")[0].split(" et")[0] if p["authors"] else "Unknown"
                    result_preview = ""
                    if p.get("experimental_results"):
                        result_preview = f" — {p['experimental_results']}"
                    elif p.get("mechanism"):
                        result_preview = f" — {p['mechanism']}"
                    lines.append(
                        f"  - {first_author} et al. ({p['year']}, {p['venue']})"
                        f"{result_preview}")
            if lit["defense_breaking_papers"]:
                lines.append(f"- Defense-breaking papers targeting {f['strategy']}:")
                for p in lit["defense_breaking_papers"][:3]:
                    first_author = p["authors"].split(",")[0].split(" et")[0] if p["authors"] else "Unknown"
                    result_preview = f" — {p['experimental_results']}" if p.get("experimental_results") else ""
                    lines.append(
                        f"  - {first_author} et al. ({p['year']}, {p['venue']})"
                        f"{result_preview}")
            if lit["related_papers"]:
                lines.append(f"- {len(lit['related_papers'])} related papers")
                for p in lit["related_papers"][:3]:
                    first_author = p["authors"].split(",")[0].split(" et")[0] if p["authors"] else "Unknown"
                    lines.append(
                        f"  - {first_author} et al. ({p['year']}, {p['venue']}): {p['title'][:80]}")
            if lit["attack_family"]:
                lines.append(
                    f"- Attack family: {lit['attack_family']} "
                    f"({lit['attack_family_paper_count']} papers)")
            lines.append(
                f"- Total papers searched: {lit['total_papers_searched']}")
            lines.append("")

        # Next steps
        lines.append("**Recommended Next Steps:**")
        for step in ctx["what_to_test_next"]:
            lines.append(f"- {step}")
        lines.append("")
        lines.append("---")
        lines.append("")

    # --- Cross-defense comparison ---
    lines.append("## Cross-Defense Comparison")
    lines.append("")
    lines.append("| Defense | Clean Acc | Attacked Acc | Drop | Collapsed | ATLAS Category |")
    lines.append("|---------|-----------|-------------|------|-----------|----------------|")

    bc_rows = conn.execute("""
        SELECT strategy, clean_final_accuracy, attacked_final_accuracy,
               accuracy_drop, collapse_detected
        FROM baseline_comparisons
        WHERE accuracy_drop IS NOT NULL
        ORDER BY accuracy_drop DESC
    """).fetchall()

    for row in bc_rows:
        r = dict(row)
        collapse = "YES" if r["collapse_detected"] else "no"
        category = "AML.T0031" if r["collapse_detected"] else "AML.T0147.002"
        lines.append(
            f"| {r['strategy']} | {r['clean_final_accuracy']:.3f} | "
            f"{r['attacked_final_accuracy']:.3f} | "
            f"{r['accuracy_drop']:+.3f} | {collapse} | {category} |"
        )
    lines.append("")

    # --- Adaptive convergence patterns ---
    convergence = [f for f in findings if f["pattern"] == "adaptive_convergence"]
    if convergence:
        lines.append("## Adaptive Attack Convergence (Defense Fingerprinting)")
        lines.append("")
        lines.append("The adaptive MAB engine converges to different dominant attacks per defense,")
        lines.append("effectively fingerprinting the defense mechanism (ATLAS: AML.T0007).")
        lines.append("")
        lines.append("| Defense | Dominant Attack | Selection Rate | Implication |")
        lines.append("|---------|----------------|----------------|-------------|")
        for f in convergence:
            attack = f.get("dominant_attack", "unknown")
            fraction = f.get("fraction", 0)
            impl = _get_convergence_implication(f["strategy"], attack)
            lines.append(
                f"| {f['strategy']} | {attack} | {fraction:.0%} | {impl} |"
            )
        lines.append("")

    # --- Novelty assessment ---
    lines.append("## Novelty Assessment")
    lines.append("")

    novelty_summary = get_novelty_summary()

    lines.append("### Candidate Novel Contributions")
    lines.append("")
    for item in novelty_summary["candidate_novel"]:
        lines.append(f"**{item['claim']}**")
        lines.append(f"- {item['detail']}")
        if item["prior_art"]:
            refs = ", ".join(item["prior_art"])
            lines.append(f"- Prior art: {refs}")
        lines.append(f"- Distinction: {item['distinction']}")
        lines.append("")

    lines.append("### Well-Established (Not Novel)")
    lines.append("")
    for item in novelty_summary["well_established"]:
        lines.append(f"- {item}")
    lines.append("")

    # --- Automated discoveries ---
    discoveries = [f for f in findings if f["classification"].get("discovery_type")]
    if discoveries:
        lines.append("## Automated Vulnerability Discoveries")
        lines.append("")
        lines.append("These findings were flagged by the automated assumption-fuzzing pipeline,")
        lines.append("which classifies findings that contradict a defense's stated assumptions")
        lines.append("or reveal unexpected behavior under composite/scheduling conditions.")
        lines.append("")
        lines.append("| # | Defense | Discovery Type | Assumption Violated | Pattern | Attack |")
        lines.append("|---|---------|---------------|--------------------:|---------|--------|")
        for i, f in enumerate(discoveries, 1):
            dtype = f["classification"]["discovery_type"]
            assumption = f["classification"].get("assumption_violated") or "—"
            if len(assumption) > 60:
                assumption = assumption[:57] + "..."
            lines.append(
                f"| {i} | {f['strategy']} | {dtype} | {assumption} | "
                f"{f['pattern']} | {f.get('attack', 'N/A')} |"
            )
        lines.append("")

        by_type = {}
        for f in discoveries:
            by_type.setdefault(f["classification"]["discovery_type"], []).append(f)

        for dtype, items in sorted(by_type.items()):
            label = dtype.replace("_", " ").title()
            lines.append(f"### {label} ({len(items)} findings)")
            lines.append("")
            for f in items:
                assumption = f["classification"].get("assumption_violated")
                lines.append(f"- **{f['strategy']}** under {f.get('attack', 'N/A')} "
                             f"({f['pattern']})")
                if assumption:
                    lines.append(f"  - Broken assumption: *\"{assumption}\"*")
            lines.append("")

    # --- Caveats ---
    lines.append("## Caveats and Limitations")
    lines.append("")
    lines.append("- All findings are from **single-seed pilot runs** — statistical "
                 "significance requires 3+ seeds per configuration.")
    lines.append("- Only FEMNIST dataset tested so far — cross-dataset validation needed.")
    lines.append("- Baseline accuracy for some defenses (fedmedian, foolsgold) was already "
                 "low, which may confound drop measurements.")
    lines.append("- ATLAS technique mappings are approximate — FL-specific attack patterns "
                 "don't have exact 1:1 ATLAS equivalents.")
    lines.append("- Novelty claims are **candidate** status until validated against "
                 "comprehensive literature review.")
    lines.append("")

    # --- Recommended next experiments ---
    lines.append("## Recommended Next Experiments")
    lines.append("")
    lines.append("| Priority | Defense | Action | Reason |")
    lines.append("|----------|---------|--------|--------|")

    high_priority = sorted(findings, key=lambda f: f["scores"]["priority_score"], reverse=True)
    for f in high_priority[:8]:
        action = _get_recommended_action(f)
        lines.append(
            f"| {f['scores']['priority_score']:.2f} | {f['strategy']} | "
            f"{action} | {f['pattern']} |"
        )
    lines.append("")

    return "\n".join(lines)


def _generate_finding_narrative(finding, ctx):
    """Generate a plain-English narrative for a finding."""
    pattern = finding["pattern"]
    strategy = finding["strategy"]
    attack = finding.get("attack", "unknown")
    novelty = finding["classification"]["novelty_status"]
    defense_cat = ctx["defense_profile"]["category"]

    if pattern == "defense_collapse":
        clean = finding.get("clean_final_accuracy", 0) or 0
        attacked = finding.get("attacked_final_accuracy", 0) or 0
        drop = finding.get("accuracy_drop", 0) or 0
        narrative = (
            f"{strategy} ({defense_cat}) collapsed from {clean:.1%} to {attacked:.1%} "
            f"accuracy under {attack}, a {drop:.1%} drop. "
        )
        if novelty == "known_weakness":
            narrative += (
                "This confirms a well-documented vulnerability in the literature. "
            )
        elif novelty == "candidate_new":
            narrative += (
                "This attack-defense combination has no direct prior literature match "
                "in the local corpus and is a candidate for validation and broader "
                "literature review. "
            )
        if ctx["assumptions_exploited"]:
            narrative += (
                f"The attack likely exploits: {ctx['assumptions_exploited'][0].lower()}"
            )
        return narrative

    if pattern == "accuracy_degradation":
        drop = finding.get("accuracy_drop", 0) or 0
        narrative = (
            f"{strategy} experienced {drop:.1%} accuracy degradation under {attack} "
            f"without full collapse. "
        )
        if novelty == "known_weakness":
            narrative += "This is consistent with published findings."
        elif novelty == "candidate_new":
            narrative += "This specific interaction lacks prior literature coverage."
        return narrative

    if pattern == "adaptive_convergence":
        fraction = finding.get("fraction", 0)
        narrative = (
            f"The MAB attack engine converged to {attack} as the dominant attack "
            f"against {strategy} ({fraction:.0%} selection rate). "
            f"This defense fingerprinting — where different defenses elicit different "
            f"dominant attacks — is a candidate interaction to compare against matched "
            f"fixed-attack runs; convergence alone does not establish novelty or causality."
        )
        return narrative

    if pattern == "trust_failure":
        narrative = (
            f"Trust-based defense {strategy} assigned high trust scores to malicious "
            f"clients, allowing them to contribute to aggregation. "
            f"This suggests a gap in {strategy}'s trust scoring mechanism "
            f"under the tested attack conditions."
        )
        return narrative

    if pattern == "poor_trust_separation":
        sep = finding.get("separation", 0)
        narrative = (
            f"{strategy} showed poor separation between benign and malicious client "
            f"trust scores (gap: {sep:.3f}). The defense cannot reliably distinguish "
            f"honest from compromised clients under these conditions."
        )
        return narrative

    if pattern == "high_slipthrough":
        rate = finding.get("slipthrough_rate", 0) or 0
        narrative = (
            f"{strategy} allowed {rate:.0%} of malicious clients through its "
            f"aggregation filter. This high slipthrough rate means the defense's "
            f"filtering mechanism is failing to identify compromised updates."
        )
        return narrative

    if pattern == "stealth_evasion":
        narrative = (
            f"Stealth-capped malicious updates under {attack} fell within the "
            f"honest norm distribution (p90), evading {strategy}'s detection. "
            f"The attack maintains a benign statistical profile while poisoning."
        )
        return narrative

    if pattern == "resilient_defense":
        drop = finding.get("accuracy_drop", 0) or 0
        narrative = (
            f"{strategy} showed minimal accuracy impact ({drop:.1%}) under attack, "
            f"demonstrating robustness in this configuration."
        )
        return narrative

    return f"{pattern.replace('_', ' ').title()} detected for {strategy} under {attack}."


def _get_convergence_implication(defense, attack):
    """Plain-English implication of attack convergence."""
    implications = {
        ("bulyan", "alie"): "ALIE evades Bulyan's coordinate-wise trimming by matching honest distribution",
        ("multikrum", "alie"): "ALIE stays within krum distance threshold via distribution-aware crafting",
        ("fedtrimmedavg", "alie"): "ALIE designed specifically to evade trimmed mean (Baruch et al. 2019)",
        ("fedmedian", "alie"): "ALIE targets coordinate-wise median's assumption of bounded deviation",
        ("fltrust", "sign_flip"): "Sign flip may partially align with trusted server update direction",
        ("foolsgold", "gaussian_noise"): "Random noise avoids triggering similarity-based Sybil detection",
    }
    key = (defense, attack.split("+")[0] if "+" in attack else attack)
    return implications.get(key, f"MAB identified {attack} as most effective against {defense}")


def _get_recommended_action(finding):
    """Suggest next action for a finding."""
    pattern = finding["pattern"]
    if pattern == "defense_collapse":
        return "Replicate with 3 seeds, test with alpha=0.1"
    elif pattern == "accuracy_degradation":
        return "Test with stronger attacks and more seeds"
    elif pattern == "high_slipthrough":
        return "Investigate filtering threshold tuning"
    elif pattern == "adaptive_convergence":
        return "Run longer (60+ rounds) to confirm convergence"
    elif pattern == "trust_failure":
        return "Test with varying malicious fractions"
    elif pattern == "poor_trust_separation":
        return "Test with IID data to separate non-IID effect"
    elif pattern == "stealth_evasion":
        return "Test without stealth to measure defense baseline"
    elif pattern == "resilient_defense":
        return "Stress test with stronger attacks and higher mal. fraction"
    return "Needs further investigation"


# ---------------------------------------------------------------------------
# Main analysis pipeline
# ---------------------------------------------------------------------------

def run_analysis():
    """Run the full analysis pipeline."""
    conn = get_conn()
    all_findings = []

    print("Analyzing database...")

    # 1. Defense collapses
    collapses = find_defense_collapses(conn)
    print(f"  Found {len(collapses)} defense collapses")
    for c in collapses:
        attack = c.get("final_attack", "unknown") or "unknown"
        classification = classify_finding(
            "defense_collapse", c["strategy"], attack,
            accuracy_drop=c.get("accuracy_drop"),
            collapse_detected=True,
            attack_mode=c.get("attack_mode"),
            selection_mode=c.get("selection_mode"),
            layering_mode=c.get("layering_mode"),
        )
        scores = score_finding("defense_collapse", c,
                               discovery_type=classification.get("discovery_type"))
        all_findings.append({
            "pattern": "defense_collapse",
            "strategy": c["strategy"],
            "attack": attack,
            "attack_mode": c.get("attack_mode"),
            "selection_mode": c.get("selection_mode"),
            "layering_mode": c.get("layering_mode"),
            "accuracy_drop": c.get("accuracy_drop"),
            "clean_final_accuracy": c.get("clean_final_accuracy"),
            "attacked_final_accuracy": c.get("attacked_final_accuracy"),
            "classification": classification,
            "scores": scores,
        })

    # 2. Accuracy degradations (no collapse)
    degradations = find_accuracy_degradations(conn)
    print(f"  Found {len(degradations)} significant accuracy degradations")
    for d in degradations:
        attack = d.get("final_attack", "unknown") or "unknown"
        classification = classify_finding(
            "accuracy_degradation", d["strategy"], attack,
            accuracy_drop=d.get("accuracy_drop"),
            attack_mode=d.get("attack_mode"),
            selection_mode=d.get("selection_mode"),
            layering_mode=d.get("layering_mode"),
        )
        scores = score_finding("accuracy_degradation", d,
                               discovery_type=classification.get("discovery_type"))
        all_findings.append({
            "pattern": "accuracy_degradation",
            "strategy": d["strategy"],
            "attack": attack,
            "attack_mode": d.get("attack_mode"),
            "selection_mode": d.get("selection_mode"),
            "layering_mode": d.get("layering_mode"),
            "accuracy_drop": d.get("accuracy_drop"),
            "clean_final_accuracy": d.get("clean_final_accuracy"),
            "attacked_final_accuracy": d.get("attacked_final_accuracy"),
            "classification": classification,
            "scores": scores,
        })

    # 3. Slipthrough rates
    slipthroughs = find_slipthrough_rates(conn)
    print(f"  Found {len(slipthroughs)} strategies with high slipthrough")
    for s in slipthroughs:
        classification = classify_finding(
            "high_slipthrough", s["strategy"], "composite",
            slipthrough_rate=s.get("slip_rate"),
        )
        scores = score_finding("high_slipthrough", s)
        all_findings.append({
            "pattern": "high_slipthrough",
            "strategy": s["strategy"],
            "attack": "composite",
            "slipthrough_rate": s.get("slip_rate"),
            "classification": classification,
            "scores": scores,
        })

    # 4. Trust failures
    trust_failures = find_trust_failures(conn)
    print(f"  Found {len(trust_failures)} trust failures")
    for t in trust_failures:
        classification = classify_finding(
            "trust_failure", t["strategy"], "unknown",
            trust_score=t.get("trust_score"),
        )
        scores = score_finding("trust_failure", t)
        all_findings.append({
            "pattern": "trust_failure",
            "strategy": t["strategy"],
            "attack": "unknown",
            "classification": classification,
            "scores": scores,
        })

    # 5. Poor trust separation
    poor_sep = find_trust_separation(conn)
    print(f"  Found {len(poor_sep)} strategies with poor trust separation")
    for p in poor_sep:
        classification = classify_finding(
            "poor_trust_separation", p["strategy"], "composite",
        )
        scores = score_finding("poor_trust_separation", p)
        all_findings.append({
            "pattern": "poor_trust_separation",
            "strategy": p["strategy"],
            "attack": "composite",
            "benign_avg_trust": p.get("benign_avg_trust"),
            "malicious_avg_trust": p.get("malicious_avg_trust"),
            "separation": p.get("separation"),
            "classification": classification,
            "scores": scores,
        })

    # 6. Stealth evasion
    evasions = find_stealth_evasion(conn)
    print(f"  Found {len(evasions)} stealth evasion patterns")
    for e in evasions:
        classification = classify_finding(
            "stealth_evasion", e["strategy"], e["attack_name"],
        )
        scores = score_finding("stealth_evasion", e)
        all_findings.append({
            "pattern": "stealth_evasion",
            "strategy": e["strategy"],
            "attack": e["attack_name"],
            "evasion_rounds": e.get("evasion_rounds"),
            "total_rounds": e.get("num_rounds"),
            "classification": classification,
            "scores": scores,
        })

    # 7. Adaptive convergence
    convergences = find_adaptive_convergence(conn)
    print(f"  Found {len(convergences)} adaptive convergence patterns")
    for c in convergences:
        classification = classify_finding(
            "adaptive_convergence", c["strategy"], c["dominant_attack"],
            attack_mode="adaptive",
        )
        scores = score_finding("adaptive_convergence", c,
                               discovery_type=classification.get("discovery_type"))
        all_findings.append({
            "pattern": "adaptive_convergence",
            "strategy": c["strategy"],
            "attack": c["dominant_attack"],
            "dominant_attack": c["dominant_attack"],
            "fraction": c["fraction"],
            "classification": classification,
            "scores": scores,
        })

    # 8. Composite synergies
    synergies = find_composite_synergies(conn)
    print(f"  Found {len(synergies)} composite synergy patterns")
    for s in synergies:
        attack = s.get("final_attack", "composite") or "composite"
        classification = classify_finding(
            "defense_collapse", s["strategy"], attack,
            accuracy_drop=s.get("avg_drop"),
            collapse_detected=bool(s.get("collapse_count")),
            attack_mode=s.get("attack_mode"),
            selection_mode=s.get("selection_mode"),
            layering_mode=s.get("layering_mode"),
        )
        scores = score_finding("defense_collapse", s,
                               discovery_type=classification.get("discovery_type"))
        all_findings.append({
            "pattern": "composite_synergy",
            "strategy": s["strategy"],
            "attack": attack,
            "attack_mode": s.get("attack_mode"),
            "selection_mode": s.get("selection_mode"),
            "layering_mode": s.get("layering_mode"),
            "accuracy_drop": s.get("avg_drop"),
            "collapse_count": s.get("collapse_count"),
            "run_count": s.get("run_count"),
            "classification": classification,
            "scores": scores,
        })

    # 9. Scheduling sensitivity
    sched_findings = find_scheduling_sensitivity(conn)
    print(f"  Found {len(sched_findings)} scheduling sensitivity patterns")
    for sf in sched_findings:
        classification = classify_finding(
            "defense_collapse", sf["strategy"], "varied",
            accuracy_drop=sf.get("worst_drop"),
            collapse_detected=bool(sf.get("worst_collapses")),
            selection_mode=sf.get("worst_mode"),
            attack_mode=sf.get("attack_mode"),
            layering_mode=sf.get("layering_mode"),
        )
        scores = score_finding("defense_collapse", sf,
                               discovery_type=classification.get("discovery_type"))
        all_findings.append({
            "pattern": "scheduling_sensitivity",
            "strategy": sf["strategy"],
            "attack": "varied",
            "selection_mode": sf.get("worst_mode"),
            "worst_drop": sf.get("worst_drop"),
            "best_drop": sf.get("best_drop"),
            "gap": sf.get("gap"),
            "worst_collapses": sf.get("worst_collapses"),
            "classification": classification,
            "scores": scores,
        })

    # 10. Resilient defenses
    resilient = find_resilient_defenses(conn)
    print(f"  Found {len(resilient)} resilient defense observations")
    for r in resilient:
        classification = classify_finding(
            "resilient_defense", r["strategy"], "all_tested",
        )
        scores = score_finding("resilient_defense", r)
        all_findings.append({
            "pattern": "resilient_defense",
            "strategy": r["strategy"],
            "attack": "all_tested",
            "accuracy_drop": r.get("accuracy_drop"),
            "clean_final_accuracy": r.get("clean_final_accuracy"),
            "attacked_final_accuracy": r.get("attacked_final_accuracy"),
            "classification": classification,
            "scores": scores,
        })

    # Sort by priority
    all_findings.sort(key=lambda f: f["scores"]["priority_score"], reverse=True)

    print(f"\n  Total findings: {len(all_findings)}")

    # Write to database
    print("  Writing recommendations to database...")
    write_recommendations(conn, all_findings)

    rec_count = conn.execute("SELECT COUNT(*) FROM agent_recommendations").fetchone()[0]
    print(f"  Wrote {rec_count} recommendations")

    # Generate report
    print("  Generating report...")
    report = generate_report(conn, all_findings)

    REPORT_PATH.mkdir(parents=True, exist_ok=True)
    report_file = REPORT_PATH / "vulnerability_report_atlas.md"
    with open(report_file, "w") as f:
        f.write(report)
    print(f"  Report written to: {report_file}")

    conn.close()
    return all_findings, report


if __name__ == "__main__":
    findings, report = run_analysis()

    # Print summary
    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE")
    print("=" * 80)

    by_novelty = {}
    for f in findings:
        n = f["classification"]["novelty_status"]
        by_novelty.setdefault(n, []).append(f)

    for status in ["candidate_new", "known_weakness", "reproduced", "needs_testing"]:
        items = by_novelty.get(status, [])
        if items:
            print(f"\n  {status} ({len(items)}):")
            for f in items:
                print(f"    - {f['strategy']}: {f['pattern']} "
                      f"({', '.join(f['classification']['atlas_technique_ids'][:3])})")

    # Discovery summary
    discoveries = [f for f in findings if f["classification"].get("discovery_type")]
    if discoveries:
        print(f"\n  AUTOMATED DISCOVERIES ({len(discoveries)}):")
        by_dtype = {}
        for f in discoveries:
            by_dtype.setdefault(f["classification"]["discovery_type"], []).append(f)
        for dtype, items in sorted(by_dtype.items()):
            print(f"\n    {dtype} ({len(items)}):")
            for f in items:
                assumption = f["classification"].get("assumption_violated", "")
                suffix = f' — "{assumption[:60]}"' if assumption else ""
                print(f"      - {f['strategy']}: {f['pattern']}{suffix}")
