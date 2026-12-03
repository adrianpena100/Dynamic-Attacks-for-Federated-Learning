"""Tests for db/kb_loader.py and db/compare.py using temporary databases and the real knowledge base."""

import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "db"))

import compare  # noqa: E402
import ingest  # noqa: E402
import kb_loader  # noqa: E402


def _conn(tmp_path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    return ingest._ensure_db(tmp_path / "c.sqlite")          # also syncs the knowledge base


def _sweep(conn, name):
    sid = f"sw_{name}"
    conn.execute("INSERT INTO sweeps (sweep_id, sweep_name, created_at) VALUES (?,?,'now')", (sid, name))
    return sid


def _run(conn, sweep, rid, baseline, acc, strategy, attack=None, label=None, seed=1, **over):
    cfg = dict(strategy=strategy, dataset="d", partitioner="dirichlet", dirichlet_alpha=0.5, seed=seed,
               num_clients=100, num_rounds=30, model_architecture="simple-cnn", local_epochs=1,
               learning_rate=0.05, batch_size=32, fraction_train=1.0, attack_mode=None if baseline else "weighted_random",
               selection_mode=None if baseline else "sticky")
    cfg.update(over)
    cols = ", ".join(cfg)
    conn.execute(f"INSERT INTO runs (run_id, sweep_id, label, is_baseline, attack_enabled, is_iid, {cols}) "
                 f"VALUES (?,?,?,?,?,0,{','.join('?' * len(cfg))})",
                 (rid, sweep, label or ("baseline-clean" if baseline else attack), int(baseline), int(not baseline), *cfg.values()))
    conn.execute("INSERT INTO round_metrics VALUES (?,?,?,?)", (rid, 30, "accuracy", acc))
    if attack:
        conn.execute("INSERT INTO attack_events (run_id, round, attack_name, attack_active) VALUES (?,?,?,1)", (rid, 1, attack))
        conn.execute("INSERT INTO attack_events (run_id, round, attack_name, attack_active) VALUES (?,?,?,1)", (rid, 2, attack))


def _pair(conn, effective):
    row = conn.execute(
        "SELECT v.attack, t.alias FROM kb_known_vulnerabilities v JOIN kb_terms t ON t.canonical=v.defense AND t.kind='defense' "
        "WHERE v.effective=? AND v.attack IN ('sign_flip','alie','gaussian_noise','mean_shift','label_flip','backdoor') "
        "AND t.alias IN ('krum','fedmedian','fedtrimmedavg','foolsgold','flram','mab-rfl','bulyan') LIMIT 1", (effective,)).fetchone()
    return row


def _status_for(tmp_path, strategy, attack, clean_acc, attacked_acc):
    tmp_path.mkdir(parents=True, exist_ok=True)
    conn = _conn(tmp_path)
    sid = _sweep(conn, "s1")
    _run(conn, sid, "b", True, clean_acc, strategy)
    _run(conn, sid, "a", False, attacked_acc, strategy, attack=attack, label="scn")
    ingest._compute_baseline_comparisons(conn)
    return compare.compare_sweep(conn, sid)[0]


def test_loader_fills_tables_and_is_repeatable(tmp_path):
    conn = _conn(tmp_path)
    first = {t: conn.execute(f"select count(*) from {t}").fetchone()[0] for t in ("kb_papers", "kb_known_vulnerabilities", "atlas_techniques")}
    kb_loader.sync_kb(conn)
    second = {t: conn.execute(f"select count(*) from {t}").fetchone()[0] for t in first}
    assert first == second and first["kb_papers"] == 205 and first["atlas_techniques"] == 11
    assert conn.execute("pragma foreign_key_check").fetchall() == []


def test_loader_never_touches_findings(tmp_path):
    conn = _conn(tmp_path)
    sid = _sweep(conn, "s1")
    conn.execute("INSERT INTO findings (finding_id, sweep_id, created_at, strategy, scenario, status) VALUES ('f',?,'now','x','y','no_baseline')", (sid,))
    kb_loader.sync_kb(conn)
    assert conn.execute("select count(*) from findings").fetchone()[0] == 1


def test_known_weakness_reproduced(tmp_path):
    attack, defense = _pair(_conn(tmp_path / "kb"), 1)
    f = _status_for(tmp_path, defense, attack, 0.9, 0.6)           # 30 pp drop
    assert f["status"] == "known_weakness_reproduced" and f["kb_vulns"] and f["atlas"]
    assert f["papers"]


def test_unexpected_robust_when_literature_says_weak_but_no_damage(tmp_path):
    attack, defense = _pair(_conn(tmp_path / "kb"), 1)
    assert _status_for(tmp_path, defense, attack, 0.9, 0.89)["status"] == "unexpected_robust"


def test_known_robust_and_unexpected_weakness(tmp_path):
    pair = _pair(_conn(tmp_path / "kb"), 0)
    if pair is None:
        return          # the knowledge base has no robust entry for these defenses
    attack, defense = pair
    assert _status_for(tmp_path / "a", defense, attack, 0.9, 0.89)["status"] == "known_robust_confirmed"
    assert _status_for(tmp_path / "b", defense, attack, 0.9, 0.5)["status"] == "unexpected_weakness"


def test_untested_pair_is_only_a_candidate(tmp_path):
    conn = _conn(tmp_path)
    covered = {(r[0], r[1]) for r in conn.execute("select attack, defense from kb_known_vulnerabilities")}
    attacks = [r[0] for r in conn.execute("select canonical from kb_terms where kind='attack' and alias in "
                                          "('sign_flip','alie','gaussian_noise','mean_shift','label_flip','backdoor')")]
    pick = next(((a, d) for a in attacks for d in ("fedmedian", "foolsgold", "flram", "krum", "fedtrimmedavg")
                 if (a, d) not in covered), None)
    if pick is None:
        return
    f = _status_for(tmp_path, pick[1], pick[0], 0.9, 0.6)
    assert f["status"] == "untested_pair_damaging"
    assert "Candidate" in f["status_text"] and "novel" not in f["status_text"].lower().replace("not evidence of novelty", "")


def test_custom_defense_gets_no_kb_coverage_not_novelty(tmp_path):
    f = _status_for(tmp_path, "my-custom-defense", "sign_flip", 0.9, 0.3)
    assert f["status"] == "no_kb_coverage"
    assert "not evidence of novelty" in f["status_text"]


def test_missing_baseline_is_reported(tmp_path):
    conn = _conn(tmp_path)
    sid = _sweep(conn, "s1")
    _run(conn, sid, "a", False, 0.5, "fedmedian", attack="alie", label="scn")
    ingest._compute_baseline_comparisons(conn)
    assert compare.compare_sweep(conn, sid)[0]["status"] == "no_baseline"


def test_caveats_for_single_short_small_runs_and_no_iid_control(tmp_path):
    f = _status_for(tmp_path, "fedmedian", "alie", 0.9, 0.6)
    text = " ".join(f["caveats"])
    assert "needs 3+" in text and "no IID control" in text


def test_only_one_comparison_per_attacked_run_even_with_two_identical_baselines(tmp_path):
    conn = _conn(tmp_path)
    s1, s2 = _sweep(conn, "s1"), _sweep(conn, "s2")
    _run(conn, s1, "b1", True, 0.9, "fedmedian")
    _run(conn, s1, "a1", False, 0.6, "fedmedian", attack="alie", label="scn")
    ingest._compute_baseline_comparisons(conn)
    _run(conn, s2, "b2", True, 0.9, "fedmedian")          # identical settings, another experiment
    ingest._compute_baseline_comparisons(conn)
    assert conn.execute("select count(*) from baseline_comparisons").fetchone()[0] == 1


def test_prior_results_use_only_comparable_settings(tmp_path):
    conn = _conn(tmp_path)
    old, new, other = _sweep(conn, "old"), _sweep(conn, "new"), _sweep(conn, "other")
    _run(conn, old, "b0", True, 0.9, "fedmedian"); _run(conn, old, "a0", False, 0.7, "fedmedian", attack="alie", label="scn")
    _run(conn, other, "b9", True, 0.9, "fedmedian", num_rounds=3, num_clients=10)
    _run(conn, other, "a9", False, 0.1, "fedmedian", attack="alie", label="scn", num_rounds=3, num_clients=10)
    _run(conn, new, "b1", True, 0.9, "fedmedian"); _run(conn, new, "a1", False, 0.6, "fedmedian", attack="alie", label="scn")
    ingest._compute_baseline_comparisons(conn)
    f = compare.compare_sweep(conn, new)[0]
    assert f["prior_runs"] == 1 and abs(f["prior_mean_drop_pp"] - 20.0) < 1e-6      # only the comparable one
    assert any(r["experiment"] == "other" for r in f["related_other_settings"])    # shown separately


def test_findings_are_stored_and_rewritten_not_duplicated(tmp_path):
    conn = _conn(tmp_path)
    sid = _sweep(conn, "s1")
    _run(conn, sid, "b", True, 0.9, "fedmedian"); _run(conn, sid, "a", False, 0.6, "fedmedian", attack="alie", label="scn")
    ingest._compute_baseline_comparisons(conn)
    compare.compare_sweep(conn, sid); compare.compare_sweep(conn, sid)
    assert conn.execute("select count(*) from findings").fetchone()[0] == 1
    row = conn.execute("select status, atlas_ids, caveats from findings").fetchone()
    assert json.loads(row[1]) and json.loads(row[2])


def test_single_seed_finding_is_labelled_preliminary_and_counts_matched_pairs(tmp_path):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "db"))
    import ingest, compare
    from test_db_ingest import _run
    conn = ingest._ensure_db(tmp_path / "c.sqlite")
    conn.execute("INSERT INTO sweeps (sweep_id, sweep_name, created_at) VALUES ('s','s','t')")
    _run(conn, "b1", 1, 0.9, seed=1, label="BASELINE_clean"); _run(conn, "a1", 0, 0.4, seed=1, label="FIXED_ALIE", attack_mode="weighted_random")
    _run(conn, "a2", 0, 0.4, seed=2, label="FIXED_ALIE", attack_mode="weighted_random")      # no baseline for seed 2
    conn.execute("UPDATE runs SET sweep_id='s'")
    ingest._compute_baseline_comparisons(conn)
    f = compare.compare_sweep(conn, "s", write=False)[0]
    assert f["n_seeds"] == 1                                   # seed 2 has no matched baseline, so it is not counted
    assert f["evidence_level"].startswith("preliminary") and f["status_text"].startswith("Preliminary")
    assert any("no recorded effective configuration" in c for c in f["caveats"])
