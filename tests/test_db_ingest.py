"""Tests for db/ingest.py: strict baseline matching and experiment-folder ingestion.
Everything uses a temporary database (never db/dynamic_fl.sqlite)."""

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "db"))

import ingest  # noqa: E402


def _db(tmp_path):
    return ingest._ensure_db(tmp_path / "t.sqlite")


def _run(conn, rid, is_baseline, acc, **over):
    cfg = dict(strategy="fedmedian", dataset="d", partitioner="dirichlet", dirichlet_alpha=0.5, seed=1,
               num_clients=10, num_rounds=3, model_architecture="simple-cnn", local_epochs=1,
               learning_rate=0.05, batch_size=32, fraction_train=1.0)
    cfg.update(over)
    cols = ", ".join(cfg)
    conn.execute(f"INSERT INTO runs (run_id, is_baseline, attack_enabled, is_iid, {cols}) "
                 f"VALUES (?,?,?,0,{','.join('?' * len(cfg))})", (rid, is_baseline, 1 - is_baseline, *cfg.values()))
    conn.execute("INSERT INTO round_metrics VALUES (?,?,?,?)", (rid, 3, "accuracy", acc))


def test_matching_baseline_pairs(tmp_path):
    conn = _db(tmp_path)
    _run(conn, "b", 1, 0.9); _run(conn, "a", 0, 0.7)
    assert ingest._compute_baseline_comparisons(conn) == 1
    drop = conn.execute("select accuracy_drop from baseline_comparisons").fetchone()[0]
    assert abs(drop - 0.2) < 1e-9


def test_different_rounds_clients_model_or_lr_do_not_pair(tmp_path):
    conn = _db(tmp_path)
    _run(conn, "b", 1, 0.9)
    _run(conn, "a_rounds", 0, 0.5, num_rounds=30)
    _run(conn, "a_clients", 0, 0.5, num_clients=100)
    _run(conn, "a_model", 0, 0.5, model_architecture="resnet18")
    _run(conn, "a_lr", 0, 0.5, learning_rate=0.1)
    _run(conn, "a_part", 0, 0.5, partitioner="iid")
    assert ingest._compute_baseline_comparisons(conn) == 0


def test_missing_fields_still_pair_when_both_missing(tmp_path):
    conn = _db(tmp_path)
    _run(conn, "b", 1, 0.9, fraction_train=None, batch_size=None)
    _run(conn, "a", 0, 0.6, fraction_train=None, batch_size=None)
    # NULL vs NULL is a match for older rows; the key tuple compares None == None in Python.
    assert ingest._compute_baseline_comparisons(conn) == 1


def test_db_path_can_be_overridden_by_environment(tmp_path):
    import importlib, os
    os.environ["DYNAMIC_FL_DB"] = str(tmp_path / "other.sqlite")
    try:
        mod = importlib.reload(ingest)
        assert mod.DB_PATH == tmp_path / "other.sqlite"
    finally:
        del os.environ["DYNAMIC_FL_DB"]
        importlib.reload(ingest)


def _fake_run_dir(root: Path, name: str, attacked: bool) -> Path:
    d = root / name
    (d / "metrics").mkdir(parents=True)
    (d / "summaries").mkdir()
    (d / "meta.json").write_text(json.dumps({
        "strategy": "fedmedian", "dataset": "ylecun/mnist", "timestamp": "t",
        "resolved_config_for_naming": {"strategy": "fedmedian", "dataset": "ylecun/mnist",
                                       "partitioner": "dirichlet", "dirichlet-alpha": 0.5, "num-server-rounds": 2,
                                       "num-total-clients": 10, "model": "simple-cnn", "attack-seed": 1,
                                       "attack-mode": "weighted_random" if attacked else ""}}))
    (d / "metrics" / "evaluate_server__accuracy.csv").write_text("round,value\n1,0.5\n2,0.8\n" if not attacked else "round,value\n1,0.4\n2,0.6\n")
    if attacked:
        (d / "summaries" / "attack_timeline.csv").write_text(
            "round,attack_name,intensity,malicious_fraction_used,attack_active,num_selected_clients,num_malicious\n"
            "1,sign_flip,1.0,0.3,1,10,3\n2,sign_flip,1.0,0.3,1,10,3\n")
    return d


def test_ingest_experiment_adds_runs_once_and_pairs_baseline(tmp_path):
    exp = tmp_path / "exp__1"
    exp.mkdir()
    _fake_run_dir(exp, "baseline-clean__fedmedian__s1__x", False)
    _fake_run_dir(exp, "fixed-sign-flip__fedmedian__s1__x", True)
    (exp / "experiment.toml").write_text("[defense]\nname='fedmedian'\n")
    with (exp / "runs.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", "kind", "attack", "strategy", "seed", "combo_key", "status", "folder", "seconds"])
        w.writerow(["baseline-clean__fedmedian__s1", "baseline", "none", "fedmedian", 1, "k", "ok", "baseline-clean__fedmedian__s1__x", 1])
        w.writerow(["fixed-sign-flip__fedmedian__s1", "attacked", "fixed-sign-flip", "fedmedian", 1, "k", "ok", "fixed-sign-flip__fedmedian__s1__x", 1])
        w.writerow(["failed-one", "attacked", "fixed-alie", "fedmedian", 1, "k", "failed: boom", "", 1])
    db = tmp_path / "e.sqlite"
    first = ingest.ingest_experiment(exp, db)
    assert len(first) == 2                       # the failed run is not ingested
    assert ingest.ingest_experiment(exp, db) == []   # second time adds nothing
    import sqlite3
    c = sqlite3.connect(db)
    assert c.execute("select count(*) from sweeps").fetchone()[0] == 1   # sweep row reused, not duplicated
    assert c.execute("select is_baseline from runs where label like 'baseline%'").fetchone()[0] == 1
    assert c.execute("select is_baseline from runs where label like 'fixed%'").fetchone()[0] == 0
    drop = c.execute("select accuracy_drop from baseline_comparisons").fetchone()[0]
    assert abs(drop - 0.2) < 1e-6


def test_query_tools_honor_dynamic_fl_db(tmp_path, monkeypatch):
    """analyze / queries / query_run must read the database named by DYNAMIC_FL_DB, not the default one."""
    import importlib
    monkeypatch.setenv("DYNAMIC_FL_DB", str(tmp_path / "other.sqlite"))
    monkeypatch.syspath_prepend(str(ROOT / "db"))
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    for name in ("analyze", "queries", "query_run"):
        mod = importlib.reload(importlib.import_module(name))
        assert Path(mod.DB_PATH) == tmp_path / "other.sqlite", name
