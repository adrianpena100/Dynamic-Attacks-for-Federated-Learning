"""DB ingestion repair (audit): client metrics, honest status, NULL sentinels, computed replication, new artifact tables.
Scratch databases only."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "db"))

import ingest  # noqa: E402
from test_db_ingest import _db, _fake_run_dir, _run  # noqa: E402

BIG = "11222456898830101407"          # a real Flower node id: does not fit a signed 64-bit INTEGER


def _ingest(conn, d):
    conn.execute("INSERT OR IGNORE INTO sweeps (sweep_id, sweep_name, created_at) VALUES ('s','s','t')")
    return ingest._ingest_one_run(conn, d, "s", {"label": d.name, "seed": 1})


def test_client_metrics_come_from_json_through_the_identity_map(tmp_path):
    d = _fake_run_dir(tmp_path, "r", attacked=False)
    (d / "summaries" / "client_identity_map.csv").write_text(f"node_id,partition_id,client_number\n{BIG},2,3\n55,0,1\n")
    (d / "metrics" / "per_client_metrics.json").write_text(json.dumps({
        "evaluate_client": {BIG: {"eval_acc": [[1, 0.5], [2, 0.6]]}, "999": {"eval_acc": [[1, 0.1]]}},
        "train_client": {"2": {"train_loss": [[1, 1.5]]}}}))
    conn = _db(tmp_path); rid = _ingest(conn, d)
    rows = set(conn.execute("SELECT round, client_id, metric_name, metric_value FROM client_metrics WHERE run_id=?", (rid,)))
    assert rows == {(1, 3, "evaluate_client.eval_acc", 0.5), (2, 3, "evaluate_client.eval_acc", 0.6),
                    (1, 3, "train_client.train_loss", 1.5)}            # unknown node 999 is skipped, not guessed


def test_legacy_run_without_identity_map_does_not_guess_train_client_ids(tmp_path):
    d = _fake_run_dir(tmp_path, "r", attacked=False)
    (d / "metrics" / "per_client_metrics.json").write_text(json.dumps({"train_client": {"2": {"train_loss": [[1, 1.5]]}}}))
    conn = _db(tmp_path); rid = _ingest(conn, d)
    assert conn.execute("SELECT COUNT(*) FROM client_metrics WHERE run_id=?", (rid,)).fetchone()[0] == 0


def test_status_is_derived_from_artifacts(tmp_path):
    conn = _db(tmp_path)
    full = _fake_run_dir(tmp_path, "full", attacked=False)
    empty = _fake_run_dir(tmp_path, "empty", attacked=False)
    (empty / "metrics" / "evaluate_server__accuracy.csv").unlink()
    part = _fake_run_dir(tmp_path, "part", attacked=False)
    (part / "metrics" / "evaluate_server__accuracy.csv").write_text("round,value\n1,0.5\n")
    for d in (full, empty, part):
        _ingest(conn, d)
    st = {Path(f).name: v for f, v in conn.execute("SELECT run_folder, status FROM runs")}
    assert st == {"full": "completed", "empty": "empty", "part": "partial"}
    reason = conn.execute("SELECT status_reason FROM runs WHERE status='empty'").fetchone()[0]
    assert "no server metrics" in reason


def test_empty_and_partial_runs_are_not_paired_with_baselines(tmp_path):
    conn = _db(tmp_path)
    _run(conn, "b", 1, 0.9); _run(conn, "a", 0, 0.7)
    conn.execute("UPDATE runs SET status='empty' WHERE run_id='a'")
    assert ingest._compute_baseline_comparisons(conn) == 0


def test_sentinels_are_stored_as_null(tmp_path):
    d = _fake_run_dir(tmp_path, "r", attacked=True)
    meta = json.loads((d / "meta.json").read_text())
    meta["resolved_config_for_naming"].update({"attack-window-end-round": -1, "attack-churn-fraction": -1.0,
                                               "attack-malicious-fraction": 0.3})
    (d / "meta.json").write_text(json.dumps(meta))
    conn = _db(tmp_path); rid = _ingest(conn, d)
    end, churn, frac = conn.execute(
        "SELECT attack_window_end, churn_fraction, malicious_fraction FROM runs WHERE run_id=?", (rid,)).fetchone()
    assert end is None and churn is None and frac == 0.3


def test_replication_counts_are_computed_from_matched_pairs(tmp_path):
    conn = _db(tmp_path)
    for s in (1, 2, 3):
        _run(conn, f"b{s}", 1, 0.9, seed=s); _run(conn, f"a{s}", 0, 0.5, seed=s)
    assert ingest._compute_baseline_comparisons(conn) == 3
    rows = conn.execute("SELECT num_seeds, is_replicated, is_preliminary FROM baseline_comparisons").fetchall()
    assert set(rows) == {(3, 1, 0)}


def test_single_seed_pair_is_preliminary(tmp_path):
    conn = _db(tmp_path)
    _run(conn, "b", 1, 0.9); _run(conn, "a", 0, 0.5)
    ingest._compute_baseline_comparisons(conn)
    assert conn.execute("SELECT num_seeds, is_replicated, is_preliminary FROM baseline_comparisons").fetchone() == (1, 0, 1)


def test_different_defense_assumption_is_not_paired(tmp_path):
    conn = _db(tmp_path)
    _run(conn, "b", 1, 0.9, strategy="multikrum"); _run(conn, "a", 0, 0.5, strategy="multikrum")
    for rid, n in (("b", 0), ("a", 3)):
        conn.execute("INSERT INTO run_provenance (run_id, defense_assumed_malicious) VALUES (?,?)", (rid, n))
    assert ingest._compute_baseline_comparisons(conn) == 0
    conn.execute("UPDATE run_provenance SET defense_assumed_malicious=3")
    assert ingest._compute_baseline_comparisons(conn) == 1


def test_new_artifact_files_are_ingested_and_reingest_is_idempotent(tmp_path):
    d = _fake_run_dir(tmp_path, "r", attacked=False)
    s = d / "summaries"
    s.joinpath("client_identity_map.csv").write_text(f"node_id,partition_id,client_number\n{BIG},0,1\n")
    s.joinpath("round_execution.csv").write_text(
        "round,num_clients_total,num_selected,num_replies_ok,num_replies_error,designated_malicious,participating_malicious,"
        "scheduled,executed,failed,executed_update,executed_data,designated_malicious_ids,executed_ids,failed_ids,skipped_reasons\n"
        "1,10,10,9,1,3,3,3,2,1,2,0,,,,\n")
    s.joinpath("runtime_warnings.csv").write_text("round,kind,message\n1,rollback,model was rolled back\n")
    s.joinpath("defense_detection_by_round.csv").write_text(
        "round,defense,stage,ground_truth,tp,fp,tn,fn,precision,recall,false_positive_rate,f1,malicious_candidates,honest_candidates\n"
        "1,multikrum,selection,designated,1,2,5,2,0.3333,0.3333,0.2857,,3,7\n")
    s.joinpath("confusion_matrix.csv").write_text("round,true_class,pred_class,count\n1,0,0,5\n1,0,1,2\n")
    s.joinpath("effective_config.json").write_text(json.dumps({
        "resolved": {"defense_assumed_malicious_nodes": 3, "actual_malicious_nodes_per_round": 0,
                     "defense_assumed_malicious_source": "defense-assumed-malicious-fraction",
                     "trust": {"strength": 1.0, "min_weight": 0.0, "warmup_rounds": 0},
                     "evaluation": {"eval_protocol": "heldout-writers-v1", "eval_overlaps_client_training_data": False}},
        "protocols": {"backdoor_asr": 2}, "environment": {"git": {"commit": "abc", "dirty": True}}}))
    conn = _db(tmp_path); rid = _ingest(conn, d)
    q = lambda sql: conn.execute(sql, (rid,)).fetchall()
    assert q("SELECT node_id FROM client_identity WHERE run_id=?") == [(BIG,)]
    assert q("SELECT replies_ok, replies_error, executed, failed FROM round_execution WHERE run_id=?") == [(9, 1, 2, 1)]
    assert q("SELECT kind FROM runtime_warnings WHERE run_id=?") == [("rollback",)]
    assert q("SELECT tp, fn, f1 FROM defense_detection WHERE run_id=?") == [(1, 2, None)]       # empty f1 -> NULL, not 0
    assert q("SELECT SUM(count) FROM confusion_matrix WHERE run_id=?") == [(7,)]
    assert q("SELECT eval_protocol, backdoor_asr_protocol, defense_assumed_malicious, git_dirty FROM run_provenance WHERE run_id=?") \
        == [("heldout-writers-v1", 2, 3, 1)]
    assert ingest._ingest_one_run(conn, d, "s", {"label": "r", "seed": 1}) is None          # already ingested
    assert conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 1
    assert conn.execute("PRAGMA foreign_key_check").fetchall() == []


def test_existing_database_gets_new_tables_and_column(tmp_path):
    import sqlite3
    db = tmp_path / "old.sqlite"
    conn = sqlite3.connect(db)
    conn.executescript((ROOT / "db" / "schema.sql").read_text().split("-- ADDITIVE BLOCK")[0].rsplit("\n", 1)[0])
    conn.execute("ALTER TABLE runs DROP COLUMN status_reason")
    conn.commit(); conn.close()
    conn = ingest._ensure_db(db)
    assert conn.execute("SELECT COUNT(*) FROM run_provenance").fetchone()[0] == 0
    conn.execute("SELECT status_reason FROM runs LIMIT 0")


def test_assumption_is_ignored_for_defenses_that_do_not_use_it(tmp_path):
    conn = _db(tmp_path)
    _run(conn, "b", 1, 0.9); _run(conn, "a", 0, 0.5)          # fedmedian
    for rid, n in (("b", 0), ("a", 3)):
        conn.execute("INSERT INTO run_provenance (run_id, defense_assumed_malicious) VALUES (?,?)", (rid, n))
    assert ingest._compute_baseline_comparisons(conn) == 1


def test_round_execution_old_csv_without_layer_columns_still_ingests(tmp_path):
    """Artifacts written before per-layer columns existed must ingest with NULL layer fields."""
    import sqlite3
    from pathlib import Path
    schema = (Path(__file__).resolve().parents[1] / "db" / "schema.sql").read_text()
    conn = sqlite3.connect(":memory:")
    conn.executescript(schema)
    cols = [r[1] for r in conn.execute("PRAGMA table_info(round_execution)")]
    assert {"layers_scheduled", "update_layers_applied", "update_layers_overwritten", "executed_label_flip", "executed_backdoor"} <= set(cols)


def test_corrupt_rows_are_skipped_and_reported(tmp_path):
    import db.ingest as ing
    f = tmp_path / "round_execution.csv"
    f.write_text("round,executed\n1,2\n2\nx,3\n4,5,6\n5,7\n")
    del ing.CORRUPT_ROWS[:]
    rows = ing._read_csv(f)
    assert [r["round"] for r in rows] == ["1", "5"]
    assert len(ing.CORRUPT_ROWS) == 3
    assert {why.split(" ")[0] for _, _, why in ing.CORRUPT_ROWS} >= {"fewer", "round", "more"}
