"""H3/H4: selection defenses record what they REALLY selected (wrapped selection function), nothing is reconstructed."""

import csv
import os

import pytest

torch = pytest.importorskip("torch")
from flwr.app import ArrayRecord, Message, Metadata, MetricRecord, RecordDict  # noqa: E402
from flwr.serverapp.strategy import Bulyan, MultiKrum  # noqa: E402

os.environ.setdefault("MPLCONFIGDIR", "/tmp")

from pytorchexample import server_app as sa  # noqa: E402
from pytorchexample.task import AttackEngine  # noqa: E402


def _reply(node_id, vec, n=10):
    md = Metadata(run_id=1, message_id=f"m{node_id}", src_node_id=node_id, dst_node_id=0, reply_to_message_id="x",
                  group_id="g", created_at=0.0, ttl=60.0, message_type="train")
    content = RecordDict({"arrays": ArrayRecord({"w": torch.tensor(vec, dtype=torch.float32)}),
                          "metrics": MetricRecord({"num-examples": n})})
    return Message(metadata=md, content=content)


def _replies(n_honest=8, bad_ids=(101, 102)):
    honest = [_reply(i, [1.0 + 0.01 * i, 1.0]) for i in range(1, n_honest + 1)]
    bad = [_reply(b, [-9.0, -9.0 + 0.01 * k]) for k, b in enumerate(bad_ids)]
    return honest + bad


def _engine(tmp_path, malicious):
    e = AttackEngine(run_config={"artifact-dir": str(tmp_path), "attack-enabled": True, "attack-preset": "alie_only"}, num_rounds=3)
    e._round_plan[2] = {"malicious_client_ids": list(malicious)}
    e.recorder.records.append({"round": 2, "selected_client_ids": [r for r in range(1, 9)] + [101, 102]})
    return e


def _rows(tmp_path, name):
    return list(csv.DictReader((tmp_path / "summaries" / name).open()))


def _run(strategy, replies, engine, rnd=2):
    rec = sa._SelectionRecorder(strategy, replies)
    with rec:
        strategy.aggregate_train(rnd, replies)
    rec.flush(engine, rnd)
    return rec


def test_multikrum_records_its_real_selection_and_real_parameters(tmp_path):
    replies = _replies()
    s = MultiKrum(num_malicious_nodes=2, num_nodes_to_select=5, fraction_train=1.0, min_train_nodes=1, min_available_nodes=1)
    e = _engine(tmp_path, malicious=[101, 102])
    rec = _run(s, replies, e)
    row = _rows(tmp_path, "defense_selection_by_round.csv")[0]
    assert row["defense_strategy"] == "multikrum" and row["stage"] == "selection"
    assert int(row["num_selected_by_defense"]) == 5                  # the real m, not a default of 1
    assert int(row["num_candidates"]) == 10 and int(row["assumed_malicious_nodes"]) == 2
    assert int(row["num_to_select_configured"]) == 5 and int(row["num_rejected"]) == 5
    assert int(row["num_malicious_selected_by_defense"]) == 0        # the two far-away updates are not chosen
    chosen = {int(x) for x in row["selected_client_ids"].split(";")}
    assert chosen == set(rec.calls[0]["selected"]) and not chosen & {101, 102}
    filt = _rows(tmp_path, "defense_filter_by_round.csv")[0]
    assert int(filt["num_rejected"]) == 5 and {101, 102} <= {int(x) for x in filt["rejected_client_ids"].split(";")}


def test_krum_selects_exactly_one(tmp_path):
    from flwr.serverapp.strategy import Krum
    s = Krum(num_malicious_nodes=2, fraction_train=1.0, min_train_nodes=1, min_available_nodes=1)
    _run(s, _replies(), _engine(tmp_path, malicious=[101, 102]))
    row = _rows(tmp_path, "defense_selection_by_round.csv")[0]
    assert row["defense_strategy"] == "krum" and int(row["num_selected_by_defense"]) == 1


def test_bulyan_records_stage_one_selection_only(tmp_path):
    s = Bulyan(num_malicious_nodes=2, fraction_train=1.0, min_train_nodes=1, min_available_nodes=1)
    rec = _run(s, _replies(n_honest=10), _engine(tmp_path, malicious=[101, 102]))      # n = 12 >= 4f + 3 = 11
    row = _rows(tmp_path, "defense_selection_by_round.csv")[0]
    assert row["stage"] == "bulyan_stage1_selection"
    assert int(row["num_selected_by_defense"]) == 12 - 2 * 2         # theta = n - 2f = 8
    assert len(rec.calls) == 1


def test_wrapper_is_removed_after_the_call_and_does_not_change_the_result(tmp_path):
    import flwr.serverapp.strategy.multikrum as mk
    original = mk.select_multikrum
    s = MultiKrum(num_malicious_nodes=2, num_nodes_to_select=5, fraction_train=1.0, min_train_nodes=1, min_available_nodes=1)
    replies = _replies()
    plain, _ = s.aggregate_train(2, replies)
    with sa._SelectionRecorder(s, replies):
        recorded, _ = s.aggregate_train(2, replies)
    assert mk.select_multikrum is original
    assert torch.equal(plain.to_torch_state_dict()["w"], recorded.to_torch_state_dict()["w"])


def test_ground_truth_is_the_rounds_designated_set_not_an_ever_malicious_set(tmp_path):
    # Round 2: clients 1 and 2 are the designated malicious ones (cohort changed since round 1).
    replies = _replies(bad_ids=(101, 102))
    s = MultiKrum(num_malicious_nodes=2, num_nodes_to_select=5, fraction_train=1.0, min_train_nodes=1, min_available_nodes=1)
    e = _engine(tmp_path, malicious=[1, 2])
    _run(s, replies, e)
    row = _rows(tmp_path, "defense_selection_by_round.csv")[0]
    chosen = {int(x) for x in row["selected_client_ids"].split(";")}
    assert int(row["num_malicious_selected_by_defense"]) == len(chosen & {1, 2})
    assert row["malicious_ground_truth"] == "designated"


def test_no_placeholder_filter_rows_for_defenses_that_do_not_filter(tmp_path):
    # The mixin used to write rejected=[] / mode "none" for every defense. Now only a real decision creates a row.
    e = AttackEngine(run_config={"artifact-dir": str(tmp_path), "attack-enabled": False}, num_rounds=3)
    strategy = sa.AttackFedAvg(fraction_train=1.0, min_train_nodes=1, min_available_nodes=1)
    strategy.set_attack_engine(e)
    strategy._last_finite_global_arrays = ArrayRecord({"w": torch.zeros(2)})
    strategy.aggregate_train(1, _replies())
    assert _rows(tmp_path, "defense_filter_by_round.csv") == []


def test_clean_run_still_records_what_the_defense_rejected(tmp_path):
    # No attack configured: no recorder exists, but benign rejections are exactly what a clean baseline must show.
    e = AttackEngine(run_config={"artifact-dir": str(tmp_path), "attack-enabled": False}, num_rounds=3)
    s = MultiKrum(num_malicious_nodes=2, num_nodes_to_select=5, fraction_train=1.0, min_train_nodes=1, min_available_nodes=1)
    _run(s, _replies(), e)
    row = _rows(tmp_path, "defense_selection_by_round.csv")[0]
    assert int(row["num_selected_by_defense"]) == 5 and int(row["num_malicious_selected_by_defense"]) == 0
    assert row["malicious_ground_truth"] == "none (clean run)" and int(row["num_rejected"]) == 5


def test_bulyan_with_too_few_replies_leaves_a_visible_warning_not_a_silent_freeze(tmp_path):
    e = AttackEngine(run_config={"artifact-dir": str(tmp_path), "attack-enabled": False}, num_rounds=3)
    s = sa.AttackBulyan(num_malicious_nodes=2, fraction_train=1.0, min_train_nodes=1, min_available_nodes=1)
    s.set_attack_engine(e)
    s._last_finite_global_arrays = ArrayRecord({"w": torch.zeros(2)})
    arrays, _ = s.aggregate_train(1, _replies(n_honest=8))             # 10 replies < 11 required
    assert arrays is None
    warn = list(csv.DictReader((tmp_path / "summaries" / "runtime_warnings.csv").open()))
    assert warn[0]["kind"] == "aggregation_returned_no_model" and warn[0]["round"] == "1"


def test_clean_run_selection_log_has_client_numbers_and_ingests(tmp_path):
    """A clean run has no attack recorder; numbers must still be logged (partition id + 1) and big node ids must not break ingestion."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "db"))
    import ingest
    from pytorchexample.task import AttackEngine
    rc = {"attack-enabled": False, "artifact-dir": str(tmp_path), "num-total-clients": 4}
    eng = AttackEngine(run_config=rc, num_rounds=2)
    big = 11222456898830101407                       # > 2**63: a real Flower node id
    eng.set_node_partition_map({big: 2, 5: 0})
    eng.record_defense_decision(server_round=1, defense="multikrum", candidate_ids=[big, 5], selected_ids=[big],
                                stage="selection", assumed_malicious_nodes=1, num_to_select_configured=1)
    csv = (tmp_path / "summaries" / "defense_selection_by_round.csv").read_text().splitlines()[1].split(",")
    assert csv[6] == "3"                              # partition 2 -> client number 3
    assert ingest._read_csv(tmp_path / "summaries" / "defense_selection_by_round.csv")[0]["selected_client_numbers"] == "3"


def test_detection_row_written_from_real_decision(tmp_path):
    from pytorchexample.task import AttackEngine
    eng = AttackEngine(run_config={"attack-enabled": True, "attack-preset": "alie_only", "artifact-dir": str(tmp_path),
                                   "attack-malicious-fraction": 0.5, "num-total-clients": 4}, num_rounds=2)
    eng._round_plan[1] = {"malicious_client_ids": [10, 11]}
    eng.record_defense_decision(server_round=1, defense="multikrum", candidate_ids=[10, 11, 12, 13], selected_ids=[11, 12],
                                stage="selection", assumed_malicious_nodes=2, num_to_select_configured=2)
    lines = (tmp_path / "summaries" / "defense_detection_by_round.csv").read_text().splitlines()
    head, row = lines[0].split(","), lines[1].split(",")
    d = dict(zip(head, row))
    assert (d["tp"], d["fn"], d["fp"], d["tn"]) == ("1", "1", "1", "1")    # rejected {10,13}; malicious {10,11}
    assert d["ground_truth"] == "designated"


def test_weight_share_row_for_reweighting_defense(tmp_path):
    from pytorchexample.task import AttackEngine
    eng = AttackEngine(run_config={"attack-enabled": True, "attack-preset": "alie_only", "artifact-dir": str(tmp_path),
                                   "attack-malicious-fraction": 0.5, "num-total-clients": 4}, num_rounds=2)
    eng._round_plan[1] = {"malicious_client_ids": [3, 4]}
    eng.record_weight_share(server_round=1, defense="foolsgold", weights_by_client={1: .45, 2: .45, 3: .05, 4: .05})
    lines = (tmp_path / "summaries" / "defense_weight_share_by_round.csv").read_text().splitlines()
    d = dict(zip(lines[0].split(","), lines[1].split(",")))
    assert abs(float(d["malicious_weight_share"]) - 0.1) < 1e-9 and d["derived_tp"] == "2"
