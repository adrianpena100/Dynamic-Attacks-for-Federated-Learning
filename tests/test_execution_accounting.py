"""H6: scheduled vs executed vs failed. A scheduled attack is not an executed attack."""

import csv
import json

import pytest

torch = pytest.importorskip("torch")
from flwr.app import ArrayRecord, Error, Message, Metadata, MetricRecord, RecordDict  # noqa: E402

from pytorchexample.task import AttackEngine  # noqa: E402


def _md(i):
    return Metadata(run_id=1, message_id=f"m{i}", src_node_id=i, dst_node_id=0, reply_to_message_id="x", group_id="g",
                    created_at=0.0, ttl=60.0, message_type="train")


def _ok(i, vec, poisoned=0):
    content = RecordDict({"arrays": ArrayRecord({"w": torch.tensor(vec)}),
                          "metrics": MetricRecord({"num-examples": 10, "poison_examples_seen": 10, "poisoned_examples": poisoned})})
    return Message(metadata=_md(i), content=content)


def _err(i):
    return Message(metadata=_md(i), error=Error(code=1, reason="CUDA out of memory"))


def _engine(tmp_path, preset, with_state=True):
    e = AttackEngine(run_config={"artifact-dir": str(tmp_path), "attack-enabled": True, "attack-preset": preset,
                                 "attack-malicious-fraction": 0.3, "attack-selection-mode": "sticky", "attack-seed": 5,
                                 "num-total-clients": 10}, num_rounds=3)
    if with_state:
        e.set_current_global_arrays(ArrayRecord({"w": torch.zeros(2)}))
    return e


def _round(e, replies, nodes=tuple(range(1, 11))):
    plan = e.plan_round(server_round=1, selected_client_ids=list(nodes))
    e.maybe_inject_attacks(server_round=1, selected_client_ids=list(nodes), replies=replies)
    return plan


def _exec_row(tmp_path):
    return list(csv.DictReader((tmp_path / "summaries" / "round_execution.csv").open()))[0]


def test_healthy_round_executes_every_designated_update_attack(tmp_path):
    e = _engine(tmp_path, "sign_flip_only")
    replies = [_ok(i, [1.0, 1.0]) for i in range(1, 11)]
    plan = _round(e, replies)
    row = _exec_row(tmp_path)
    assert len(plan["malicious_client_ids"]) == 3
    assert (row["designated_malicious"], row["executed"], row["failed"], row["executed_update"]) == ("3", "3", "0", "3")
    assert row["num_replies_ok"] == "10" and row["num_replies_error"] == "0"
    flipped = [r for r in replies if r.content["arrays"].to_torch_state_dict()["w"][0].item() < 0]
    assert len(flipped) == 3


def test_failed_malicious_reply_is_not_counted_as_executed(tmp_path):
    e = _engine(tmp_path, "sign_flip_only")
    plan = e.plan_round(server_round=1, selected_client_ids=list(range(1, 11)))
    bad = plan["malicious_client_ids"][0]
    replies = [_err(i) if i == bad else _ok(i, [1.0, 1.0]) for i in range(1, 11)]
    e.maybe_inject_attacks(server_round=1, selected_client_ids=list(range(1, 11)), replies=replies)
    row = _exec_row(tmp_path)
    assert row["round_status"] == "partial"
    assert row["designated_malicious"] == "3" and row["executed"] == "2" and row["failed"] == "1"
    assert row["failed_ids"] == str(bad) and row["num_replies_error"] == "1"
    summ = e.recorder.execution_summary()
    assert summ["executed_fraction_of_designated"] == pytest.approx(2 / 3) and summ["valid_for_attack_claims"] is False


def test_data_attack_counts_as_executed_only_with_client_reported_poisoning(tmp_path):
    e = _engine(tmp_path, "label_only")
    plan = e.plan_round(server_round=1, selected_client_ids=list(range(1, 11)))
    mal = plan["malicious_client_ids"]
    replies = [_ok(i, [1.0, 1.0], poisoned=(4 if (i in mal and i != mal[0]) else 0)) for i in range(1, 11)]   # mal[0] reports 0
    e.maybe_inject_attacks(server_round=1, selected_client_ids=list(range(1, 11)), replies=replies)
    row = _exec_row(tmp_path)
    assert row["scheduled"] == "3" and row["executed"] == "2" and row["executed_data"] == "2"


def test_missing_global_state_is_a_recorded_reason_not_a_silent_skip(tmp_path):
    e = _engine(tmp_path, "sign_flip_only", with_state=False)
    _round(e, [_ok(i, [1.0, 1.0]) for i in range(1, 11)])
    row = _exec_row(tmp_path)
    assert row["scheduled"] == "3" and row["executed"] == "0"
    assert "no_global_state_available" in row["skipped_reasons"]


def test_summary_json_contains_the_execution_summary_and_a_clean_run_is_valid(tmp_path):
    e = _engine(tmp_path, "sign_flip_only")
    _round(e, [_ok(i, [1.0, 1.0]) for i in range(1, 11)])
    s = e.recorder.execution_summary()
    assert s["executed_fraction_of_designated"] == 1.0 and s["client_reply_failure_rate"] == 0.0 and s["valid_for_attack_claims"]
    json.dumps(s)                                                  # serialisable


def test_stacked_attack_records_each_component(tmp_path):
    """Stacked/layered attacks must name their components, not only a combined label."""
    e = AttackEngine(run_config={"artifact-dir": str(tmp_path), "attack-enabled": True, "attack-preset": "alie_only",
                                 "attack-malicious-fraction": 0.3, "attack-selection-mode": "sticky", "attack-seed": 5,
                                 "num-total-clients": 10, "attack-mode": "phase"}, num_rounds=3)
    e.set_current_global_arrays(ArrayRecord({"w": torch.zeros(2)}))
    replies = [_ok(i, [1.0, 1.0]) for i in range(1, 11)]
    _round(e, replies)
    row = _exec_row(tmp_path)
    for col in ("layers_scheduled", "update_layers_applied", "update_layers_overwritten", "executed_label_flip", "executed_backdoor"):
        assert col in row


def test_overwritten_layers_helper():
    from pytorchexample.task import _overwritten_update_layers
    assert _overwritten_update_layers(["gaussian_noise", "alie"]) == ["gaussian_noise"]
    assert _overwritten_update_layers(["alie", "gaussian_noise"]) == []
    assert _overwritten_update_layers(["sign_flip"]) == []


def test_execution_csv_uses_logical_client_numbers(tmp_path):
    """ids in round_execution.csv must be client numbers (partition id + 1), not 64-bit Flower node ids."""
    big = {1: 7184509613682493349, 2: 14576232088239814637, 3: 5}
    e = _engine(tmp_path, "sign_flip_only")
    e.recorder.node_to_partition = {n: p for p, n in enumerate(sorted(big.values()))}
    nodes = list(big.values()) + list(range(100, 107))
    e.recorder.node_to_partition.update({n: i + 3 for i, n in enumerate(range(100, 107))})
    e._node_to_partition = dict(e.recorder.node_to_partition)
    replies = [_ok(n, [1.0, 1.0]) for n in nodes]
    plan = e.plan_round(server_round=1, selected_client_ids=nodes)
    e.maybe_inject_attacks(server_round=1, selected_client_ids=nodes, replies=replies)
    row = _exec_row(tmp_path)
    ids = [int(v) for v in row["designated_malicious_ids"].split(";")]
    assert all(1 <= v <= 10 for v in ids) and len(ids) == 3
