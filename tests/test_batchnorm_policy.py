"""H9: integer BatchNorm buffers. Robust flwr strategies aggregate float state only; the server keeps integer buffers."""

import os

import pytest

torch = pytest.importorskip("torch")
from flwr.app import ArrayRecord, Message, Metadata, MetricRecord, RecordDict  # noqa: E402
from flwr.serverapp.strategy import FedMedian  # noqa: E402

os.environ.setdefault("MPLCONFIGDIR", "/tmp")

from pytorchexample import server_app as sa  # noqa: E402
from pytorchexample.task import AttackEngine, _create_vision_model  # noqa: E402

COMMON = dict(fraction_train=1.0, min_train_nodes=1, min_available_nodes=1)


def _reply(i, sd, n=10):
    md = Metadata(run_id=1, message_id=f"m{i}", src_node_id=i, dst_node_id=0, reply_to_message_id="x", group_id="g",
                  created_at=0.0, ttl=60.0, message_type="train")
    return Message(metadata=md, content=RecordDict({"arrays": ArrayRecord(sd), "metrics": MetricRecord({"num-examples": n})}))


class TinyBN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(1, 2, 3)
        self.bn = torch.nn.BatchNorm2d(2)
        self.fc = torch.nn.Linear(2, 3)


def _replies(base, n=12):
    out = []
    for i in range(1, n + 1):
        sd = {k: (v.clone() + 0.01 * i if v.is_floating_point() else v.clone() + i) for k, v in base.items()}   # counters differ per client
        out.append(_reply(i, sd))
    return out


def _strategies():
    return {
        "median": sa.AttackFedMedian(**COMMON),
        "trimmed": sa.AttackFedTrimmedAvg(beta=0.2, **COMMON),
        "multikrum": sa.AttackMultiKrum(num_malicious_nodes=2, num_nodes_to_select=5, **COMMON),
        "krum": sa.AttackKrum(num_malicious_nodes=2, **COMMON),
        "bulyan": sa.AttackBulyan(num_malicious_nodes=2, **COMMON),
        "fedavg": sa.AttackFedAvg(**COMMON),
    }


@pytest.mark.parametrize("name", ["median", "trimmed", "multikrum", "krum", "bulyan", "fedavg"])
def test_every_strategy_runs_with_integer_buffers_and_keeps_the_server_counter(name, tmp_path):
    base = TinyBN().state_dict()
    assert any(not v.is_floating_point() for v in base.values())          # num_batches_tracked is int64
    s = _strategies()[name]
    s.set_attack_engine(AttackEngine(run_config={"artifact-dir": str(tmp_path), "attack-enabled": False}, num_rounds=2))
    s._last_finite_global_arrays = ArrayRecord(base)
    replies = _replies(base)
    arrays, _ = s.aggregate_train(1, replies)
    out = arrays.to_torch_state_dict()
    assert list(out) == list(base)                                           # same keys, same order
    if name != "fedavg":
        assert out["bn.num_batches_tracked"].item() == base["bn.num_batches_tracked"].item()   # server value kept
        assert out["bn.num_batches_tracked"].dtype == torch.int64
    # replies are given back untouched (still carry their integer buffers)
    assert "bn.num_batches_tracked" in replies[0].content["arrays"].to_torch_state_dict()


def test_float_part_equals_plain_flwr_on_float_only_replies(tmp_path):
    base = TinyBN().state_dict()
    s = _strategies()["median"]
    s.set_attack_engine(AttackEngine(run_config={"artifact-dir": str(tmp_path), "attack-enabled": False}, num_rounds=2))
    s._last_finite_global_arrays = ArrayRecord(base)
    got = s.aggregate_train(1, _replies(base))[0].to_torch_state_dict()
    float_base = {k: v for k, v in base.items() if v.is_floating_point()}
    expected, _ = FedMedian(**COMMON).aggregate_train(1, _replies(float_base))
    for k, v in expected.to_torch_state_dict().items():
        assert torch.allclose(got[k], v)


def test_all_float_models_are_not_touched_by_the_policy(tmp_path):
    base = _create_vision_model("simple-cnn", 1, 10).state_dict()
    assert all(v.is_floating_point() for v in base.values())
    assert not sa._state_has_non_float(ArrayRecord(base))


def test_real_resnet18_state_with_median(tmp_path):
    base = _create_vision_model("resnet18", 1, 10).state_dict()
    s = sa.AttackFedMedian(**COMMON)
    s.set_attack_engine(AttackEngine(run_config={"artifact-dir": str(tmp_path), "attack-enabled": False}, num_rounds=2))
    s._last_finite_global_arrays = ArrayRecord(base)
    arrays, _ = s.aggregate_train(1, _replies(base, n=5))      # raised TypeError before the policy
    assert arrays is not None and list(arrays.to_torch_state_dict()) == list(base)
