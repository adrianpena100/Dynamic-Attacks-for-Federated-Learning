"""FLTrust: the repo's 'framework' variant versus the opt-in faithful Cao et al. 2021 Algorithm 1 (audit H12)."""
import math
from pathlib import Path

import pytest
import torch
from flwr.app import ArrayRecord

from pytorchexample.server_app import AttackFLTrust
from test_trust_strategies import Reply, TinyModel, _attach_engine, _common_kwargs


def _strategy(variant, tmp_path):
    # One root sample x=[1,0], label 0. With zero weights p=[.5,.5], so grad W = [[-.5,0],[.5,0]] and one SGD step
    # with lr 0.1 gives the server update g0 = [[.05,0],[-.05,0]] (norm 0.05*sqrt(2)).
    loader = [{"x": torch.tensor([[1.0, 0.0]]), "label": torch.tensor([0])}]
    s = AttackFLTrust(root_dataloader=loader, model_factory=TinyModel, device=torch.device("cpu"), server_lr=0.1,
                      server_epochs=1, variant=variant, **_common_kwargs())
    _attach_engine(s, Path(tmp_path))
    s._last_finite_global_arrays = ArrayRecord({"fc.weight": torch.zeros(2, 2)})
    return s


def _replies():
    return [
        Reply(1, {"fc.weight": torch.tensor([[0.1, 0.0], [-0.1, 0.0]])}),      # cos +1 with g0
        Reply(2, {"fc.weight": torch.tensor([[-0.1, 0.0], [0.1, 0.0]])}),      # cos -1 -> trust 0
        Reply(3, {"fc.weight": torch.tensor([[0.2, 0.2], [-0.2, 0.0]])}),      # cos sqrt(2/3)
    ]


def test_faithful_matches_hand_computed_algorithm_1(tmp_path):
    s = _strategy("faithful", tmp_path)
    arrays, _ = s.aggregate_train(1, _replies())
    g0n = 0.05 * math.sqrt(2)
    ts1, ts3 = 1.0, math.sqrt(2.0 / 3.0)
    c1 = torch.tensor([[0.1, 0.0], [-0.1, 0.0]]) * (g0n / (0.1 * math.sqrt(2)))
    c3 = torch.tensor([[0.2, 0.2], [-0.2, 0.0]]) * (g0n / (0.2 * math.sqrt(3)))
    expected = (ts1 * c1 + ts3 * c3) / (ts1 + ts3)
    assert torch.allclose(arrays.to_torch_state_dict()["fc.weight"], expected, atol=1e-5)


def test_faithful_ignores_example_counts_and_logs_variant(tmp_path):
    s = _strategy("faithful", tmp_path)
    r = _replies()
    r[0].content["metrics"]["num-examples"] = 1000          # must not matter in the faithful variant
    a, _ = s.aggregate_train(1, r)
    b, _ = _strategy("faithful", tmp_path / "b").aggregate_train(1, _replies())
    assert torch.allclose(a.to_torch_state_dict()["fc.weight"], b.to_torch_state_dict()["fc.weight"])
    csv = (Path(tmp_path) / "summaries" / "trust_strategy_by_round.csv").read_text()
    assert "fltrust-faithful" in csv


def test_faithful_with_no_trusted_client_keeps_global_model(tmp_path):
    s = _strategy("faithful", tmp_path)
    arrays, _ = s.aggregate_train(1, [_replies()[1]])
    assert torch.equal(arrays.to_torch_state_dict()["fc.weight"], torch.zeros(2, 2))


def test_framework_variant_is_unchanged_and_differs(tmp_path):
    fw, _ = _strategy("framework", tmp_path).aggregate_train(1, _replies())
    fa, _ = _strategy("faithful", tmp_path / "f").aggregate_train(1, _replies())
    assert not torch.allclose(fw.to_torch_state_dict()["fc.weight"], fa.to_torch_state_dict()["fc.weight"], atol=1e-3)


def test_unknown_variant_raises(tmp_path):
    with pytest.raises(ValueError):
        _strategy("paper", tmp_path)
