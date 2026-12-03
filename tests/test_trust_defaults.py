"""H2: shared trust defaults, their precedence, the order of operations, and telemetry from the real aggregation.

Every expected number below is worked out by hand in the comment next to it.
"""

import csv
import math
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
tomli = pytest.importorskip("tomli")
from flwr.app import ArrayRecord  # noqa: E402

os.environ.setdefault("MPLCONFIGDIR", "/tmp")

from pytorchexample import server_app as sa  # noqa: E402
from pytorchexample import trust_config as tc  # noqa: E402
from pytorchexample.task import AttackEngine  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _bd(raw, strength, floor, warm, rnd, ids=None):
    ids = ids or list(raw)
    return sa._trust_breakdown(raw_weights=raw, client_ids=ids, server_round=rnd, trust_strength=strength,
                               min_weight=floor, warmup_rounds=warm)


# ------------------------------------------------------------------ the audited problem and the new default
def test_previous_default_gave_a_zero_trust_client_85_percent_weight():
    old = tc.LEGACY_LEVELS["weak"]                       # 0.15 / 0.75 / 5
    b = _bd({1: 0.0}, old["strength"], old["min_weight"], old["warmup_rounds"], rnd=10)[1]
    assert b["blended"] == pytest.approx(0.85)           # (1-0.15) + 0.15*0
    assert b["processed"] == pytest.approx(0.85)         # floor 0.75 never binds


def test_new_default_respects_the_raw_score():
    s = tc.SHARED_DEFAULTS
    for raw in (0.0, 0.3, 1.0):
        b = _bd({1: raw}, s["strength"], s["min_weight"], s["warmup_rounds"], rnd=1)[1]
        assert b["processed"] == pytest.approx(raw) and not b["warmup_active"]   # round 1 is already defended


def test_attacker_weight_share_old_vs_new_defaults():
    # 15 honest (raw 1) + 5 attackers (raw 0), equal example counts. Share of total weight held by attackers.
    raw = {**{i: 1.0 for i in range(15)}, **{i: 0.0 for i in range(15, 20)}}

    def attacker_share(strength, floor, warm):
        w = {c: v["processed"] for c, v in _bd(raw, strength, floor, warm, rnd=10).items()}
        return sum(w[c] for c in range(15, 20)) / sum(w.values())

    assert attacker_share(0.15, 0.75, 5) == pytest.approx(5 * 0.85 / (15 + 5 * 0.85))   # 4.25/19.25 = 22.08 %
    assert attacker_share(1.0, 0.0, 0) == pytest.approx(0.0)


# ------------------------------------------------------------------ order of operations
def test_blend_then_floor_then_clip():
    # strength .5, floor .6: raw .2 -> blended .6 -> kept .6 ; raw 0 -> blended .5 -> floored up to .6 ; raw 1 -> 1
    out = _bd({1: 0.2, 2: 0.0, 3: 1.0}, 0.5, 0.6, 0, rnd=1)
    assert out[1]["processed"] == pytest.approx(0.6)
    assert out[2]["blended"] == pytest.approx(0.5) and out[2]["processed"] == pytest.approx(0.6)
    assert out[3]["processed"] == pytest.approx(1.0)


def test_floor_never_resurrects_an_exact_zero():
    assert _bd({1: 0.0}, 1.0, 0.3, 0, rnd=1)[1]["processed"] == 0.0     # strength 1: blended exactly 0 stays 0


def test_warmup_switches_the_defense_off_then_on():
    raw = {1: 0.0}
    assert _bd(raw, 1.0, 0.0, 3, rnd=3)[1]["processed"] == 1.0 and _bd(raw, 1.0, 0.0, 3, rnd=3)[1]["warmup_active"]
    after = _bd(raw, 1.0, 0.0, 3, rnd=4)[1]
    assert after["processed"] == 0.0 and not after["warmup_active"]      # first round after warmup uses the real score


def test_non_finite_missing_and_out_of_range_scores():
    out = _bd({1: float("nan"), 2: float("inf"), 3: 7.0, 4: -2.0}, 1.0, 0.0, 0, rnd=1, ids=[1, 2, 3, 4, 5])
    assert out[1]["raw"] == 0.0 and out[2]["raw"] == 0.0          # NaN/inf score is no trust (it used to become full trust)
    assert out[3]["processed"] == 1.0 and out[4]["processed"] == 0.0
    assert out[5]["raw"] == 0.0                                    # client with no score at all


# ------------------------------------------------------------------ configuration precedence
def test_defaults_when_nothing_is_set():
    t = tc.resolve_trust_settings({}, "foolsgold")
    assert (t.strength, t.min_weight, t.warmup_rounds) == (1.0, 0.0, 0)
    assert set(t.sources.values()) == {"shared default"}


def test_pyproject_declares_only_sentinels_so_it_cannot_drift_from_the_shared_defaults():
    cfg = tomli.loads((ROOT / "pyproject.toml").read_text())["tool"]["flwr"]["app"]["config"]
    t = tc.resolve_trust_settings(cfg, "flram")
    assert (t.strength, t.min_weight, t.warmup_rounds) == (1.0, 0.0, 0)
    assert all(src == "shared default" for src in t.sources.values())


def test_explicit_zero_is_a_value_not_a_missing_value():
    t = tc.resolve_trust_settings({"trust-aggregation-strength": 0.0, "trust-min-weight": 0.0, "trust-warmup-rounds": 0}, "mab-rfl")
    assert t.strength == 0.0 and t.sources["strength"] == "explicit"
    assert t.min_weight == 0.0 and t.warmup_rounds == 0


def test_precedence_explicit_over_level_over_defaults():
    t = tc.resolve_trust_settings({"trust-level": "weak", "trust-warmup-rounds": 2}, "foolsgold")
    assert (t.strength, t.min_weight, t.warmup_rounds) == (0.15, 0.75, 2)
    assert t.sources == {"strength": "trust-level", "min_weight": "trust-level", "warmup_rounds": "explicit"}
    assert tc.resolve_trust_settings({"trust-level": "full"}, "flram").warmup_rounds == 3      # the old thesis sweep values


def test_invalid_values_are_errors():
    for bad in ({"trust-level": "strong"}, {"trust-aggregation-strength": 1.5}, {"trust-min-weight": 2},
                {"trust-warmup-rounds": 1.5}, {"trust-aggregation-strength": "high"}):
        with pytest.raises(ValueError):
            tc.resolve_trust_settings(bad, "flram")


def test_every_trust_strategy_constructor_default_is_the_shared_default():
    for cls in (sa.FLTrustStrategy, sa.FoolsGoldStrategy, sa.FLRAMStrategy, sa.MABRFLStrategy):
        import inspect
        p = inspect.signature(cls.__init__).parameters
        assert p["trust_strength"].default == tc.SHARED_DEFAULTS["strength"]
        assert p["min_weight"].default == tc.SHARED_DEFAULTS["min_weight"]
        assert p["warmup_rounds"].default == tc.SHARED_DEFAULTS["warmup_rounds"]


# ------------------------------------------------------------------ telemetry from the real aggregation
class Reply:
    def __init__(self, cid, state, n):
        self.metadata = SimpleNamespace(src_node_id=cid)
        self.content = {"arrays": ArrayRecord(state), "metrics": {"num-examples": n}}


def _run_flram(tmp_path, server_round, replies, **kw):
    s = sa.AttackFLRAM(fraction_train=1.0, fraction_evaluate=1.0, min_train_nodes=1, min_evaluate_nodes=1,
                       min_available_nodes=1, **kw)
    s.set_attack_engine(AttackEngine(run_config={"artifact-dir": str(tmp_path), "attack-enabled": False}, num_rounds=5))
    s._last_finite_global_arrays = ArrayRecord({"w": torch.zeros(2)})
    out = s.aggregate_train(server_round, replies)
    rows = list(csv.DictReader((tmp_path / "summaries" / "trust_strategy_by_round.csv").open()))
    return out, rows


def _replies():
    return [Reply(1, {"w": torch.tensor([1.0, 0.0])}, 10), Reply(2, {"w": torch.tensor([1.0, 0.1])}, 30),
            Reply(3, {"w": torch.tensor([0.9, 0.0])}, 20), Reply(4, {"w": torch.tensor([-1.0, 0.0])}, 20)]


def test_logged_effective_weight_is_the_share_the_aggregation_really_used(tmp_path):
    (arrays, _), rows = _run_flram(tmp_path, 4, _replies(), trust_strength=1.0, min_weight=0.0, warmup_rounds=0)
    assert len(rows) == 4
    shares = {int(r["client_id"]): float(r["effective_weight"]) for r in rows}
    # share_i = processed_i * examples_i / sum(processed * examples)   (recomputed independently from the logged values)
    n = {1: 10, 2: 30, 3: 20, 4: 20}
    denom = sum(float(r["processed_weight"]) * n[int(r["client_id"])] for r in rows)
    for r in rows:
        assert shares[int(r["client_id"])] == pytest.approx(float(r["processed_weight"]) * n[int(r["client_id"])] / denom)
    assert sum(shares.values()) == pytest.approx(1.0)
    assert all(r["fallback"] == "0" and r["warmup_active"] == "0" for r in rows)
    # the model really is that weighted mean of the deltas
    expected = sum(shares[c] * d for c, d in {1: [1.0, 0.0], 2: [1.0, 0.1], 3: [0.9, 0.0], 4: [-1.0, 0.0]}.items() for d in [torch.tensor(d)])
    assert torch.allclose(arrays.to_torch_state_dict()["w"], expected, atol=1e-5)


def test_excluded_client_and_warmup_flags(tmp_path):
    _, rows = _run_flram(tmp_path, 4, _replies(), trust_strength=1.0, min_weight=0.0, warmup_rounds=0)
    bad = next(r for r in rows if r["client_id"] == "4")            # the opposite-direction client
    assert float(bad["effective_weight"]) < float(next(r for r in rows if r["client_id"] == "1")["effective_weight"])
    _, warm = _run_flram(tmp_path / "w", 2, _replies(), trust_strength=1.0, min_weight=0.0, warmup_rounds=3)
    assert all(r["warmup_active"] == "1" and float(r["processed_weight"]) == 1.0 for r in warm)
    # warmup: every client weight 1, so the share is the plain example share (10/80, 30/80, 20/80, 20/80)
    assert {r["client_id"]: float(r["effective_weight"]) for r in warm} == pytest.approx({"1": 0.125, "2": 0.375, "3": 0.25, "4": 0.25})


def test_fallback_is_logged_when_every_weight_is_zero(tmp_path, monkeypatch):
    from flwr.serverapp.strategy import FedAvg
    monkeypatch.setattr(FedAvg, "aggregate_train", lambda self, rnd, replies: ("FEDAVG-FALLBACK", None))   # flwr needs real Messages
    out, rows = _run_flram(tmp_path, 4, _replies(), trust_strength=1.0, min_weight=0.0, warmup_rounds=0, min_score=2.0)
    assert out == ("FEDAVG-FALLBACK", None)                         # the plain FedAvg fallback really ran
    assert len(rows) == 4                                           # rows are no longer lost on the fallback path
    assert all(r["fallback"] == "1" and r["excluded"] == "0" for r in rows)
    assert {r["client_id"]: float(r["effective_weight"]) for r in rows} == pytest.approx({"1": 0.125, "2": 0.375, "3": 0.25, "4": 0.25})


def test_strategy_state_is_per_instance_not_shared(tmp_path):
    a = sa.AttackFoolsGold(fraction_train=1.0, fraction_evaluate=1.0, min_train_nodes=1, min_evaluate_nodes=1, min_available_nodes=1)
    b = sa.AttackFoolsGold(fraction_train=1.0, fraction_evaluate=1.0, min_train_nodes=1, min_evaluate_nodes=1, min_available_nodes=1)
    a._fg_history[1] = torch.ones(2)
    assert b._fg_history == {}
    m1 = sa.AttackMABRFL(fraction_train=1.0, fraction_evaluate=1.0, min_train_nodes=1, min_evaluate_nodes=1, min_available_nodes=1)
    m2 = sa.AttackMABRFL(fraction_train=1.0, fraction_evaluate=1.0, min_train_nodes=1, min_evaluate_nodes=1, min_available_nodes=1)
    m1._mab_reputation[1] = 0.9
    assert m2._mab_reputation == {}
