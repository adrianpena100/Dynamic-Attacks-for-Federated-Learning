"""Effective-config provenance record and the explicit defense-assumption policy (audit H10)."""
import json

from pytorchexample.effective_config import PROTOCOLS, build_effective_config, write_effective_config


def _doc(**kw):
    base = dict(requested={"a": -1, "path": object()}, strategy="multikrum", total_clients=10, selected_per_round=10,
                assumed_malicious_nodes=2, assumed_source="defense-assumed-malicious-fraction", byzantine_cap=3,
                num_nodes_to_select=6, num_nodes_to_select_source="auto", attack_enabled=True,
                actual_malicious_fraction=0.3, trust={"strength": 1.0}, seed=7, include_environment=False)
    base.update(kw)
    return build_effective_config(**base)


def test_assumed_vs_actual_malicious_are_separate():
    r = _doc()["resolved"]
    assert r["defense_assumed_malicious_nodes"] == 2 and r["actual_malicious_nodes_per_round"] == 3
    assert r["defense_assumption_is_oracle"] is False


def test_legacy_auto_is_flagged_as_oracle_only_when_attacked():
    assert _doc(assumed_source="legacy-oracle-auto")["resolved"]["defense_assumption_is_oracle"] is True
    clean = _doc(assumed_source="legacy-oracle-auto", attack_enabled=False, assumed_malicious_nodes=0)["resolved"]
    assert clean["defense_assumption_is_oracle"] is False and clean["actual_malicious_nodes_per_round"] == 0


def test_json_serialisable_and_protocols_recorded(tmp_path):
    path = write_effective_config(tmp_path, _doc())
    loaded = json.loads(path.read_text())
    assert loaded["protocols"] == PROTOCOLS and loaded["protocols"]["backdoor_asr"] == 2
    assert loaded["requested"]["a"] == -1          # requested values are kept verbatim, resolved ones are separate


def test_environment_block_has_versions_and_git():
    env = _doc(include_environment=True)["environment"]
    assert "flwr" in env["versions"] and "commit" in env["git"] and env["pyproject_sha256"]


def test_no_artifact_dir_is_a_noop():
    assert write_effective_config(None, _doc()) is None


def test_trust_and_assumption_applicability_per_strategy():
    mk = _doc()["resolved"]
    assert mk["defense_assumption_applicable"] is True and mk["trust_layer_applies"] is False and mk["trust"] is None
    med = _doc(strategy="fedmedian")["resolved"]
    assert med["defense_assumption_applicable"] is False and med["trust"] is None
    fg = _doc(strategy="flram", requested={"flram-min-score": 0.2})["resolved"]
    assert fg["trust_layer_applies"] is True and fg["trust"] == {"strength": 1.0}
    assert fg["strategy_settings"] == {"flram-min-score": 0.2}
    # FLTrust 'faithful' ignores the shared trust settings, 'framework' uses them
    assert _doc(strategy="fltrust", requested={"fltrust-variant": "faithful"})["resolved"]["trust_layer_applies"] is False
    assert _doc(strategy="fltrust", requested={})["resolved"]["trust_layer_applies"] is True


def test_assumption_kind_and_limitations_are_recorded():
    r = _doc(assumed_kind="explicit", limitations=["x"])["resolved"]
    assert _doc(strategy="fedmedian", assumed_kind="auto-resolved")["resolved"]["defense_assumed_malicious_kind"] == "not-applicable"
    assert r["defense_assumed_malicious_kind"] == "explicit" and r["known_limitations"] == ["x"]
