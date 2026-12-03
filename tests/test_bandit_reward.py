"""H7: bandit reward accounting. Sources never mix, missing observations create no reward, directions are right."""

import pytest

from pytorchexample import task


def _engine(tmp_path, source="server", metric="accuracy", **extra):
    rc = {"attack-enabled": True, "attack-mode": "adaptive", "attack-adaptive-reward-source": source,
          "attack-adaptive-metric": metric, "artifact-dir": str(tmp_path), **extra}
    return task.AttackEngine(run_config=rc, num_rounds=10)


def _play(e, r, name):
    e._attack_name_by_round[r] = name


def test_server_source_reward_is_previous_minus_current_accuracy(tmp_path):
    e = _engine(tmp_path)
    e.observe_server_evaluate(server_round=0, metrics={"accuracy": 0.50})
    _play(e, 1, "sign_flip"); e.observe_server_evaluate(server_round=1, metrics={"accuracy": 0.40})
    _play(e, 2, "alie"); e.observe_server_evaluate(server_round=2, metrics={"accuracy": 0.45})
    assert e._adaptive_rewards_by_attack["sign_flip"] == [pytest.approx(0.10)]
    assert e._adaptive_rewards_by_attack["alie"] == [pytest.approx(-0.05)]     # accuracy recovered: attacker lost ground


def test_first_round_without_baseline_gets_no_fabricated_reward(tmp_path):
    e = _engine(tmp_path)
    _play(e, 1, "sign_flip"); e.observe_server_evaluate(server_round=1, metrics={"accuracy": 0.40})
    assert e._adaptive_rewards_by_attack == {}
    assert e._reward_rows[-1]["observed"] == 0 and e._reward_rows[-1]["reason"] == "no_previous_observation"


def test_client_source_ignores_server_metrics_and_does_not_get_overwritten(tmp_path):
    # Flower order inside a round: client evaluate first, then server evaluate_fn. Values are chosen so
    # that mixing the sources (the audited bug) would give a very different reward.
    e = _engine(tmp_path, source="client")
    for r, (client_acc, server_acc) in enumerate([(0.60, 0.10), (0.62, 0.11), (0.64, 0.12)], start=1):
        _play(e, r, "alie")
        e.observe_malicious_client_evaluate(server_round=r, malicious_client_metrics={1: {"eval_acc": client_acc}})
        e.observe_server_evaluate(server_round=r, metrics={"accuracy": server_acc})
    assert e._adaptive_rewards_by_attack["alie"] == [pytest.approx(0.60 - 0.62), pytest.approx(0.62 - 0.64)]
    # (-0.50 / -0.52, the old contaminated values, must not appear)


def test_client_source_round_without_malicious_evaluation_is_unobserved_and_next_round_has_no_reward(tmp_path):
    e = _engine(tmp_path, source="client")
    _play(e, 1, "alie"); e.observe_malicious_client_evaluate(server_round=1, malicious_client_metrics={1: {"eval_acc": 0.6}})
    e.observe_server_evaluate(server_round=1, metrics={"accuracy": 0.1})
    _play(e, 2, "alie"); e.observe_server_evaluate(server_round=2, metrics={"accuracy": 0.1})          # no malicious client evaluated
    _play(e, 3, "alie"); e.observe_malicious_client_evaluate(server_round=3, malicious_client_metrics={1: {"eval_acc": 0.5}})
    e.observe_server_evaluate(server_round=3, metrics={"accuracy": 0.1})
    by_round = {row["round"]: row for row in e._reward_rows}
    assert by_round[2]["reason"] == "no_malicious_client_evaluated_this_round" and by_round[2]["observed"] == 0
    assert by_round[3]["observed"] == 0 and by_round[3]["reason"] == "no_previous_client_observation"      # no -0.5 "absolute level" reward
    assert e._adaptive_rewards_by_attack == {}


def test_loss_metric_rewards_an_increase(tmp_path):
    e = _engine(tmp_path, metric="loss")
    e.observe_server_evaluate(server_round=0, metrics={"loss": 1.0})
    _play(e, 1, "gaussian_noise"); e.observe_server_evaluate(server_round=1, metrics={"loss": 1.5})
    _play(e, 2, "sign_flip"); e.observe_server_evaluate(server_round=2, metrics={"loss": 1.2})
    assert e._adaptive_rewards_by_attack["gaussian_noise"] == [pytest.approx(0.5)]
    assert e._adaptive_rewards_by_attack["sign_flip"] == [pytest.approx(-0.3)]


def test_client_source_with_unavailable_metric_is_rejected_at_config_time(tmp_path):
    with pytest.raises(ValueError, match="not available with adaptive_reward_source='client'"):
        _engine(tmp_path, source="client", metric="f1_macro")


def test_observations_file_records_every_round_and_state_is_per_engine(tmp_path):
    e = _engine(tmp_path)
    e.observe_server_evaluate(server_round=0, metrics={"accuracy": 0.5})
    _play(e, 1, "alie"); e.observe_server_evaluate(server_round=1, metrics={"accuracy": 0.4})
    text = (tmp_path / "summaries" / "adaptive_reward_observations.csv").read_text().splitlines()
    assert text[0].startswith("round,attack_used,source,metric") and len(text) == 2 and text[1].split(",")[-2] == "ok"
    fresh = _engine(tmp_path / "other")
    assert fresh._adaptive_rewards_by_attack == {} and fresh._reward_rows == []
