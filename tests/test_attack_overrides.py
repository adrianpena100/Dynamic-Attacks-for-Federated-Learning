"""Bandit / weights / per-attack-parameter overrides (pytorchexample/task.py) and the experiment-file
shortcuts that produce them (scripts/experiment_plan.py)."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from pytorchexample import task  # noqa: E402
import experiment_plan as ep  # noqa: E402


def test_defaults_are_unchanged_when_no_override_is_given():
    base = task.load_attack_config(run_config={})
    same = task.load_attack_config(run_config={"attack-adaptive-epsilon": -1.0, "attack-adaptive-window": -1,
                                               "attack-adaptive-reward-source": "", "attack-weights": "", "attack-params": ""})
    for f in ("adaptive_epsilon", "adaptive_window", "adaptive_patience", "adaptive_burn_in_rounds",
              "adaptive_reward_source", "adaptive_metric", "adaptive_goal", "adaptive_target", "weights"):
        assert getattr(base, f) == getattr(same, f), f


def test_bandit_overrides_apply():
    c = task.load_attack_config(run_config={
        "attack-adaptive-epsilon": 0.55, "attack-adaptive-reward-source": "server", "attack-adaptive-window": 3,
        "attack-adaptive-patience": 7, "attack-adaptive-burn-in-rounds": 0, "attack-adaptive-goal": "below",
        "attack-adaptive-target": 0.4, "attack-adaptive-metric": "loss", "attack-adaptive-min-delta": 0.01})
    assert (c.adaptive_epsilon, c.adaptive_reward_source, c.adaptive_window, c.adaptive_patience) == (0.55, "server", 3, 7)
    assert (c.adaptive_burn_in_rounds, c.adaptive_goal, c.adaptive_target, c.adaptive_metric) == (0, "below", 0.4, "loss")
    assert c.adaptive_min_delta == 0.01


def test_weights_and_params_overrides_apply():
    c = task.load_attack_config(run_config={"attack-preset": "custom", "attack-weights": "sign_flip=1,alie=3",
                                            "attack-params": "sign_flip.alpha=2.5,backdoor.poison_rate=0.3"})
    assert c.weights["sign_flip"] == 1.0 and c.weights["alie"] == 3.0 and c.weights["mean_shift"] == 0.0
    assert c.sign_flip.alpha == 2.5 and c.backdoor.poison_rate == 0.3


@pytest.mark.parametrize("bad", [
    {"attack-adaptive-epsilon": 2}, {"attack-adaptive-goal": "x"}, {"attack-adaptive-reward-source": "both"},
    {"attack-adaptive-window": 0}, {"attack-weights": "nope=1"}, {"attack-weights": "alie=0"},
    {"attack-weights": "alie=-1"}, {"attack-params": "sign_flip.alfa=1"}, {"attack-params": "sign_flip"},
    {"attack-params": "bogus.alpha=1"},
])
def test_bad_values_are_errors_not_silently_ignored(bad):
    with pytest.raises(ValueError):
        task.load_attack_config(run_config=bad)


def _plan(tmp_path, attack_block):
    f = tmp_path / "e.toml"
    f.write_text('[experiment]\nname="x"\nseeds=[1]\n[data]\ndataset="ylecun/mnist"\npartitioner="iid"\n'
                 '[model]\nname="simple-cnn"\n[training]\nrounds=2\nclients=10\n[defense]\nname="fedmedian"\n'
                 '[attack]\npreset=["mab-churn"]\n' + attack_block)
    return ep.build_plan(f)


def test_shortcuts_become_run_config_keys(tmp_path):
    plan = _plan(tmp_path, 'epsilon=0.3\nreward_source="server"\narms=["sign_flip","alie"]\n'
                           'params={ sign_flip = { alpha = 2.0 } }\nchurn_fraction=0.4\nwindow=3\n')
    assert not plan.errors, plan.errors
    atk = [r for r in plan.runs if r.kind == "attacked"][0].run_config
    assert atk["attack-adaptive-epsilon"] == 0.3 and atk["attack-adaptive-reward-source"] == "server"
    assert atk["attack-weights"] == "sign_flip=1,alie=1" and atk["attack-preset"] == "custom"
    assert atk["attack-params"] == "sign_flip.alpha=2.0" and atk["attack-churn-fraction"] == 0.4
    assert atk["attack-adaptive-window"] == 3
    base = [r for r in plan.runs if r.kind == "baseline"][0].run_config
    assert base["attack-preset"] == "off" and "attack-weights" not in base


def test_sweeps_over_epsilon_and_arm_sets_make_separate_runs_with_distinct_labels(tmp_path):
    plan = _plan(tmp_path, 'epsilon=[0.1,0.5]\narms=[["alie"],["alie","sign_flip"]]\n')
    assert not plan.errors, plan.errors
    attacked = [r for r in plan.runs if r.kind == "attacked"]
    assert len(attacked) == 4 and len({r.label for r in attacked}) == 4
    assert sum(1 for r in plan.runs if r.kind == "baseline") == 1          # baselines are not multiplied
    assert all("atk-" in r.label for r in attacked)
    assert any("adaptive-epsilon=0.1" in r.attack for r in attacked)


@pytest.mark.parametrize("block, needle", [
    ('arms=["alie"]\nweights={ alie = 1 }\n', "either arms or weights"),
    ('arms=[]\n', "arms must be a list"),
    ('arms=["bad name"]\n', "may not contain"),
    ('epsilon=0.1\nadaptive_epsilon=0.2\n', "sets both"),
    ('not_a_real_key=1\n', "not declared in pyproject"),
])
def test_shortcut_mistakes_are_reported(tmp_path, block, needle):
    plan = _plan(tmp_path, block)
    assert any(needle in e for e in plan.errors), plan.errors


def test_compare_keeps_attack_sweep_values_as_separate_scenarios():
    sys.path.insert(0, str(ROOT / "db"))
    import compare
    assert compare._scenario("mab-churn__fedmedian__s1__atk-adaptive-epsilon0.1") == "mab-churn__atk-adaptive-epsilon0.1"
    assert compare._scenario("mab-churn__fedmedian__s1__atk-adaptive-epsilon0.5") != \
        compare._scenario("mab-churn__fedmedian__s1__atk-adaptive-epsilon0.1")
    assert compare._scenario("fixed-alie__fedmedian__s1__rounds30") == "fixed-alie"


def test_preflight_reports_bandit_settings_and_bad_values():
    import preflight
    ok = preflight.analyze({"attack-mode": "adaptive", "attack-adaptive-epsilon": 0.3,
                            "attack-preset": "custom", "attack-weights": "alie=1,sign_flip=1"}, None, {})
    assert any("bandit: epsilon=0.3" in l and "'alie'" in l for l in ok["attack_lines"]), ok["attack_lines"]
    bad = preflight.analyze({"attack-adaptive-epsilon": 5}, None, {})
    assert any("epsilon" in e for e in bad["errors"])


def test_layer_intensity_overrides_are_applied_and_default_is_untouched():
    base = task.load_attack_config(run_config={})
    c = task.load_attack_config(run_config={"attack-layer-intensity-sign-flip": 0.9,
                                            "attack-layer-intensity-alie": 0.0,
                                            "attack-layer-intensity-gaussian-noise": -1.0})
    assert c.layer_intensity_multipliers["sign_flip"] == 0.9 and c.layer_intensity_multipliers["alie"] == 0.0
    assert c.layer_intensity_multipliers["gaussian_noise"] == base.layer_intensity_multipliers["gaussian_noise"]
    assert c.layer_intensity_multipliers["mean_shift"] == base.layer_intensity_multipliers["mean_shift"]
    with pytest.raises(ValueError):
        task.load_attack_config(run_config={"attack-layer-intensity-alie": "lots"})


def test_every_declared_attack_key_is_actually_read_by_the_code():
    """A key declared in pyproject.toml but never read would silently do nothing for the user."""
    import tomli
    cfg = tomli.load(open(ROOT / "pyproject.toml", "rb"))["tool"]["flwr"]["app"]["config"]
    src = "".join((ROOT / f).read_text(encoding="utf-8") for f in
                  ("pytorchexample/task.py", "pytorchexample/server_app.py", "pytorchexample/client_app.py",
                   "scripts/run_simulation_and_log.py"))
    unread = [k for k in cfg if k.startswith("attack-") and f'"{k}"' not in src and f"'{k}'" not in src
              and not k.startswith("attack-layer-intensity-")]      # these are read through a name loop
    assert not unread, f"declared but never read: {unread}"


def test_unknown_attack_preset_is_an_error_not_a_silent_default():
    import pytest
    with pytest.raises(ValueError, match="Unknown attack preset 'fixed-sign-flip'"):
        task.load_attack_config(run_config={"attack-preset": "fixed-sign-flip"})
    for name in sorted(task.VALID_ATTACK_PRESETS):          # the declared list is exactly what apply_preset accepts
        task.load_attack_config(run_config={"attack-preset": name})
