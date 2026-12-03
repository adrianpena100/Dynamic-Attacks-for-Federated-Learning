"""Section 5: an explicit zero is a value, and bad values fail early with the key name."""

import pytest

from pytorchexample import task


def _cfg(**rc):
    return task.load_attack_config(run_config={"attack-preset": "custom", **rc})


def test_explicit_zeros_are_kept_not_replaced_by_defaults():
    c = _cfg(**{"attack-churn-fraction": 0.0,
                "attack-params": "label_flip.flip_rate=0,backdoor.poison_rate=0,backdoor.blend_alpha=0,"
                                 "gaussian_noise.sigma=0,sign_flip.alpha=0,mean_shift.beta=0"})
    assert c.churn_fraction == 0.0
    assert c.label_flip.flip_rate == 0.0 and c.backdoor.poison_rate == 0.0 and c.backdoor.blend_alpha == 0.0
    assert c.gaussian_noise.sigma == 0.0 and c.sign_flip.alpha == 0.0 and c.mean_shift.beta == 0.0


def test_defaults_still_apply_when_nothing_is_given():
    c = _cfg()
    assert c.label_flip.flip_rate > 0 and c.backdoor.poison_rate > 0


def test_opt_helper_only_defaults_on_missing_or_none():
    assert task._opt({"a": 0}, "a", 5) == 0 and task._opt({"a": 0.0}, "a", 5) == 0.0 and task._opt({"a": False}, "a", True) is False
    assert task._opt({}, "a", 5) == 5 and task._opt({"a": None}, "a", 5) == 5 and task._opt(None, "a", 5) == 5


@pytest.mark.parametrize("bad", [
    {"attack-malicious-fraction": "abc"},
    {"attack-adaptive-epsilon": "high"},
    {"attack-churn-fraction": 1.5},
    {"attack-selection-mode": "stikcy"},
    {"attack-mode": "adaptve"},
    {"attack-preset": "nonsense"},
    {"attack-params": "label_flip.flip_rate=2"},
    {"attack-params": "backdoor.patch_size=0"},
])
def test_invalid_values_fail_early(bad):
    with pytest.raises(ValueError):
        _cfg(**bad)


def test_error_message_names_the_key():
    with pytest.raises(ValueError, match="attack-malicious-fraction"):
        _cfg(**{"attack-malicious-fraction": "abc"})


def test_sentinels_still_mean_keep_the_pyproject_value():
    base = _cfg()
    same = _cfg(**{"attack-malicious-fraction": -1.0, "attack-churn-fraction": -1.0, "attack-seed": -1, "attack-weights": ""})
    assert (base.malicious_fraction, base.churn_fraction, base.seed) == (same.malicious_fraction, same.churn_fraction, same.seed)


@pytest.mark.parametrize("bad", [
    {"attack-layering-mode": "sampel_k"},
    {"attack-layering-mode": "fixed"},
    {"attack-layering-mode": "fixed", "attack-layered-attacks": "gaussian_noise,nonsense"},
    {"attack-layering-mode": "fixed", "attack-layered-attacks": "gaussian_noise,sign_flip", "attack-mode": "phase"},
])
def test_unsupported_layering_combinations_are_rejected(bad):
    with pytest.raises(Exception) as ei:
        _cfg(**{"attack-mode": "weighted_random", **bad}) if "attack-mode" not in bad else _cfg(**bad)
    assert "layer" in str(ei.value).lower()


def test_supported_layering_combination_is_accepted_and_limitations_are_stated():
    c = _cfg(**{"attack-mode": "weighted_random", "attack-layering-mode": "fixed",
                "attack-layered-attacks": "gaussian_noise,alie"})
    notes = " ".join(task.attack_config_limitations(c)).lower()
    assert "overwrit" in notes or "replace" in notes
