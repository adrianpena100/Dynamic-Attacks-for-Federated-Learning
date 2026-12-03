"""H1: backdoor ASR protocol v2 (target-class samples excluded, clean rate reported, undefined != 0)."""

import types

import pytest
import torch

from pytorchexample import task


class _TriggerNet(torch.nn.Module):
    """Predicts class 0 (the target) iff the bottom-right pixel is bright, else class 1."""

    def forward(self, x):
        bright = (x[:, 0, -1, -1] > 0.5).float()
        logits = torch.zeros(x.shape[0], 3)
        logits[:, 0] = bright * 10.0
        logits[:, 1] = (1.0 - bright) * 10.0
        return logits


class _ConstNet(torch.nn.Module):
    def __init__(self, cls):
        super().__init__()
        self.cls = cls

    def forward(self, x):
        logits = torch.zeros(x.shape[0], 3)
        logits[:, self.cls] = 10.0
        return logits


def _loader(labels):
    imgs = torch.zeros(len(labels), 1, 8, 8)
    return [{"img": imgs, "label": torch.tensor(labels)}]


KW = dict(target_label=0, patch_size=2, blend_alpha=1.0)


def test_target_class_samples_are_excluded_from_the_denominator():
    # 4 target-class samples + 2 others. A net that triggers on the patch hits 2/2, not 6/6.
    r = task.evaluate_backdoor(_TriggerNet(), _loader([0, 0, 0, 0, 1, 2]), "cpu", **KW)
    assert r["eligible"] == 2
    assert r["asr"] == pytest.approx(1.0)
    assert r["clean_target_rate"] == pytest.approx(0.0)       # without the trigger it predicts class 1


def test_constant_target_predictor_is_distinguishable_from_a_real_backdoor():
    # Old definition gave ASR 1.0 for any model that always says "target". The clean rate exposes it.
    r = task.evaluate_backdoor(_ConstNet(0), _loader([0, 1, 1, 2]), "cpu", **KW)
    assert r["asr"] == pytest.approx(1.0) and r["clean_target_rate"] == pytest.approx(1.0)


def test_model_that_never_predicts_target_has_zero_asr_and_defined_loss():
    r = task.evaluate_backdoor(_ConstNet(1), _loader([1, 2, 2]), "cpu", **KW)
    assert r["asr"] == 0.0 and r["clean_target_rate"] == 0.0 and r["loss"] > 0


def test_loss_is_example_weighted_not_batch_weighted():
    imgs = torch.zeros(3, 1, 8, 8)
    batches = [{"img": imgs[:1], "label": torch.tensor([1])}, {"img": imgs[1:], "label": torch.tensor([1, 2])}]
    r = task.evaluate_backdoor(_ConstNet(1), batches, "cpu", **KW)
    expected = torch.nn.functional.cross_entropy(torch.tensor([[0.0, 10.0, 0.0]]).repeat(3, 1), torch.zeros(3, dtype=torch.long))
    assert r["loss"] == pytest.approx(float(expected), rel=1e-5)


def test_undefined_asr_is_none_not_zero():
    assert task.evaluate_backdoor(_ConstNet(0), _loader([0, 0]), "cpu", **KW)["asr"] is None      # only target-class samples
    assert task.evaluate_backdoor(_ConstNet(0), [{"x": 1}], "cpu", **KW)["asr"] is None            # no image tensors
    loss, asr = task.test_backdoor(_ConstNet(0), _loader([0]), "cpu", **KW)
    assert asr != asr and loss != loss                                                              # legacy wrapper returns NaN


def test_unknown_trigger_type_is_rejected_not_replaced():
    with pytest.raises(ValueError):
        task.evaluate_backdoor(_ConstNet(1), _loader([1]), "cpu", trigger_type="blend-pattern", **KW)


def _cfg(enabled=True, backdoor=True, weights=None, mode="weighted_random", phases=None):
    return types.SimpleNamespace(enabled=enabled, backdoor=types.SimpleNamespace(enabled=backdoor), weights=weights,
                                 mode=mode, phases=phases or [])


def test_backdoor_attack_possible_policy():
    assert task.backdoor_attack_possible(_cfg())
    assert not task.backdoor_attack_possible(_cfg(enabled=False))                 # clean baseline
    assert not task.backdoor_attack_possible(_cfg(backdoor=False))
    assert not task.backdoor_attack_possible(_cfg(weights={"backdoor": 0.0}))      # sign-flip-only preset
    ph = types.SimpleNamespace(attack_name="sign_flip+backdoor")
    assert task.backdoor_attack_possible(_cfg(mode="phase", phases=[ph]))
    assert not task.backdoor_attack_possible(_cfg(mode="phase", phases=[types.SimpleNamespace(attack_name="alie")]))
