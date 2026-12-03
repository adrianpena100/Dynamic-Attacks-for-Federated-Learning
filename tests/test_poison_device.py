"""H5: poisoned labels must stay on the device of the batch (CUDA crash in historical label_flip runs).

Parametrised over every accelerator present on the machine running the test (cpu always, mps/cuda when available).
CUDA itself is only exercised on machines that have it; see docs/remediation/REMEDIATION.md.
"""

import pytest
import torch

from pytorchexample import task

DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []) + (["cuda"] if torch.cuda.is_available() else [])


def _attack(name, **kw):
    a = dict(enabled=True, is_malicious=True, name=name, layers=[name], intensity=1.0, seed=7, server_round=2, client_id=11,
             num_classes=5, label_flip_flip_rate=1.0, backdoor_poison_rate=1.0, backdoor_target_label=0,
             backdoor_patch_size=2, backdoor_blend_alpha=1.0)
    a.update(kw)
    return a


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", ["label_flip", "backdoor", "label_flip+backdoor"])
def test_poisoned_labels_stay_on_batch_device_and_train_step_works(device, name):
    x = torch.rand(6, 1, 8, 8, device=device)
    y = torch.tensor([1, 2, 3, 4, 1, 2], device=device)
    layers = name.split("+")
    xp, yp, stats = task._maybe_poison_batch(inputs=x, labels=y, attack=_attack(name, layers=layers), step=0)
    assert yp.device.type == y.device.type and xp.device.type == x.device.type
    assert stats["poisoned"] > 0
    net = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(64, 5)).to(device)
    loss = torch.nn.CrossEntropyLoss()(net(xp), yp)          # this raised "cuda:0 and cpu" before the fix
    assert torch.isfinite(loss)


def test_label_flip_changes_labels_and_is_deterministic():
    y = torch.tensor([1, 2, 3, 4, 1, 2])
    x = torch.rand(6, 1, 8, 8)
    _, y1, s1 = task._maybe_poison_batch(inputs=x, labels=y, attack=_attack("label_flip"), step=0)
    _, y2, _ = task._maybe_poison_batch(inputs=x, labels=y, attack=_attack("label_flip"), step=0)
    assert torch.equal(y1, y2) and s1["label_flip"] == 6 and bool((y1 != y).all())
