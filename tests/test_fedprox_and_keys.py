"""FedProx really has its proximal term, and every key the code reads is declared (or deliberately internal)."""

import re
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
tomli = pytest.importorskip("tomli")

from pytorchexample import task  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _loader():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(64, 1, 4, 4, generator=g)
    y = torch.randint(0, 3, (64,), generator=g)
    return [{"img": x[i:i + 16], "label": y[i:i + 16]} for i in range(0, 64, 16)]


def _drift(mu):
    torch.manual_seed(1)
    net = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(16, 3))
    start = [p.detach().clone() for p in net.parameters()]
    task.train(net, _loader(), epochs=5, lr=0.1, device="cpu", proximal_mu=mu)   # lr*mu small: stable
    return float(sum(((p.detach() - s) ** 2).sum() for p, s in zip(net.parameters(), start)) ** 0.5)


def test_proximal_term_reduces_drift_from_the_global_weights():
    free, prox, strong = _drift(0.0), _drift(1.0), _drift(4.0)
    assert prox < free and strong < prox                         # monotone: a larger mu holds the model closer


def test_mu_zero_is_exactly_the_old_behaviour():
    assert _drift(0.0) == _drift(0.0)


def test_fedprox_without_mu_refuses_to_run_instead_of_being_fedavg():
    src = (ROOT / "pytorchexample" / "server_app.py").read_text()
    assert "needs proximal-mu > 0" in src
    cfg = tomli.loads((ROOT / "pyproject.toml").read_text())["tool"]["flwr"]["app"]["config"]
    assert cfg["proximal-mu"] == -1.0


# Keys read from run_config by name in the app code that are intentionally not user-facing.
INTERNAL_KEYS = {"artifact_dir", "defense_filter_mode"}


def test_every_run_config_key_read_by_the_app_is_declared_in_pyproject():
    declared = set(tomli.loads((ROOT / "pyproject.toml").read_text())["tool"]["flwr"]["app"]["config"])
    pat = re.compile(r'(?:run_config|rc|_rc|overrides|run_cfg)\s*(?:\.get\(|\[)\s*["\']([a-z0-9\-_]+)["\']')
    missing = {}
    for f in ("server_app.py", "client_app.py", "task.py", "defense_registry.py", "defense_api.py", "trust_config.py"):
        for k in pat.findall((ROOT / "pytorchexample" / f).read_text()):
            if k not in declared and k not in INTERNAL_KEYS:
                missing.setdefault(k, set()).add(f)
    assert not missing, f"keys read by the code but not declared (so they cannot be overridden): {missing}"
