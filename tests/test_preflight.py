"""Tests for scripts/preflight.py (read-only config check). No training, no data download."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run(run_config: str = ""):
    cmd = [sys.executable, str(ROOT / "scripts" / "preflight.py")]
    if run_config:
        cmd += ["--run-config", run_config]
    return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, timeout=300)


def test_default_config_passes():
    r = _run()
    assert r.returncode == 0, r.stdout + r.stderr
    assert "Result: OK" in r.stdout


def test_vision_model_on_text_dataset_fails():
    r = _run('dataset="sentiment140" model="resnet18"')
    assert r.returncode == 1
    assert "vision model" in r.stdout


def test_natural_partitioner_needs_client_identity():
    r = _run('dataset="uoft-cs/cifar10" partitioner="natural"')
    assert r.returncode == 1
    assert "real client identity" in r.stdout


def test_client_count_must_match_federation():
    r = _run("num-total-clients=50")
    assert r.returncode == 1
    assert "num-supernodes" in r.stdout


def test_unknown_strategy_and_bad_alpha():
    r = _run('strategy="notadefense" dirichlet-alpha=0.0')
    assert r.returncode == 1
    assert "not a known defense" in r.stdout
    assert "dirichlet-alpha must be > 0" in r.stdout


def test_text_dataset_with_auto_model_passes():
    # pyproject.toml pins model="resnet18", so a text dataset must reset it to auto.
    r = _run('dataset="sentiment140" model="auto" partitioner="iid"')
    assert r.returncode == 0, r.stdout + r.stderr
    assert "TextClassifier" in r.stdout
