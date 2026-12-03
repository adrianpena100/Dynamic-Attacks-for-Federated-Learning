"""pyproject.toml is the documented reference: its values must agree with the code that owns the defaults, and every
declared setting must be read somewhere (a documented setting that nothing reads would be misleading)."""
import re
from pathlib import Path

import pytest

try:
    import tomllib
except ModuleNotFoundError:           # Python 3.10
    import tomli as tomllib

from pytorchexample import strategy_params, trust_config

ROOT = Path(__file__).resolve().parents[1]
CFG = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["flwr"]["app"]["config"]
SOURCES = "\n".join(p.read_text(encoding="utf-8") for p in
                    list((ROOT / "pytorchexample").glob("*.py")) + list((ROOT / "scripts").glob("*.py")) + [ROOT / "db" / "ingest.py"])


def test_strategy_setting_defaults_match_the_registry():
    bad = []
    for spec in strategy_params.SPECS.values():
        for p in spec.params:
            if p.default is None or p.key not in CFG:
                continue
            if CFG[p.key] != p.default and not (p.sentinel is not None and CFG[p.key] == p.sentinel):
                bad.append((spec.name, p.key, CFG[p.key], p.default))
    assert not bad, f"pyproject.toml and strategy_params.py disagree: {bad}"


def test_every_registry_key_is_declared_in_pyproject():
    missing = [k for s in strategy_params.SPECS.values() for k in s.keys() if k not in CFG]
    assert not missing, f"settings the strategies read but pyproject.toml does not declare (Flower would reject them): {missing}"


def test_trust_keys_are_sentinels_so_trust_config_stays_the_only_default():
    for key in trust_config.KEYS:
        assert float(CFG[key]) < 0, f"{key} must stay at the 'not set' sentinel; the default lives in trust_config.py"
    assert CFG["trust-level"] == ""


@pytest.mark.parametrize("key", sorted(CFG))
def test_every_declared_setting_is_read_by_the_code(key):
    # a key is "read" if its dashed or underscored name appears in the sources (as a string key or in a mapping)
    if key.startswith("attack-layer-intensity-"):          # built from an f-string over the six attack names
        key = "attack-layer-intensity-"
    assert key in SOURCES or key.replace("-", "_") in SOURCES, f"{key} is declared in pyproject.toml but no code reads it"
