"""Registry of aggregation defenses: the built-in names plus your own plugins.

Add a defense without touching the framework:
  1. Create a file in the top-level `defenses/` folder (any name not starting with "_").
  2. Write a class and decorate it:  @register_defense("my-defense")
  3. Use it by name:  [defense] name = "my-defense"   (or strategy="my-defense" in pyproject.toml)

See defenses/example_norm_weighted_mean.py for a complete 20-line example.
Plugins are server-side only. Attacks are injected into them automatically.

This module uses only the standard library, so the pre-flight check can import it cheaply.
"""

from __future__ import annotations

from pytorchexample import strategy_params

import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

PLUGIN_DIR = Path(__file__).resolve().parents[1] / "defenses"

# Every name the built-in dispatch in server_app.py understands (aliases included).
# A plugin may not reuse one. tests/test_defense_registry.py checks this list against server_app.py.
# Derived from strategy_params (the single list of built-in strategies and their aliases).
BUILTIN_NAMES = frozenset(strategy_params._ALIASES)

_NAME_OK = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
_REGISTRY: Dict[str, type] = {}
_LOADED_FROM: Dict[str, str] = {}


class DefenseRegistryError(Exception):
    """A plugin is invalid (bad name, clash, import error)."""


def register_defense(*names: str) -> Callable[[type], type]:
    """Class decorator: make `cls` selectable by any of `names` (lower-case, e.g. "my-defense")."""
    if not names:
        raise DefenseRegistryError("register_defense needs at least one name, e.g. @register_defense(\"my-defense\")")

    def deco(cls: type) -> type:
        for raw in names:
            name = str(raw).strip().lower()
            if not _NAME_OK.match(name):
                raise DefenseRegistryError(
                    f"{cls.__name__}: defense name {raw!r} must be lower-case letters, digits, '-' or '_'.")
            if name in BUILTIN_NAMES:
                raise DefenseRegistryError(f"{cls.__name__}: {name!r} is a built-in defense name. Pick another.")
            if name in _REGISTRY and _REGISTRY[name] is not cls:
                raise DefenseRegistryError(
                    f"{cls.__name__}: {name!r} is already registered by {_REGISTRY[name].__name__}.")
            _REGISTRY[name] = cls
            cls.defense_name = name  # the first/last alias used; also what the trust log is labelled with
        return cls

    return deco


def load_plugins(plugin_dir: Path | None = None) -> List[str]:
    """Import every defenses/*.py. Returns a list of error messages (empty when all loaded)."""
    errors: List[str] = []
    d = Path(plugin_dir) if plugin_dir else PLUGIN_DIR
    if not d.is_dir():
        return errors
    for f in sorted(d.glob("*.py")):
        if f.name.startswith("_"):
            continue
        key = str(f.resolve())
        if key in _LOADED_FROM.values():
            continue
        mod_name = f"dynamic_fl_defense_{f.stem}"
        try:
            spec = importlib.util.spec_from_file_location(mod_name, f)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)  # type: ignore[union-attr]
            _LOADED_FROM[mod_name] = key
        except Exception as e:  # report, never hide: the caller decides whether to stop
            sys.modules.pop(mod_name, None)
            errors.append(f"defenses/{f.name}: {type(e).__name__}: {e}")
    return errors


def custom_names() -> List[str]:
    return sorted(_REGISTRY)


def all_known_names() -> frozenset:
    return frozenset(BUILTIN_NAMES) | frozenset(_REGISTRY)


def is_custom(name: str) -> bool:
    return str(name).strip().lower() in _REGISTRY


def get_defense(name: str) -> type:
    return _REGISTRY[str(name).strip().lower()]


def _scalar(text: str) -> Any:
    t = text.strip()
    if t.lower() in {"true", "false"}:
        return t.lower() == "true"
    for cast in (int, float):
        try:
            return cast(t)
        except ValueError:
            pass
    return t


def encode_params(params: Dict[str, Any]) -> str:
    """{'clip_factor': 1.5, 'fast': True} -> 'clip_factor=1.5,fast=true'. No quotes or spaces, because
    Flower's run-config parser rejects quotes inside a string value."""
    out = []
    for k, v in params.items():
        text = str(v).lower() if isinstance(v, bool) else str(v)
        if any(ch in text + str(k) for ch in ' ,="\'\n'):
            raise DefenseRegistryError(f"defense param {k!r}={v!r}: values may not contain spaces, commas, '=' or quotes.")
        out.append(f"{k}={text}")
    return ",".join(out)


def defense_params(run_config: Dict[str, Any]) -> Dict[str, Any]:
    """The free-form parameters of a custom defense.

    Experiment file:  [defense] params = { clip_factor = 1.5 }      (stored as "clip_factor=1.5")
    pyproject.toml:   defense-params = "clip_factor=1.5,mode=fast"  (JSON such as '{"clip_factor": 1.5}' also works)
    """
    raw = run_config.get("defense-params", "") if run_config else ""
    if isinstance(raw, dict):
        return dict(raw)
    raw = str(raw or "").strip()
    if not raw:
        return {}
    if raw.startswith("{"):
        try:
            val = json.loads(raw)
        except ValueError as e:
            raise DefenseRegistryError(f"defense-params is not valid JSON: {e}") from e
        return dict(val)
    out: Dict[str, Any] = {}
    for part in raw.split(","):
        if "=" not in part:
            raise DefenseRegistryError(
                f"defense-params {raw!r}: expected key=value pairs separated by commas, e.g. clip_factor=1.5")
        k, v = part.split("=", 1)
        out[k.strip()] = _scalar(v)
    return out


def build_defense(name: str, run_config: Dict[str, Any], common_kwargs: Dict[str, Any], info: Dict[str, Any],
                  cls: type | None = None):
    """Instantiate a registered class. If it defines `from_run_config(cls, run_config, common_kwargs, info)`
    that is used (so it can read its own parameters); otherwise it is called with the common kwargs."""
    cls = cls or get_defense(name)
    hook = getattr(cls, "from_run_config", None)
    if callable(hook):
        return hook(run_config, common_kwargs, info)
    return cls(**common_kwargs)
