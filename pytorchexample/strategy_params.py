"""Which settings each aggregation strategy reads, and their defaults (single source of truth for validation and docs).

This does not build strategies (server_app.build_strategy does). It only answers, for one strategy name:
  * the canonical name and accepted aliases
  * the run-config keys that strategy actually reads, with default and allowed range
  * whether it uses the shared trust layer, and whether it assumes a number of malicious clients

Authoritative defaults for the shared trust layer stay in `trust_config.py`; the Krum-family assumption is resolved in
`server_app.main()` (see `defense-assumed-malicious-fraction`). They are listed here only as pointers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

TRUST_KEYS = ("trust-level", "trust-aggregation-strength", "trust-min-weight", "trust-warmup-rounds")
BYZANTINE_KEYS = ("num-malicious-nodes", "defense-assumed-malicious-fraction")


@dataclass(frozen=True)
class Param:
    key: str                              # run-config key (as in pyproject [tool.flwr.app.config])
    default: Any                          # value used when the key is left at its default/sentinel
    lo: Optional[float] = None            # inclusive lower bound (None = unbounded)
    hi: Optional[float] = None            # inclusive upper bound
    doc: str = ""
    hi_exclusive: bool = False
    sentinel: Any = None                  # value meaning "use the default / auto" (None = none)


@dataclass(frozen=True)
class StrategySpec:
    name: str
    aliases: Tuple[str, ...] = ()
    params: Tuple[Param, ...] = ()
    trust_layer: bool = False             # uses the shared trust layer (trust_config.py)
    byzantine_assumption: bool = False    # sizes itself from an assumed number of malicious clients
    summary: str = ""
    extra_keys: Tuple[str, ...] = ()      # other keys read (not range-checked here)

    def keys(self) -> List[str]:
        ks = [p.key for p in self.params] + list(self.extra_keys)
        if self.trust_layer:
            ks += list(TRUST_KEYS)
        if self.byzantine_assumption:
            ks += list(BYZANTINE_KEYS)
        return ks


_ADAPT = (Param("eta", 0.1, 0.0, None, "server learning rate"), Param("eta-l", 0.1, 0.0, None, "client learning rate used by the optimiser"),
          Param("tau", 0.001, 0.0, None, "controls adaptivity (degree of adaptation)"))
_BETAS = (Param("beta-1", 0.9, 0.0, 1.0, "first-moment decay", hi_exclusive=True),
          Param("beta-2", 0.99, 0.0, 1.0, "second-moment decay", hi_exclusive=True))

SPECS: Dict[str, StrategySpec] = {s.name: s for s in [
    StrategySpec("fedavg", ("avg",), summary="Plain example-weighted average (no defense)."),
    StrategySpec("fedavgm", ("avgm",), summary="FedAvg with server momentum (Flower defaults; no tunable setting is exposed)."),
    StrategySpec("fedprox", ("prox",), (Param("proximal-mu", None, 0.0, None, "proximal term weight; REQUIRED and > 0 (mu = 0 is plain FedAvg)", sentinel=-1.0),),
                 summary="FedAvg plus a proximal term on the clients. proximal-mu has no default on purpose."),
    StrategySpec("qfedavg", ("qffl",), (Param("q-param", 0.2, 0.0, None, "fairness exponent q"),), summary="q-FedAvg."),
    StrategySpec("fedadagrad", ("adagrad",), _ADAPT, summary="Adaptive server optimiser (Adagrad)."),
    StrategySpec("fedadam", ("adam",), _ADAPT + _BETAS, summary="Adaptive server optimiser (Adam)."),
    StrategySpec("fedyogi", ("yogi",), _ADAPT + _BETAS, summary="Adaptive server optimiser (Yogi)."),
    StrategySpec("fedmedian", ("median",), summary="Coordinate-wise median. No tunable setting, no trust layer, no detection log."),
    StrategySpec("fedtrimmedavg", ("trimmedavg", "trimmed"),
                 (Param("trimmed-beta", 0.2, 0.0, 0.5, "share trimmed from EACH end per coordinate; must exceed the malicious fraction to help", hi_exclusive=True),),
                 summary="Coordinate-wise trimmed mean."),
    StrategySpec("krum", (), byzantine_assumption=True, summary="Selects the single update closest to its neighbours. Assumes f malicious clients."),
    StrategySpec("multikrum", ("multi-krum",), byzantine_assumption=True, extra_keys=("num-nodes-to-select",),
                 summary="Averages the m best Krum-scored updates (m = num-nodes-to-select, 0 = auto). Assumes f malicious clients."),
    StrategySpec("bulyan", (), byzantine_assumption=True,
                 summary="Krum selection followed by a trimmed mean. Needs n >= 4f + 3 clients per round."),
    StrategySpec("foolsgold", ("fools-gold",), trust_layer=True, summary="History-based similarity down-weighting (Sybil defense). No own setting."),
    StrategySpec("flram", ("flram-lite",), (Param("flram-min-score", 0.05, 0.0, 1.0, "lowest reliability score a client can receive"),),
                 trust_layer=True, summary="Multi-signal reliability scoring (norm, direction, sign agreement)."),
    StrategySpec("mab-rfl", ("mabrfl", "mab_rfl"),
                 (Param("mab-rfl-reputation-decay", 0.8, 0.0, 1.0, "weight kept from the previous reputation"),
                  Param("mab-rfl-current-weight", 0.5, 0.0, 1.0, "weight of this round's score in the reputation update"),
                  Param("mab-rfl-min-score", 0.05, 0.0, 1.0, "lowest reputation score a client can receive")),
                 trust_layer=True, summary="Custom reputation-weighted aggregation (MAB-RFL-inspired, not a reimplementation)."),
    StrategySpec("fltrust", ("fl-trust",),
                 (Param("fltrust-root-size", 0, 0, None, "root-set size; 0 = auto (max(500, 30 x classes))", sentinel=0),
                  Param("fltrust-server-epochs", 0, 0, None, "server epochs on the root set; 0 = 1", sentinel=0),
                  Param("fltrust-root-batch-size", 32, 1, None, "root-set batch size"),
                  Param("fltrust-server-lr", None, 0.0, None, "server learning rate on the root set; default = the clients' learning rate")),
                 trust_layer=True, extra_keys=("fltrust-variant",),
                 summary="Cosine trust against a server root update. fltrust-variant = framework (default) | faithful; "
                         "the shared trust settings apply to 'framework' only."),
]}

_ALIASES: Dict[str, str] = {}
for _s in SPECS.values():
    _ALIASES[_s.name] = _s.name
    for _a in _s.aliases:
        _ALIASES[_a] = _s.name


def canonical(name: str) -> Optional[str]:
    """Canonical built-in name for `name` or an alias; None if it is not a built-in (it may be a defenses/ plugin)."""
    return _ALIASES.get(str(name).strip().lower())


def spec_for(name: str) -> Optional[StrategySpec]:
    c = canonical(name)
    return SPECS.get(c) if c else None


def uses_trust_layer(name: str, run_config: Optional[Dict[str, Any]] = None) -> bool:
    """True if the shared trust settings (strength / min weight / warm-up) change this run. FLTrust 'faithful' ignores them."""
    s = spec_for(name)
    if s is None or not s.trust_layer:
        return False
    if s.name == "fltrust" and str((run_config or {}).get("fltrust-variant", "framework")).strip().lower() == "faithful":
        return False
    return True


def applicable_keys(name: str) -> List[str]:
    s = spec_for(name)
    return s.keys() if s else []


def all_strategy_specific_keys() -> Dict[str, List[str]]:
    """run-config key -> strategies that read it (shared trust / Krum keys included)."""
    out: Dict[str, List[str]] = {}
    for s in SPECS.values():
        for k in s.keys():
            out.setdefault(k, []).append(s.name)
    return out


def check_value(p: Param, value: Any) -> Optional[str]:
    """Return an error text if `value` is outside the allowed range of `p`, else None. Sentinels are always accepted."""
    if p.sentinel is not None and value == p.sentinel:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return f"{p.key}={value!r} must be a number"
    if p.lo is not None and v < p.lo:
        return f"{p.key}={value} must be >= {p.lo}"
    if p.hi is not None and (v >= p.hi if p.hi_exclusive else v > p.hi):
        return f"{p.key}={value} must be {'<' if p.hi_exclusive else '<='} {p.hi}"
    return None


def validate_run_config(name: str, run_config: Dict[str, Any]) -> List[str]:
    """Range-check the strategy's own settings that are present in `run_config`. Returns a list of problems."""
    s = spec_for(name)
    if s is None:
        return []
    problems = []
    for p in s.params:
        if p.key in run_config:
            msg = check_value(p, run_config[p.key])
            if msg:
                problems.append(f"{s.name}: {msg}")
    return problems


def resolved_params(name: str, run_config: Dict[str, Any]) -> Dict[str, Any]:
    """The strategy's own settings with defaults filled in (what the strategy is built with). For logging."""
    s = spec_for(name)
    out: Dict[str, Any] = {}
    if s is None:
        return out
    for p in s.params:
        v = run_config.get(p.key, p.default)
        if p.sentinel is not None and v == p.sentinel:
            v = p.default
        out[p.key] = v
    return out
