"""The one place that defines the shared trust-weighting settings (audit H2).

Used by the trust-weighted defenses that share the processing layer `_effective_trust_weights` in
`server_app.py`: FoolsGold, FLRAM, MAB-RFL-inspired and FLTrust (and plugin defenses built on
`WeightedDefense`, which pass through the same helper).

What the three settings mean (see `_effective_trust_weights`):
    effective = (1 - strength) + strength * raw_score        # blend with a plain-average weight of 1
    effective = max(min_weight, effective)  if effective > 0 # floor (an exact 0 stays 0, so hard exclusion remains possible)
    rounds <= warmup_rounds: every client gets weight 1.0    # the defense is OFF for those rounds
The processed weight is then multiplied by the client's example count and normalised across clients.

Precedence (lowest to highest), the same order everywhere:
    1. SHARED_DEFAULTS below
    2. DEFENSE_DEFAULTS[<defense>] below (empty today: no defense needs its own value)
    3. `trust-level` ("weak" | "medium" | "full"): a named legacy bundle, for reproducing older sweeps
    4. explicit `trust-aggregation-strength` / `trust-min-weight` / `trust-warmup-rounds`
       (experiment `[defense]`/`[advanced.run_config]`, `--run-config`, or a value you edit in pyproject.toml)
A key left at its sentinel (-1.0 / -1) means "not set" and falls through to the lower layers.

Why the shared warmup default is 0, not 3 (the researcher proposed 3 for evaluation):
    * FLRAM and FLTrust are stateless (scores come from the current round only), so they need no history.
    * FoolsGold and MAB-RFL accumulate their history/reputation from round 1 regardless of warmup;
      warmup does not build any state, it only switches the defense's output off.
    * A warmup of N therefore gives attackers N rounds of plain FedAvg treatment, which is the opposite of what a
      defense is for, and it silently hides early attacks from the comparison.
    The old value is still available as `trust-level = "full"` (1.0 / 0.0 / 3) and the previous pyproject
    default as `trust-level = "weak"` (0.15 / 0.75 / 5).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Mapping

SHARED_DEFAULTS: Dict[str, float] = {"strength": 1.0, "min_weight": 0.0, "warmup_rounds": 0}

# Defense-specific overrides of the shared defaults. Deliberately empty: add an entry only with a documented reason.
DEFENSE_DEFAULTS: Dict[str, Dict[str, float]] = {}

# Named bundles that reproduce earlier behaviour (run_thesis_sweep.sh --trust-level, and the old pyproject default).
LEGACY_LEVELS: Dict[str, Dict[str, float]] = {
    "weak": {"strength": 0.15, "min_weight": 0.75, "warmup_rounds": 5},
    "medium": {"strength": 0.6, "min_weight": 0.3, "warmup_rounds": 3},
    "full": {"strength": 1.0, "min_weight": 0.0, "warmup_rounds": 3},
}

# run-config key -> settings field
KEYS = {
    "trust-aggregation-strength": "strength",
    "trust-min-weight": "min_weight",
    "trust-warmup-rounds": "warmup_rounds",
}


@dataclass(frozen=True)
class TrustSettings:
    strength: float
    min_weight: float
    warmup_rounds: int
    level: str = ""                       # the named legacy level, if one was used
    sources: Mapping[str, str] = None     # field -> "shared default" | "defense default" | "trust-level" | "explicit"

    def as_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["sources"] = dict(self.sources or {})
        return d


def _is_unset(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == "" or value.strip() == "-1"
    try:
        return float(value) < 0
    except (TypeError, ValueError):
        return False          # a non-numeric explicit value is an error below, not "unset"


def resolve_trust_settings(run_config: Mapping[str, Any], defense: str = "") -> TrustSettings:
    """Resolve strength / min_weight / warmup_rounds for one run. Invalid values raise ValueError."""
    values: Dict[str, float] = dict(SHARED_DEFAULTS)
    sources = {k: "shared default" for k in values}

    for k, v in DEFENSE_DEFAULTS.get(str(defense).strip().lower(), {}).items():
        values[k] = v
        sources[k] = "defense default"

    level = str(run_config.get("trust-level", "") or "").strip().lower()
    if level:
        if level not in LEGACY_LEVELS:
            raise ValueError(f"trust-level={level!r} must be one of {sorted(LEGACY_LEVELS)} (or empty)")
        for k, v in LEGACY_LEVELS[level].items():
            values[k] = v
            sources[k] = "trust-level"

    for key, field in KEYS.items():
        raw = run_config.get(key, -1)
        if _is_unset(raw):
            continue
        try:
            num = float(raw)
        except (TypeError, ValueError):
            raise ValueError(f"{key}={raw!r} must be a number") from None
        values[field] = num
        sources[field] = "explicit"

    if not 0.0 <= values["strength"] <= 1.0:
        raise ValueError(f"trust-aggregation-strength must be between 0 and 1, got {values['strength']}")
    if not 0.0 <= values["min_weight"] <= 1.0:
        raise ValueError(f"trust-min-weight must be between 0 and 1, got {values['min_weight']}")
    if values["warmup_rounds"] != int(values["warmup_rounds"]) or values["warmup_rounds"] < 0:
        raise ValueError(f"trust-warmup-rounds must be a whole number >= 0, got {values['warmup_rounds']}")

    return TrustSettings(
        strength=float(values["strength"]),
        min_weight=float(values["min_weight"]),
        warmup_rounds=int(values["warmup_rounds"]),
        level=level,
        sources=sources,
    )
