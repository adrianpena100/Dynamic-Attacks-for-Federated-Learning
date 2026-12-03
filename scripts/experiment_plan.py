"""Turn an experiment TOML into a list of runs. Pure planning: nothing is trained here.

An experiment file has plain sections. Any value written as a LIST becomes a sweep axis, and all
axes are combined (cartesian product). A clean baseline run is added for every combination of the
non-attack axes, so each attacked run has a matching baseline (same data, model, defense, seed).

    [experiment]  name = "try-defenses"   seeds = [1337]   baselines = true
    [data]        dataset = "flwrlabs/femnist"  partitioner = "dirichlet"  alpha = 0.5
    [model]       name = "auto"
    [training]    rounds = 30  clients = 100
    [defense]     name = ["multikrum", "foolsgold"]
    [attack]      preset = ["fixed-alie", "mab-churn"]

Friendly names are translated to the run-config keys of pyproject.toml. Anything not covered can be
set under [advanced.run_config] using the raw pyproject key names.
"""

from __future__ import annotations

import json
import itertools
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pytorchexample import strategy_params  # noqa: E402
from pytorchexample.defense_registry import encode_params  # noqa: E402

try:
    import tomllib  # py3.11+
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore

ROOT = Path(__file__).resolve().parents[1]
PRESET_DIR = ROOT / "experiments" / "presets"

DATA_KEYS = {"dataset": "dataset", "partitioner": "partitioner", "alpha": "dirichlet-alpha",
             "data_seed": "data-seed", "modality": "dataset-modality", "subset": "dataset-subset"}
MODEL_KEYS = {"name": "model"}
TRAINING_KEYS = {"rounds": "num-server-rounds", "clients": "num-total-clients"}
DEFENSE_KEYS = {"name": "strategy", "params": "defense-params",
                # shared trust-weighting settings (defaults live in pytorchexample/trust_config.py)
                "trust_strength": "trust-aggregation-strength", "trust_min_weight": "trust-min-weight",
                "trust_warmup_rounds": "trust-warmup-rounds", "trust_level": "trust-level",
                # what Krum/MultiKrum/Bulyan assume about the threat; fix it so baseline and attacked runs match (audit H10)
                "assumed_malicious_fraction": "defense-assumed-malicious-fraction",
                "fltrust_variant": "fltrust-variant"}
ATTACK_SPECIAL = {"preset": None, "malicious_fraction": "attack-malicious-fraction",
                  "start_round": "attack-window-start-round", "end_round": "attack-window-end-round"}
KNOWN_SECTIONS = {"experiment", "data", "model", "training", "defense", "attack", "advanced"}
NO_ATTACK_NAMES = {"none", "off", "clean"}


@dataclass
class RunSpec:
    label: str
    kind: str                      # "baseline" or "attacked"
    attack: str                    # preset name, or "none"
    strategy: str
    seed: int
    combo_key: str                 # identifies the matching baseline (everything except the attack)
    run_config: Dict[str, Any]
    federation: Optional[str] = None
    federation_config: Optional[str] = None
    tags: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Plan:
    name: str
    source: Path
    runs: List[RunSpec] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    # True = store results in the default database, False = do not, "path" = use that database file.
    database: Any = True
    # False (default): skip the ~45 PNG charts per run, report.html shows everything.
    png_graphs: bool = False
    timeout_minutes: float = 0.0       # 0 = no limit
    retries: int = 0                   # extra attempts for a run that fails or times out
    findings: bool = True              # compare with the knowledge base + ATLAS mapping (no network, no cost)
    agent: bool = False                # optional LLM analysis through the read-only agent tools (PAID; off unless asked)
    agent_model: str = ""              # model id for the agent stage ("" = ANTHROPIC_MODEL from the environment)
    agent_question: str = ""           # question for the agent ("" = a default summary question naming this experiment)

    @property
    def n_attacked(self) -> int:
        return sum(1 for r in self.runs if r.kind == "attacked")

    @property
    def n_baselines(self) -> int:
        return sum(1 for r in self.runs if r.kind == "baseline")


def _load_toml(path: Path) -> Dict[str, Any]:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def load_attack_presets() -> Dict[str, Dict[str, Any]]:
    path = PRESET_DIR / "attacks.toml"
    return {k: {kk: vv for kk, vv in v.items() if kk != "description"} for k, v in _load_toml(path).items()}


def load_defense_defaults() -> Dict[str, Dict[str, Any]]:
    path = PRESET_DIR / "defenses.toml"
    return {k: {kk: vv for kk, vv in v.items() if kk != "description"} for k, v in _load_toml(path).items()}


def allowed_run_config_keys() -> set:
    data = _load_toml(ROOT / "pyproject.toml")
    return set(data.get("tool", {}).get("flwr", {}).get("app", {}).get("config", {}).keys())


# Friendly [attack] names. Anything else in [attack] is passed through as attack-<name> (underscores become
# dashes), so every attack-* key of pyproject.toml is reachable, e.g. churn_fraction, sticky_rounds, layering_mode.
ATTACK_ALIASES = {
    "epsilon": "adaptive_epsilon", "reward_source": "adaptive_reward_source", "metric": "adaptive_metric",
    "goal": "adaptive_goal", "target": "adaptive_target", "patience": "adaptive_patience",
    "window": "adaptive_window", "burn_in_rounds": "adaptive_burn_in_rounds", "min_delta": "adaptive_min_delta",
    "selection": "selection_mode", "layering": "layering_mode", "layers": "layered_attacks",
}


def _encode_pairs(d: Dict[str, Any], what: str) -> str:
    out = []
    for k, v in d.items():
        text = str(v).lower() if isinstance(v, bool) else str(v)
        if any(ch in f"{k}{text}" for ch in ' ,="\'\n'):
            raise ValueError(f"{what}: {k!r}={v!r} may not contain spaces, commas, '=' or quotes")
        out.append(f"{k}={text}")
    return ",".join(out)


def _flatten_params(d: Dict[str, Any]) -> Dict[str, Any]:
    flat: Dict[str, Any] = {}
    for name, sub in d.items():
        if isinstance(sub, dict):
            for p, v in sub.items():
                flat[f"{name}.{p}"] = v
        else:
            flat[str(name)] = sub        # already dotted, e.g. "sign_flip.alpha" = 2.0
    return flat


def _apply_attack_shortcuts(tbl: Dict[str, Any], errors: List[str]) -> None:
    """Rewrite the shortcut keys of an [attack] table in place:
        arms    = ["sign_flip", "alie"]            the attacks the attacker may use (the bandit's arms)
                  [["alie"], ["alie", "sign_flip"]]  a list of arm sets is a sweep axis
        weights = { sign_flip = 1, alie = 3 }      like arms, with sampling weights
        params  = { sign_flip = { alpha = 2.0 } }  strength of individual attacks (a list of tables is an axis)
    They become the run-config keys attack-weights / attack-params (and attack-preset = "custom")."""
    for old, new in ATTACK_ALIASES.items():
        if old in tbl:
            if new in tbl:
                errors.append(f"[attack] sets both {old!r} and {new!r}; use one.")
            tbl[new] = tbl.pop(old)

    def encode_each(value: Any, to_text) -> Any:
        """One setting -> text; a list of settings -> a list of texts (a sweep axis)."""
        is_axis = isinstance(value, list) and value and all(isinstance(x, (list, dict)) for x in value)
        return [to_text(x) for x in value] if is_axis else to_text(value)

    try:
        if "arms" in tbl and "weights" in tbl:
            errors.append("[attack] set either arms or weights, not both.")
            tbl.pop("arms"); tbl.pop("weights")
        if "arms" in tbl:
            def arms_text(v: Any) -> str:
                if not isinstance(v, list) or not v or not all(isinstance(x, str) for x in v):
                    raise ValueError("[attack] arms must be a list of attack names, e.g. [\"sign_flip\", \"alie\"]")
                return _encode_pairs({str(x): 1 for x in v}, "[attack] arms")
            tbl["weights"] = encode_each(tbl.pop("arms"), arms_text)
        if "weights" in tbl:
            def weights_text(v: Any) -> str:
                if isinstance(v, str):
                    return v
                if not isinstance(v, dict) or not v:
                    raise ValueError("[attack] weights must be a table, e.g. { sign_flip = 1, alie = 3 }")
                return _encode_pairs(v, "[attack] weights")
            already_text_axis = isinstance(tbl["weights"], list) and all(isinstance(x, str) for x in tbl["weights"])
            if not already_text_axis:         # a list of strings is a sweep axis that arms already encoded
                tbl["weights"] = encode_each(tbl["weights"], weights_text)
            tbl["preset"] = "custom"          # becomes attack-preset: only the custom preset honours the weights
        if "params" in tbl:
            def params_text(v: Any) -> str:
                if isinstance(v, str):
                    return v
                if not isinstance(v, dict) or not v:
                    raise ValueError("[attack] params must be a table, e.g. { sign_flip = { alpha = 2.0 } }")
                return _encode_pairs(_flatten_params(v), "[attack] params")
            if not (isinstance(tbl["params"], list) and all(isinstance(x, str) for x in tbl["params"])):
                tbl["params"] = encode_each(tbl["params"], params_text)
    except ValueError as ex:
        errors.append(str(ex))


def _as_list(v: Any) -> List[Any]:
    return list(v) if isinstance(v, list) else [v]


def _slug(v: Any) -> str:
    return re.sub(r"[^A-Za-z0-9.+-]+", "-", str(v)).strip("-")


def _map_section(section: str, table: Dict[str, Any], mapping: Dict[str, str], errors: List[str],
                 generic: bool = False) -> Dict[str, Any]:
    """Translate {friendly: value-or-list} to {run-config-key: value-or-list}."""
    out: Dict[str, Any] = {}
    for k, v in table.items():
        if k in mapping:
            out[mapping[k]] = v
        elif generic:
            out[k.replace("_", "-")] = v
        else:
            errors.append(f"[{section}] unknown setting {k!r}. Known: {sorted(mapping)}. "
                          "For anything else use [advanced.run_config].")
    return out


def _build_defense_overrides(raw: Any, strategies: Any, advanced: Dict[str, Any], errors: List[str]) -> Dict[str, Dict[str, Any]]:
    """Per-defense settings from [defense.overrides.<name>], keyed by canonical defense name.

    Each table may only contain settings that defense actually reads (see pytorchexample/strategy_params.py), so one defense's
    setting can never leak into another defense of the same sweep. Values are range-checked here, before any run starts.
    Friendly trust names (trust_strength, trust_min_weight, trust_warmup_rounds, trust_level, assumed_malicious_fraction,
    fltrust_variant) are accepted as well as the raw run-config keys.
    """
    names = [str(s) for s in _as_list(strategies)] if strategies is not None else []
    in_sweep = {strategy_params.canonical(s) or s.lower() for s in names}
    out: Dict[str, Dict[str, Any]] = {}
    if raw and not isinstance(raw, dict):
        errors.append("[defense.overrides] must be a table of per-defense tables, e.g. [defense.overrides.fedtrimmedavg].")
        return out
    friendly = {k: v for k, v in DEFENSE_KEYS.items() if k not in ("name", "params")}
    for dname, tbl in (raw or {}).items():
        canon = strategy_params.canonical(dname) or str(dname).lower()
        if canon not in in_sweep:
            errors.append(f"[defense.overrides.{dname}]: {dname!r} is not one of the defenses of this experiment ({sorted(in_sweep)}).")
            continue
        if not isinstance(tbl, dict):
            errors.append(f"[defense.overrides.{dname}] must be a table of settings.")
            continue
        allowed = set(strategy_params.applicable_keys(canon))
        cfg: Dict[str, Any] = {}
        for k, v in tbl.items():
            key = friendly.get(k, str(k).replace("_", "-"))
            if strategy_params.spec_for(canon) is not None and key not in allowed:
                errors.append(f"[defense.overrides.{dname}]: setting {k!r} is not used by {canon}. "
                              f"{canon} reads: {sorted(allowed) or 'no settings'}.")
                continue
            if isinstance(v, list):
                errors.append(f"[defense.overrides.{dname}]: {k!r} must be a single value (sweep over defenses or seeds, not inside an override).")
                continue
            cfg[key] = v
        errors.extend(f"[defense.overrides.{dname}] {m}" for m in strategy_params.validate_run_config(canon, cfg))
        out[canon] = cfg
    # a strategy-specific key in [advanced.run_config] must be read by at least one defense of the sweep
    owners = strategy_params.all_strategy_specific_keys()
    for k in advanced:
        if k in owners and not (set(owners[k]) & in_sweep):
            errors.append(f"[advanced.run_config] {k!r} is only read by {sorted(owners[k])}, none of which is in this experiment's defenses {sorted(in_sweep)}.")
    return out


def build_plan(path: Path) -> Plan:
    path = Path(path)
    plan = Plan(name=path.stem, source=path)
    try:
        doc = _load_toml(path)
    except Exception as e:
        plan.errors.append(f"Could not read {path}: {e}")
        return plan

    for sec in doc:
        if sec not in KNOWN_SECTIONS:
            plan.errors.append(f"Unknown section [{sec}]. Known: {sorted(KNOWN_SECTIONS)}")

    exp = doc.get("experiment", {})
    plan.name = str(exp.get("name", path.stem))
    seeds = [int(s) for s in _as_list(exp.get("seeds", [1337]))]
    want_baselines = bool(exp.get("baselines", True))
    federation = exp.get("federation") or None
    plan.database = exp.get("database", True)
    plan.png_graphs = bool(exp.get("png_graphs", False))
    for _k in ("findings", "agent"):
        if _k in exp and not isinstance(exp[_k], bool):
            plan.errors.append(f"[experiment] {_k} must be true or false.")
    plan.findings = bool(exp.get("findings", True))
    plan.agent = bool(exp.get("agent", False))
    plan.agent_model = str(exp.get("agent_model", "") or "")
    plan.agent_question = str(exp.get("agent_question", "") or "")
    known_exp = {"name", "seeds", "baselines", "federation", "database", "png_graphs", "timeout_minutes", "retries",
                 "findings", "agent", "agent_model", "agent_question"}
    for k in exp:
        if k not in known_exp:
            plan.errors.append(f"[experiment] unknown setting {k!r}. Known: {sorted(known_exp)}")
    try:
        plan.timeout_minutes = float(exp.get("timeout_minutes", 0) or 0)
        plan.retries = int(exp.get("retries", 0) or 0)
        if plan.timeout_minutes < 0 or plan.retries < 0:
            raise ValueError
    except (TypeError, ValueError):
        plan.errors.append("[experiment] timeout_minutes must be a number >= 0 and retries a whole number >= 0.")
    if not isinstance(plan.database, (bool, str)):
        plan.errors.append("[experiment] database must be true, false, or a path to a .sqlite file.")

    e: List[str] = plan.errors
    base_axes: Dict[str, Any] = {}
    base_axes.update(_map_section("data", doc.get("data", {}), DATA_KEYS, e))
    base_axes.update(_map_section("model", doc.get("model", {}), MODEL_KEYS, e))
    base_axes.update(_map_section("training", doc.get("training", {}), TRAINING_KEYS, e, generic=True))
    defense_tbl = dict(doc.get("defense", {}))
    overrides_raw = defense_tbl.pop("overrides", {})
    defense = _map_section("defense", defense_tbl, DEFENSE_KEYS, e)
    if isinstance(defense.get("defense-params"), dict):       # [defense] params = { ... } -> JSON string
        try:
            defense["defense-params"] = encode_params(defense["defense-params"])
        except Exception as ex:
            e.append(f"[defense] params: {ex}")
            del defense["defense-params"]
    if "strategy" not in defense:
        e.append("[defense] name is required (e.g. name = \"fedmedian\" or a list of defenses).")
    base_axes.update(defense)

    attack_tbl = dict(doc.get("attack", {}))
    presets_raw = attack_tbl.pop("preset", "none")
    _apply_attack_shortcuts(attack_tbl, e)
    attack_extra = _map_section("attack", attack_tbl, {k: v for k, v in ATTACK_SPECIAL.items() if v}, e, generic=True)
    # generic attack keys must carry the attack- prefix
    attack_extra = {(k if k.startswith("attack-") else f"attack-{k}"): v for k, v in attack_extra.items()}

    preset_defs = load_attack_presets()
    defense_defaults = load_defense_defaults()
    attack_names = [str(p) for p in _as_list(presets_raw)]
    for a in attack_names:
        if a.lower() not in NO_ATTACK_NAMES and a not in preset_defs:
            e.append(f"[attack] unknown preset {a!r}. Known: {sorted(preset_defs)} or 'none'.")

    advanced = dict(doc.get("advanced", {}).get("run_config", {}))
    clients = base_axes.get("num-total-clients")
    overrides = _build_defense_overrides(overrides_raw, base_axes.get("strategy"), advanced, e)
    if e:
        return plan

    # Axes = every list-valued key. Attack-section axes do not multiply baselines.
    axis_keys = [k for k, v in base_axes.items() if isinstance(v, list)]
    fixed = {k: v for k, v in base_axes.items() if not isinstance(v, list)}
    attack_axis_keys = [k for k, v in attack_extra.items() if isinstance(v, list)]
    attack_fixed = {k: v for k, v in attack_extra.items() if not isinstance(v, list)}

    combos = list(itertools.product(*[base_axes[k] for k in axis_keys])) if axis_keys else [()]
    attack_combos = list(itertools.product(*[attack_extra[k] for k in attack_axis_keys])) if attack_axis_keys else [()]
    varied_tags = [k for k in axis_keys if k != "strategy"]

    for combo in combos:
        axis_vals = dict(zip(axis_keys, combo))
        cfg_base: Dict[str, Any] = {**fixed, **axis_vals}
        strategy = str(cfg_base["strategy"])
        tags = {k: axis_vals[k] for k in varied_tags}
        tag_txt = "".join(f"__{k.replace('num-server-', '').replace('dirichlet-', '')}{_slug(v)}" for k, v in tags.items())
        # Flower keeps federation settings under "options." in pyproject.toml.
        fed_cfg = f"options.num-supernodes={int(cfg_base['num-total-clients'])}" if "num-total-clients" in cfg_base else None

        for seed in seeds:
            combo_key = "|".join(f"{k}={cfg_base[k]}" for k in sorted(cfg_base)) + f"|seed={seed}|adv={sorted(advanced.items())}"

            def make(label: str, kind: str, attack: str, extra: Dict[str, Any]) -> RunSpec:
                cfg: Dict[str, Any] = dict(cfg_base)
                cfg.update(defense_defaults.get(strategy.lower(), {}))
                cfg["attack-seed"] = seed
                cfg.update(extra)
                cfg.update(advanced)
                cfg.update(overrides.get(strategy_params.canonical(strategy) or strategy.lower(), {}))   # most specific wins
                return RunSpec(label=label, kind=kind, attack=attack, strategy=strategy, seed=seed,
                               combo_key=combo_key, run_config=cfg, federation=federation,
                               federation_config=fed_cfg, tags=tags)

            if want_baselines:
                plan.runs.append(make(f"baseline-clean__{_slug(strategy)}__s{seed}{tag_txt}", "baseline", "none",
                                      {"attack-preset": "off"}))
            for a in attack_names:
                if a.lower() in NO_ATTACK_NAMES:
                    continue
                for acombo in attack_combos:
                    avals = dict(zip(attack_axis_keys, acombo))
                    atag = "".join(f"__atk-{k.replace('attack-', '')}{_slug(v)}" for k, v in avals.items())
                    extra = {**preset_defs[a], **attack_fixed, **avals}
                    if "attack-malicious-fraction" in extra:
                        extra.setdefault("attack-malicious-fraction-mode", "fixed")
                    # An open-ended window unless the user set one (delayed onset = start_round > 0).
                    if "attack-window-start-round" in extra and "attack-window-end-round" not in extra:
                        extra["attack-window-end-round"] = 10 ** 6
                    shown = a + "".join(f" {k.replace('attack-', '')}={v}" for k, v in avals.items())   # e.g. "mab-churn adaptive-epsilon=0.1"
                    plan.runs.append(make(f"{a}__{_slug(strategy)}__s{seed}{tag_txt}{atag}", "attacked", shown, extra))

    # Matched baselines (audit H10): Krum/MultiKrum/Bulyan size themselves from an ASSUMED malicious count. Unless the user set
    # one, give every run of a group (the clean baseline and all its attacked runs) the same assumed fraction, taken from the
    # largest attack fraction in the group. Without this a clean baseline assumes 0 and runs a different defense.
    groups: Dict[str, List[RunSpec]] = {}
    for r in plan.runs:
        groups.setdefault(r.combo_key, []).append(r)
    for grp in groups.values():
        if any(int(r.run_config.get("num-malicious-nodes", 0) or 0) > 0
               or float(r.run_config.get("defense-assumed-malicious-fraction", -1) or -1) >= 0 for r in grp):
            continue
        fracs = [float(r.run_config["attack-malicious-fraction"]) for r in grp
                 if r.kind == "attacked" and "attack-malicious-fraction" in r.run_config]
        if fracs:
            for r in grp:
                r.run_config["defense-assumed-malicious-fraction"] = max(fracs)
                r.run_config["defense-assumed-malicious-origin"] = "experiment-auto"

    # Labels must be unique (they become folder names).
    seen: Dict[str, int] = {}
    for r in plan.runs:
        seen[r.label] = seen.get(r.label, 0) + 1
    for lab, n in seen.items():
        if n > 1:
            plan.errors.append(f"Duplicate run label {lab!r} ({n}x). Two settings expand to the same run.")

    # Every key must be overridable in pyproject.toml, otherwise Flower rejects the run mid-sweep.
    allowed = allowed_run_config_keys()
    bad = sorted({k for r in plan.runs for k in r.run_config if k not in allowed})
    for k in bad:
        plan.errors.append(f"Setting {k!r} is not declared in pyproject.toml [tool.flwr.app.config], so it cannot be overridden.")

    if clients is not None and not isinstance(clients, list) and int(clients) < 2:
        plan.errors.append("[training] clients must be at least 2.")
    return plan


def fmt_value(v: Any) -> str:
    """Format a value the way Flower's --run-config expects (TOML syntax)."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    return '"' + str(v).replace('"', '\\"') + '"'


def run_config_string(cfg: Dict[str, Any]) -> str:
    return " ".join(f"{k}={fmt_value(v)}" for k, v in cfg.items())


def summarize(plan: Plan) -> str:
    strategies = sorted({r.strategy for r in plan.runs})
    attacks = sorted({r.attack for r in plan.runs if r.kind == "attacked"})
    seeds = sorted({r.seed for r in plan.runs})
    lines = [
        f"Experiment : {plan.name}   ({plan.source})",
        f"Defenses   : {', '.join(strategies)}",
        f"Attacks    : {', '.join(attacks) or 'none (clean runs only)'}",
        f"Seeds      : {seeds}",
        f"Total runs : {len(plan.runs)}  ({plan.n_attacked} attacked + {plan.n_baselines} clean baselines)",
    ]
    return "\n".join(lines)
