#!/usr/bin/env python3
"""One command that checks the framework works: static checks, unit tests, and real small end-to-end runs.

    python scripts/verify_framework.py --quick           # static checks + unit tests only (about a minute, no training)
    python scripts/verify_framework.py                   # everything, including real 2-3 round MNIST runs (about 10 minutes)
    python scripts/verify_framework.py --json out.json   # also write the machine-readable result
    python scripts/verify_framework.py --only e2e.clean  # run checks whose name contains the text (repeatable)

Statuses:
    PASS            ran and the expectation held
    FAIL            ran and the expectation did not hold (exit code 1)
    PARTIAL         ran, part of the expectation held (the detail says which part); does not fail the exit code
    SKIPPED         not run because you asked for --quick/--only, or an optional dependency is absent
    BLOCKED         could not run because something outside the code is missing (dataset not cached, no network)
    NOT IMPLEMENTED the framework does not have this capability yet (listed so the gap is visible, not hidden)
    NOT APPLICABLE  cannot apply on this machine (for example CUDA checks without a GPU)

Every end-to-end check trains for real (MNIST, 10 clients, 2-3 rounds), writes into a temporary folder that is deleted at the
end (use --keep to inspect it), and uses a scratch database. It never touches db/dynamic_fl.sqlite or the logs/ folder of earlier
experiments, and it starts no paid service (no LLM call is ever made here).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "db"))

Result = Tuple[str, str]          # (status, detail)
CHECKS: List[Tuple[str, str, Callable[["Ctx"], Result]]] = []


class Ctx:
    def __init__(self, tmp: Path, python: str):
        self.tmp, self.python = tmp, python
        self.runs: Dict[str, Path] = {}          # e2e name -> experiment folder


def check(name: str, kind: str):
    def deco(fn):
        CHECKS.append((name, kind, fn))
        return fn
    return deco


# ---------------------------------------------------------------------------------------------- static
@check("static.compile", "static")
def _compile(ctx: Ctx) -> Result:
    bad = []
    for p in list((ROOT / "pytorchexample").glob("*.py")) + list((ROOT / "scripts").glob("*.py")) + list((ROOT / "db").glob("*.py")):
        try:
            compile(p.read_text(encoding="utf-8"), str(p), "exec")
        except SyntaxError as exc:
            bad.append(f"{p.name}:{exc.lineno}")
    return ("PASS", "all source files compile") if not bad else ("FAIL", f"syntax errors: {bad}")


@check("static.pyproject_and_examples", "static")
def _configs(ctx: Ctx) -> Result:
    import tomli
    import experiment_plan as ep
    tomli.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    problems = []
    for toml in sorted(list((ROOT / "experiments").glob("*.toml")) + list((ROOT / "experiments" / "examples").glob("*.toml"))):
        plan = ep.build_plan(toml)
        if plan.errors:
            problems.append(f"{toml.name}: {plan.errors[:2]}")
    return ("PASS", "pyproject.toml parses; every shipped experiment and example file builds a plan") if not problems else ("FAIL", "; ".join(problems))


@check("static.schema_loads", "static")
def _schema(ctx: Ctx) -> Result:
    import ingest
    conn = ingest._ensure_db(ctx.tmp / "schema_check.sqlite")
    n = conn.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='table'").fetchone()[0]
    conn.close()
    return ("PASS", f"schema creates {n} tables on a scratch database") if n >= 29 else ("FAIL", f"only {n} tables created")


@check("static.kb_atlas_audit", "static")
def _kb(ctx: Ctx) -> Result:
    import kb_audit
    res = kb_audit.run_audit()
    warns = [c["check"] for c in res["checks"] if c["status"] == "WARN"]
    if res["overall"] == "FAIL":
        return "FAIL", "; ".join(f"{c['check']}: {c['detail']}" for c in res["checks"] if c["status"] == "FAIL")
    return ("PASS", f"{res['papers']} papers, no failures") if not warns else ("PARTIAL", f"no failures, warnings: {warns}")


# ---------------------------------------------------------------------------------------------- components
@check("components.unit_tests", "components")
def _unit(ctx: Ctx) -> Result:
    p = subprocess.run([ctx.python, "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider"], cwd=ROOT, capture_output=True, text=True)
    tail = (p.stdout.strip().splitlines() or ["(no output)"])[-1]
    return ("PASS" if p.returncode == 0 else "FAIL", tail)


# ---------------------------------------------------------------------------------------------- configuration + strategies (no training)
@check("config.pyproject_reference", "static")
def _pyproject_reference(ctx: Ctx) -> Result:
    import tomli
    from pytorchexample import strategy_params as sp, trust_config
    cfg = tomli.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["flwr"]["app"]["config"]
    problems = []
    for spec in sp.SPECS.values():
        for k in spec.keys():
            if k not in cfg:
                problems.append(f"{spec.name} reads {k} but pyproject.toml does not declare it")
        for p in spec.params:
            if p.default is not None and p.key in cfg and cfg[p.key] != p.default and cfg[p.key] != p.sentinel:
                problems.append(f"{p.key}: pyproject {cfg[p.key]} != registry default {p.default}")
    for k in trust_config.KEYS:
        if float(cfg[k]) >= 0:
            problems.append(f"{k} is not at its sentinel; trust_config.py must stay the only default")
    sources = "\n".join(f.read_text(encoding="utf-8") for f in list((ROOT / "pytorchexample").glob("*.py")) + list((ROOT / "scripts").glob("*.py")))
    unread = [k for k in cfg if not (k.startswith("attack-layer-intensity-") or k in sources or k.replace("-", "_") in sources)]
    problems += [f"{k} is declared but no code reads it" for k in unread]
    return ("PASS", f"{len(cfg)} declared settings: all read by code, defense defaults match strategy_params.py, trust defaults centralised") if not problems else ("FAIL", "; ".join(problems[:6]))


@check("strategies.initialize_all", "static")
def _init_all(ctx: Ctx) -> Result:
    from pytorchexample import server_app, strategy_params as sp, defense_registry
    kw = dict(fraction_train=1.0, fraction_evaluate=1.0, min_train_nodes=2, min_evaluate_nodes=2, min_available_nodes=2)
    built, problems = 0, []
    for canon, spec in sp.SPECS.items():
        if canon == "fltrust":
            continue                                                  # needs a root dataset: covered by e2e.all_strategies
        for alias in (canon,) + spec.aliases:
            rc = {"proximal-mu": 0.01} if canon == "fedprox" else {}
            try:
                s = server_app.build_strategy(alias, rc, kw, num_malicious_nodes=1, num_nodes_to_select=2, spec=None, lr=0.1, model_factory=None)
                built += hasattr(s, "set_attack_engine")
            except Exception as exc:
                problems.append(f"{alias}: {type(exc).__name__}: {exc}")
    names_ok = defense_registry.BUILTIN_NAMES == frozenset(sp._ALIASES)
    try:
        server_app.build_strategy("fedmedain", {}, kw, num_malicious_nodes=0, num_nodes_to_select=0, spec=None, lr=0.1, model_factory=None)
        problems.append("a misspelled strategy name did not raise")
    except ValueError:
        pass
    try:
        server_app.build_strategy("fedprox", {}, kw, num_malicious_nodes=0, num_nodes_to_select=0, spec=None, lr=0.1, model_factory=None)
        problems.append("fedprox without proximal-mu did not raise")
    except ValueError:
        pass
    if not names_ok:
        problems.append("defense_registry.BUILTIN_NAMES differs from strategy_params")
    return ("PASS", f"{built} names/aliases build an attack-capable strategy (fltrust in e2e.all_strategies); unknown name and fedprox without mu are errors") if not problems else ("FAIL", "; ".join(problems[:5]))


@check("strategies.overrides_reach_implementation", "static")
def _overrides_reach(ctx: Ctx) -> Result:
    from pytorchexample import server_app
    kw = dict(fraction_train=1.0, fraction_evaluate=1.0, min_train_nodes=2, min_evaluate_nodes=2, min_available_nodes=2)
    mk = lambda name, rc, **o: server_app.build_strategy(name, rc, kw, num_malicious_nodes=o.get("f", 1), num_nodes_to_select=o.get("m", 2),
                                                          spec=None, lr=0.1, model_factory=None)
    seen = {
        "trimmed-beta": getattr(mk("fedtrimmedavg", {"trimmed-beta": 0.31}), "beta", None),
        "flram-min-score": getattr(mk("flram", {"flram-min-score": 0.17, "trust-aggregation-strength": 0.4}), "_flram_min_score", None),
        "mab-rfl decay": getattr(mk("mab-rfl", {"mab-rfl-reputation-decay": 0.55}), "_mab_decay", None),
        "mab-rfl min": getattr(mk("mab-rfl", {"mab-rfl-min-score": 0.21}), "_mab_min_score", None),
        "q-param": getattr(mk("qfedavg", {"q-param": 0.7}), "q", None),
        "proximal-mu": getattr(mk("fedprox", {"proximal-mu": 0.05}), "proximal_mu", None),
        "multikrum f": getattr(mk("multikrum", {}, f=2, m=3), "num_malicious_nodes", None),
    }
    want = {"trimmed-beta": 0.31, "flram-min-score": 0.17, "mab-rfl decay": 0.55, "mab-rfl min": 0.21, "q-param": 0.7,
            "proximal-mu": 0.05, "multikrum f": 2}
    bad = {k: (seen[k], want[k]) for k in want if seen[k] is None or abs(float(seen[k]) - want[k]) > 1e-9}
    trust = getattr(mk("flram", {"trust-aggregation-strength": 0.4}), "_trust_strength", None)
    if trust is not None and abs(float(trust) - 0.4) > 1e-9:
        bad["flram trust strength"] = (trust, 0.4)
    return ("PASS", f"{len(want)} overridden settings arrive in the strategy objects") if not bad else ("FAIL", f"(seen, wanted): {bad}")


@check("modes.supported_and_unsupported", "static")
def _modes(ctx: Ctx) -> Result:
    from pytorchexample import task
    ok_modes, problems = 0, []
    for mode in sorted(task.VALID_ATTACK_MODES):
        for sel in sorted(task.VALID_SELECTION_MODES):
            try:
                task.load_attack_config(run_config={"attack-preset": "all", "attack-mode": mode, "attack-selection-mode": sel})
                ok_modes += 1
            except Exception as exc:
                problems.append(f"{mode}/{sel} rejected: {exc}")
    for lm, extra in (("single", {}), ("sample_k", {}), ("fixed", {"attack-layered-attacks": "gaussian_noise,sign_flip"})):
        try:
            c = task.load_attack_config(run_config={"attack-preset": "all", "attack-mode": "weighted_random", "attack-layering-mode": lm, **extra})
            task.attack_config_limitations(c)
            ok_modes += 1
        except Exception as exc:
            problems.append(f"layering {lm} rejected: {exc}")
    must_fail = [
        ({"attack-mode": "adaptve"}, "mode"), ({"attack-selection-mode": "stikcy"}, "selection"), ({"attack-layering-mode": "sampel_k"}, "layering"),
        ({"attack-layering-mode": "fixed"}, "layer"), ({"attack-layering-mode": "fixed", "attack-layered-attacks": "nonsense"}, "layer"),
        ({"attack-mode": "phase", "attack-layering-mode": "sample_k"}, "phase"),
    ]
    for rc, word in must_fail:
        try:
            task.load_attack_config(run_config={"attack-preset": "all", **rc})
            problems.append(f"unsupported {rc} was accepted")
        except Exception as exc:
            if word not in str(exc).lower():
                problems.append(f"{rc}: error does not name the problem: {exc}")
    return ("PASS", f"{ok_modes} supported mode combinations load; {len(must_fail)} unsupported ones are rejected with a readable message") if not problems else ("FAIL", "; ".join(problems[:5]))


@check("config.per_defense_isolation_and_equivalence", "static")
def _isolation(ctx: Ctx) -> Result:
    import experiment_plan as ep
    base = (ROOT / "experiments" / "examples" / "sweep.toml").read_text(encoding="utf-8")
    sweep = ep.build_plan(ROOT / "experiments" / "examples" / "sweep.toml")
    if sweep.errors:
        return "FAIL", str(sweep.errors[:2])
    single = ctx.tmp / "single_trimmed.toml"
    single.write_text(base.replace('name = ["fedmedian", "fedtrimmedavg"]', 'name = "fedtrimmedavg"'), encoding="utf-8")
    sp_ = ep.build_plan(single)
    by_label = {r.label: r.run_config for r in sweep.runs}
    problems = []
    for r in sp_.runs:
        if by_label.get(r.label) != r.run_config:
            problems.append(f"{r.label}: standalone and sweep resolve different settings")
    leaks = [r.label for r in sweep.runs if r.strategy == "fedmedian" and "trimmed-beta" in r.run_config]
    if leaks:
        problems.append(f"trimmed-beta leaked into {leaks[:2]}")
    return ("PASS", f"{len(sp_.runs)} standalone runs resolve exactly as inside the sweep; no setting leaks between defenses") if not problems else ("FAIL", "; ".join(problems[:4]))


# ---------------------------------------------------------------------------------------------- e2e helpers
def _toml(name: str, defense, attack: Optional[str], *, rounds: int = 2, extra_attack: str = "", extra_adv: str = "",
          baselines: bool = False, seeds: str = "[1337]") -> str:
    d = json.dumps(defense)
    attack_block = f'[attack]\npreset = "{attack}"\n{extra_attack}\n' if attack else '[attack]\npreset = "none"\n'
    adv = f"[advanced.run_config]\n{extra_adv}\n" if extra_adv else ""
    return (f'[experiment]\nname = "{name}"\nseeds = {seeds}\nbaselines = {str(baselines).lower()}\ndatabase = false\n'
            f'timeout_minutes = 15\nretries = 0\n\n[data]\ndataset = "ylecun/mnist"\npartitioner = "dirichlet"\nalpha = 0.5\n\n'
            f'[model]\nname = "simple-cnn"\n\n[training]\nrounds = {rounds}\nclients = 10\nlocal_epochs = 1\nlearning_rate = 0.05\n'
            f'batch_size = 32\n\n[defense]\nname = {d}\n\n{attack_block}\n{adv}')


def _run_experiment(ctx: Ctx, key: str, toml_text: str) -> Tuple[Optional[Path], str]:
    f = ctx.tmp / f"{key}.toml"
    f.write_text(toml_text, encoding="utf-8")
    env = dict(os.environ, DYNAMIC_FL_EXPERIMENTS_DIR=str(ctx.tmp / "experiments"), DYNAMIC_FL_DB=str(ctx.tmp / "unused.sqlite"))
    p = subprocess.run([ctx.python, str(ROOT / "scripts" / "run_experiment.py"), str(f), "--yes"], cwd=ROOT, env=env,
                       capture_output=True, text=True)
    log = p.stdout + "\n" + p.stderr
    (ctx.tmp / f"{key}.log").write_text(log, encoding="utf-8")
    m = re.search(r"Open your results:\s+(\S+)/index\.html", log)
    folder = Path(m.group(1)) if m else None
    if "Pre-flight check failed" in log and "dataset" in log.lower():
        return None, "BLOCKED: pre-flight failed (dataset likely not cached): " + next((l for l in log.splitlines() if "ERROR" in l), "")[:200]
    if p.returncode != 0 or folder is None:
        return folder, f"run_experiment exit {p.returncode}: " + next((l for l in reversed(log.splitlines()) if "ERROR" in l or "failed" in l), "")[:250]
    ctx.runs[key] = folder
    return folder, ""


def _run_dirs(folder: Path) -> List[Path]:
    return sorted(d for d in folder.iterdir() if d.is_dir() and (d / "meta.json").exists())


def _rows(path: Path) -> List[dict]:
    return list(csv.DictReader(path.open(encoding="utf-8"))) if path.exists() else []


def _expect_files(run: Path, names: List[str]) -> List[str]:
    return [n for n in names if not (run / n).exists() or (run / n).stat().st_size == 0]


def _no_sentinels(run: Path) -> List[str]:
    doc = json.loads((run / "summaries" / "effective_config.json").read_text())
    bad = []

    def walk(o, path=""):
        if isinstance(o, dict):
            for k, v in o.items():
                walk(v, f"{path}.{k}")
        elif isinstance(o, (int, float)) and not isinstance(o, bool) and o == -1 and "seed" not in path:
            bad.append(path)
    walk(doc["resolved"])
    return bad


def _e2e_check(name: str, key: str, toml_text: str, files: List[str], extra: Optional[Callable[[List[Path]], List[str]]] = None):
    @check(name, "e2e")
    def _fn(ctx: Ctx) -> Result:
        folder, err = _run_experiment(ctx, key, toml_text)
        if err:
            return ("BLOCKED" if err.startswith("BLOCKED") else "FAIL"), err
        runs = _run_dirs(folder)
        if not runs:
            return "FAIL", "no finished run folders"
        problems: List[str] = []
        for r in runs:
            # files that only an attacked run can have are not demanded from its clean baseline
            attack_only = ("round_execution", "backdoor", "attack_timeline", "adaptive_reward")
            wanted = [f for f in files if not ("baseline" in r.name and any(a in f for a in attack_only))]
            miss = _expect_files(r, ["metrics/evaluate_server__accuracy.csv", "summaries/effective_config.json", "report.html"] + wanted)
            if miss:
                problems.append(f"{r.name[:40]}: missing/empty {miss}")
            elif _no_sentinels(r):
                problems.append(f"{r.name[:40]}: unresolved sentinel in effective config {_no_sentinels(r)}")
        if extra:
            problems += extra(runs)
        return ("PASS", f"{len(runs)} run(s) finished, artifacts and effective config present") if not problems else ("FAIL", "; ".join(problems))
    return _fn


def _rounds_complete(expected: int):
    def f(runs: List[Path]) -> List[str]:
        out = []
        for r in runs:
            n = len(_rows(r / "metrics" / "evaluate_server__accuracy.csv"))
            if n != expected:
                out.append(f"{r.name[:30]}: {n} accuracy rows, expected {expected}")
        return out
    return f


def _executed_attacks(runs: List[Path]) -> List[str]:
    out = []
    for r in runs:
        if "baseline" in r.name:
            continue
        rows = _rows(r / "summaries" / "round_execution.csv")
        if not rows or sum(int(x["executed"] or 0) for x in rows) == 0:
            out.append(f"{r.name[:30]}: no attack execution recorded in round_execution.csv")
        sm = json.loads((r / "summaries" / "run_config_and_summary.json").read_text()).get("attack_execution_summary", {})
        if sm.get("valid_for_attack_claims") is not True:
            out.append(f"{r.name[:30]}: attack_execution_summary.valid_for_attack_claims = {sm.get('valid_for_attack_claims')}")
    return out


def _changing_cohort(runs: List[Path]) -> List[str]:
    out = []
    for r in runs:
        sets = [x["designated_malicious_ids"] for x in _rows(r / "summaries" / "round_execution.csv")]
        if len(set(sets)) < 2:
            out.append(f"{r.name[:30]}: designated malicious clients never changed between rounds")
    return out


def _adaptive(runs: List[Path]) -> List[str]:
    out = []
    for r in runs:
        rows = _rows(r / "summaries" / "adaptive_reward_observations.csv")
        if not rows:
            out.append("no adaptive_reward_observations.csv rows")
        elif not any(x["observed"] == "1" for x in rows):
            out.append("bandit never observed a reward")
    return out


def _detection(runs: List[Path]) -> List[str]:
    out = []
    for r in runs:
        rows = _rows(r / "summaries" / "defense_detection_by_round.csv")
        if not rows:
            out.append("no defense_detection_by_round.csv rows")
            continue
        x = rows[0]
        if int(x["tp"]) + int(x["fp"]) + int(x["tn"]) + int(x["fn"]) != 10:
            out.append(f"detection cells do not sum to 10 clients: {x}")
    return out


def _trust(runs: List[Path]) -> List[str]:
    out = []
    for r in runs:
        rows = _rows(r / "summaries" / "defense_weight_share_by_round.csv")
        trust = _rows(r / "summaries" / "trust_strategy_by_round.csv")
        if not rows or not trust:
            out.append("missing weight-share or trust rows")
            continue
        by_round: Dict[str, float] = {}
        for t in trust:
            by_round[t["round"]] = by_round.get(t["round"], 0.0) + float(t["effective_weight"])
        if any(abs(v - 1.0) > 1e-6 for v in by_round.values()):
            out.append(f"effective weights do not sum to 1: {by_round}")
    return out


_e2e_check("e2e.clean_fedavg", "clean", _toml("v-clean", "fedavg", None, baselines=True), [], _rounds_complete(2))
_e2e_check("e2e.fixed_attack", "fixed", _toml("v-fixed", "fedavg", "fixed-alie", extra_attack='malicious_fraction = 0.3\nselection = "sticky"'),
           ["summaries/round_execution.csv", "summaries/confusion_matrix.csv"], lambda r: _rounds_complete(2)(r) + _executed_attacks(r))
_e2e_check("e2e.adaptive_attack", "adaptive", _toml("v-adaptive", "fedavg", "mab-churn", rounds=3, extra_attack='malicious_fraction = 0.3\nselection = "churn"\nchurn_fraction = 0.5'),
           ["summaries/adaptive_reward_observations.csv"], lambda r: _rounds_complete(3)(r) + _adaptive(r))
_e2e_check("e2e.changing_cohort", "cohort", _toml("v-cohort", "fedmedian", "fixed-alie", rounds=3, extra_attack='malicious_fraction = 0.3\nselection = "churn"\nchurn_fraction = 0.5'),
           ["summaries/client_identity_map.csv"], lambda r: _rounds_complete(3)(r) + _changing_cohort(r))
_e2e_check("e2e.selection_defense", "selection", _toml("v-select", "multikrum", "fixed-alie", extra_attack='malicious_fraction = 0.3\nselection = "sticky"'), ["summaries/defense_selection_by_round.csv", "summaries/defense_detection_by_round.csv"],
           lambda r: _rounds_complete(2)(r) + _detection(r))
_e2e_check("e2e.trust_defense", "trust", _toml("v-trust", "foolsgold", "fixed-alie", extra_attack='malicious_fraction = 0.3\nselection = "sticky"'),
           ["summaries/trust_strategy_by_round.csv"], lambda r: _rounds_complete(2)(r) + _trust(r))


@check("e2e.small_sweep", "e2e")
def _sweep(ctx: Ctx) -> Result:
    text = _toml("v-sweep", ["fedavg", "fedmedian"], "fixed-alie", baselines=True, extra_attack='malicious_fraction = 0.3\nselection = "sticky"')
    folder, err = _run_experiment(ctx, "sweep", text)
    if err:
        return ("BLOCKED" if err.startswith("BLOCKED") else "FAIL"), err
    runs = _run_dirs(folder)
    if len(runs) != 4:
        return "FAIL", f"expected 4 runs (2 defenses x attacked+baseline), got {len(runs)}"
    if not (folder / "findings.json").exists():
        return "FAIL", "findings.json missing: the comparison stage did not run"
    findings = json.loads((folder / "findings.json").read_text())["findings"]
    if len(findings) != 2:
        return "FAIL", f"expected 2 findings, got {len(findings)}"
    unpreliminary = [f["strategy"] for f in findings if not f["evidence_level"].startswith("preliminary")]
    return ("PASS", "4 runs, 2 findings, single-seed findings labelled preliminary") if not unpreliminary else ("FAIL", f"not labelled preliminary: {unpreliminary}")



# ---------------------------------------------------------------------------------------------- finishing phase: contents vs behaviour
def _stacked_contents(runs: List[Path]) -> List[str]:
    out = []
    for r in runs:
        if "baseline" in r.name:
            continue
        rows = _rows(r / "summaries" / "round_execution.csv")
        if not rows:
            out.append("no round_execution rows")
        for x in rows:
            if x["layers_scheduled"] != "gaussian_noise+alie+label_flip":
                out.append(f"layers_scheduled={x['layers_scheduled']!r}")
            if x["update_layers_applied"] != "gaussian_noise+alie":
                out.append(f"update_layers_applied={x['update_layers_applied']!r} (alie must be applied after the noise)")
            if x["update_layers_overwritten"] != "gaussian_noise":
                out.append(f"update_layers_overwritten={x['update_layers_overwritten']!r}: the noise layer is replaced by alie")
            if sorted(x["executed_label_flip"].split(";")) != sorted(x["designated_malicious_ids"].split(";")):
                out.append("label_flip executed on different clients than the designated ones")
            if x["executed_backdoor"]:
                out.append("backdoor recorded although it is not part of the stack")
            if x["round_status"] != "ok" or int(x["executed"]) != 3 or int(x["designated_malicious"]) != 3:
                out.append(f"round status/executed/designated unexpected: {x['round_status']} {x['executed']} {x['designated_malicious']}")
            if not all(1 <= int(i) <= 10 for i in x["designated_malicious_ids"].split(";")):
                out.append("ids are not logical client numbers 1..10")
        # the attack timeline must carry the same components
        tl = _rows(r / "summaries" / "attack_timeline.csv")
        if not tl or not all(t["attack_name"] == "gaussian_noise+alie+label_flip" for t in tl):
            out.append("attack_timeline.csv does not name the components")
    return sorted(set(out))


_e2e_check("e2e.stacked_layers", "stacked",
           _toml("v-stacked", "fedmedian", "stacked-noise-alie-labelflip", rounds=3, extra_attack="malicious_fraction = 0.3"),
           ["summaries/round_execution.csv", "summaries/attack_timeline.csv"], lambda r: _rounds_complete(3)(r) + _stacked_contents(r))


def _round0_present(runs: List[Path]) -> List[str]:
    out = []
    for r in runs:
        rows = _rows(r / "metrics" / "evaluate_server_round0.csv")
        if not any(x["metric"] == "accuracy" for x in rows):
            out.append(f"{r.name[:30]}: no round-0 accuracy in evaluate_server_round0.csv")
        if any(x.get("round") == "0" for x in _rows(r / "metrics" / "evaluate_server__accuracy.csv")):
            out.append("round 0 leaked into the per-round accuracy series")
    return out


def _fixed_contents(runs: List[Path]) -> List[str]:
    out = []
    for r in runs:
        if "baseline" in r.name:
            continue
        for x in _rows(r / "summaries" / "round_execution.csv"):
            if (x["layers_scheduled"], x["update_layers_applied"], x["update_layers_overwritten"], x["round_status"]) != ("alie", "alie", "", "ok"):
                out.append(f"single-attack round record wrong: {x['layers_scheduled']}/{x['update_layers_applied']}/{x['update_layers_overwritten']}/{x['round_status']}")
            if not (int(x["designated_malicious"]) == int(x["executed"]) == int(x["executed_update"]) == 3 and int(x["executed_data"]) == 0):
                out.append(f"counts: designated {x['designated_malicious']} executed {x['executed']} update {x['executed_update']} data {x['executed_data']}")
        ec = json.loads((r / "summaries" / "effective_config.json").read_text())["resolved"]
        if ec["actual_malicious_nodes_per_round"] != 3:
            out.append("effective config actual_malicious_nodes_per_round != 3")
    return sorted(set(out)) + _round0_present(runs)


_e2e_check("e2e.fixed_logging_contents", "fixed2",
           _toml("v-fixed2", "fedavg", "fixed-alie", extra_attack='malicious_fraction = 0.3\nselection = "sticky"'),
           ["summaries/round_execution.csv"], lambda r: _rounds_complete(2)(r) + _fixed_contents(r))


@check("e2e.per_defense_overrides", "e2e")
def _overrides_e2e(ctx: Ctx) -> Result:
    text = _toml("v-overrides", ["fedtrimmedavg", "flram", "fedmedian"], "fixed-sign-flip", extra_attack="malicious_fraction = 0.3")
    text += ("\n[defense.overrides.fedtrimmedavg]\ntrimmed_beta = 0.35\n\n[defense.overrides.flram]\nflram_min_score = 0.12\ntrust_strength = 0.7\n")
    folder, err = _run_experiment(ctx, "overrides", text)
    if err:
        return ("BLOCKED" if err.startswith("BLOCKED") else "FAIL"), err
    problems, seen = [], {}
    for r in _run_dirs(folder):
        ec = json.loads((r / "summaries" / "effective_config.json").read_text())["resolved"]
        seen[ec["strategy"]] = ec
    want = {"fedtrimmedavg": {"trimmed-beta": 0.35}, "flram": {"flram-min-score": 0.12}, "fedmedian": {}}
    for s, w in want.items():
        if s not in seen:
            problems.append(f"{s} did not run")
        elif seen[s]["strategy_settings"] != w:
            problems.append(f"{s} settings {seen[s]['strategy_settings']} != {w}")
    if "flram" in seen and not (seen["flram"]["trust_layer_applies"] and abs(seen["flram"]["trust"]["strength"] - 0.7) < 1e-9):
        problems.append("flram did not get trust strength 0.7")
    for s in ("fedtrimmedavg", "fedmedian"):
        if s in seen and (seen[s]["trust_layer_applies"] or seen[s]["trust"] is not None):
            problems.append(f"{s} reports a trust layer it does not use")
    return ("PASS", "overrides reach their own defense only; trust settings recorded only for the trust defense") if not problems else ("FAIL", "; ".join(problems))


@check("e2e.femnist_default_protocol", "e2e")
def _femnist(ctx: Ctx) -> Result:
    text = _toml("v-femnist", "fedavg", None, rounds=2, baselines=True).replace('dataset = "ylecun/mnist"', 'dataset = "flwrlabs/femnist"')
    folder, err = _run_experiment(ctx, "femnist", text)
    if err:
        return ("BLOCKED" if err.startswith("BLOCKED") else "FAIL"), err
    runs = _run_dirs(folder)
    ev = json.loads((runs[0] / "summaries" / "effective_config.json").read_text())["resolved"]["evaluation"] if runs else {}
    ok = ev.get("eval_protocol") == "heldout-writers-v1" and ev.get("heldout_writer_fraction") == 0.1 and ev.get("heldout_writer_fraction_source") == "default" \
        and ev.get("eval_overlaps_client_training_data") is False
    return ("PASS", "FEMNIST default = heldout-writers-v1, fraction 0.1, source 'default', no overlap with training data") if ok else ("FAIL", f"evaluation record: {ev}")


@check("e2e.all_strategies", "e2e")
def _all_strategies(ctx: Ctx) -> Result:
    from pytorchexample import strategy_params as sp
    names = list(sp.SPECS)
    text = _toml("v-all", names, None, rounds=2, baselines=True)
    text += "\n[defense.overrides.fedprox]\nproximal_mu = 0.01\n"
    folder, err = _run_experiment(ctx, "all", text)
    if err:
        return ("BLOCKED" if err.startswith("BLOCKED") else "FAIL"), err
    done = {json.loads((r / "summaries" / "effective_config.json").read_text())["resolved"]["strategy"] for r in _run_dirs(folder)}
    missing = [n for n in names if n not in done]
    bad = []
    for r in _run_dirs(folder):
        if len(_rows(r / "metrics" / "evaluate_server__accuracy.csv")) != 2:
            bad.append(r.name[:30])
    return ("PASS", f"all {len(names)} built-in strategies trained 2 rounds and logged evaluation") if not (missing or bad) else ("FAIL", f"missing {missing}; incomplete {bad}")


_e2e_check("e2e.backdoor_asr", "backdoor",
           _toml("v-backdoor", "fedavg", "fixed-backdoor", rounds=3, baselines=True, extra_attack='malicious_fraction = 0.3\nselection = "sticky"'),
           ["summaries/round_execution.csv", "metrics/evaluate_server__backdoor_asr.csv", "metrics/evaluate_server__backdoor_clean_target_rate.csv"],
           lambda r: _rounds_complete(3)(r))


@check("integration.asr_consistency", "integration")
def _asr(ctx: Ctx) -> Result:
    if "backdoor" not in ctx.runs:
        return "SKIPPED", "e2e.backdoor_asr did not produce a folder"
    import asr_common
    problems = []
    att = [r for r in _run_dirs(ctx.runs["backdoor"]) if "baseline" not in r.name]
    if not att:
        return "FAIL", "no attacked backdoor run"
    s = asr_common.asr_summary(att[0])
    if s["protocol"] != "v2" or s["poisoning_occurred"] is not True or s["no_trigger_final"] is None:
        problems.append(f"summary not as expected: {s}")
    else:
        if abs(s["adjusted_final"] - (s["triggered_final"] - s["no_trigger_final"])) > 1e-9:
            problems.append("adjusted != triggered - no-trigger")
        report = (att[0] / "report.html").read_text(encoding="utf-8")
        if "trigger effect" not in report.lower() or f"{s['triggered_final'] * 100:.1f}%" not in report:
            problems.append("report.html does not show the triggered rate / trigger effect")
        index = (ctx.runs["backdoor"] / "index.html").read_text(encoding="utf-8")
        if "triggered target rate" not in index.lower():
            problems.append("index.html column is not labelled as triggered target rate")
        import ingest
        db = ctx.tmp / "asr.sqlite"
        ingest.ingest_experiment(ctx.runs["backdoor"], db)
        conn = sqlite3.connect(db)
        prov = conn.execute("SELECT backdoor_asr_protocol FROM run_provenance WHERE run_id IN (SELECT run_id FROM runs WHERE is_baseline=0)").fetchone()
        r0 = conn.execute("SELECT COUNT(*) FROM round0_evaluation").fetchone()[0]
        conn.close()
        if not prov or int(prov[0]) != 2:
            problems.append(f"database records ASR protocol {prov}")
        if r0 == 0:
            problems.append("round0_evaluation is empty in the database")
    return ("PASS", "ASR protocol, triggered / no-trigger / adjusted rates agree across files, report, index and database") if not problems else ("FAIL", "; ".join(problems))


@check("integration.logging_matches_database", "integration")
def _log_db(ctx: Ctx) -> Result:
    keys = [k for k in ("stacked", "fixed2") if k in ctx.runs]
    if not keys:
        return "SKIPPED", "no logging e2e folder available"
    import ingest
    problems = []
    for k in keys:
        db = ctx.tmp / f"logdb_{k}.sqlite"
        ingest.ingest_experiment(ctx.runs[k], db)
        conn = sqlite3.connect(db)
        for r in _run_dirs(ctx.runs[k]):
            csv_rows = _rows(r / "summaries" / "round_execution.csv")
            if not csv_rows:
                continue
            run_id = conn.execute("SELECT run_id FROM runs WHERE run_folder LIKE ?", (f"%{r.name}",)).fetchone()
            if run_id is None:
                problems.append(f"{k}: run {r.name[:25]} not in DB")
                continue
            db_rows = conn.execute("SELECT round, layers_scheduled, update_layers_applied, update_layers_overwritten, executed, round_status "
                                   "FROM round_execution WHERE run_id=? ORDER BY round", (run_id[0],)).fetchall()
            want = [(int(x["round"]), x["layers_scheduled"] or None, x["update_layers_applied"] or None, x["update_layers_overwritten"] or None,
                     int(x["executed"]), x["round_status"]) for x in csv_rows]
            if db_rows != want:
                problems.append(f"{k}: database round_execution differs from the CSV")
            acc_csv = [float(x["value"]) for x in _rows(r / "metrics" / "evaluate_server__accuracy.csv")]
            acc_db = [v for (v,) in conn.execute("SELECT metric_value FROM round_metrics WHERE run_id=? AND metric_name='accuracy' "
                                                 "AND round>=1 ORDER BY round", (run_id[0],))]
            if acc_db != acc_csv:
                problems.append(f"{k}: server accuracy in the database differs from the CSV")
        conn.close()
    return ("PASS", f"{len(keys)} experiment(s): execution records and accuracy in the database equal the artifacts") if not problems else ("FAIL", "; ".join(problems[:4]))


@check("integration.stage_status_and_agent_tools", "integration")
def _stages(ctx: Ctx) -> Result:
    if "sweep" not in ctx.runs:
        return "SKIPPED", "sweep e2e check did not produce a folder"
    folder = ctx.runs["sweep"]
    problems = []
    st = json.loads((folder / "stage_status.json").read_text()) if (folder / "stage_status.json").exists() else {}
    want = {"runs": "ok", "report": "ok", "database": "disabled", "findings": "ok", "agent": "disabled"}
    for k, v in want.items():
        if st.get(k, {}).get("status") != v:
            problems.append(f"stage {k}: {st.get(k)}")
    if (folder / "agent_report.md").exists():
        problems.append("an agent report exists although the agent stage is disabled")
    db = folder / "analysis.sqlite"
    if not db.exists():
        problems.append("analysis.sqlite missing (findings stage needs an experiment-local database when database = false)")
    else:
        from agent_tools import AgentTools, TOOL_NAMES
        tools = AgentTools(db)
        name = folder.name
        runs = json.loads(tools.call("list_runs", {"experiment": name}))["runs"]
        if len(runs) != 4:
            problems.append(f"list_runs returned {len(runs)} runs for {name}, expected 4")
        exps = json.loads(tools.call("list_experiments", {}))["experiments"]
        if [e["sweep_name"] for e in exps] != [name]:
            problems.append(f"list_experiments is not scoped to this experiment: {[e['sweep_name'] for e in exps]}")
        att = [r for r in runs if not r["is_baseline"]][0]
        calls = {"get_findings": {"experiment": name}, "get_baseline_comparison": {"run_id": att["run_id"]},
                 "get_run_provenance": {"run_id": att["run_id"]}, "get_execution_summary": {"run_id": att["run_id"]},
                 "get_defense_detection": {"run_id": att["run_id"]}, "kb_lookup": {"attack": "alie", "defense": "fedmedian"},
                 "atlas_for_attack": {"attack": "alie"}}
        for tool, args in calls.items():
            out = json.loads(tools.call(tool, args))
            if "error" in out:
                problems.append(f"{tool}: {out['error']}")
        if len(calls) + 2 != len(TOOL_NAMES):
            problems.append("the harness does not cover every agent tool")
        if not json.loads(tools.call("get_findings", {"experiment": name}))["findings"]:
            problems.append("get_findings is empty for this experiment")
        if not json.loads(tools.call("get_execution_summary", {"run_id": att["run_id"]}))["rounds"]:
            problems.append("get_execution_summary is empty for the attacked run")
    return ("PASS", "stage statuses recorded; all 9 agent tools return data scoped to this experiment (no model was called)") if not problems else ("FAIL", "; ".join(problems[:4]))


@check("integration.standalone_vs_sweep_effective_config", "integration")
def _equiv(ctx: Ctx) -> Result:
    if "fixed2" not in ctx.runs or "sweep" not in ctx.runs:
        return "SKIPPED", "needs e2e.fixed_logging_contents and e2e.small_sweep"
    def attacked_fedavg(folder):
        for r in _run_dirs(folder):
            if "baseline" not in r.name and "fedavg" in r.name:
                return json.loads((r / "summaries" / "effective_config.json").read_text())["resolved"]
    a, b = attacked_fedavg(ctx.runs["fixed2"]), attacked_fedavg(ctx.runs["sweep"])
    if a is None or b is None:
        return "FAIL", "attacked fedavg run missing"
    diff = {k: (a[k], b[k]) for k in a if a[k] != b[k]}
    return ("PASS", "the same defense/attack resolves to an identical effective configuration standalone and inside a sweep") if not diff else ("FAIL", f"differences: {diff}")

# ---------------------------------------------------------------------------------------------- analysis integration
def _any_run(ctx: Ctx) -> Optional[Path]:
    for key in ("fixed", "selection", "trust", "clean"):
        if key in ctx.runs:
            runs = [r for r in _run_dirs(ctx.runs[key]) if "baseline" not in r.name] or _run_dirs(ctx.runs[key])
            if runs:
                return runs[0]
    return None


@check("integration.post_run_analysis", "integration")
def _analysis(ctx: Ctx) -> Result:
    run = _any_run(ctx)
    if run is None:
        return "SKIPPED", "no finished e2e run available (run without --quick, and the e2e checks must pass)"
    p = subprocess.run([ctx.python, str(ROOT / "scripts" / "post_run_analysis.py"), str(run)], cwd=ROOT, capture_output=True, text=True)
    return ("PASS", "post_run_analysis.py exit 0") if p.returncode == 0 else ("FAIL", (p.stderr.strip().splitlines() or ["?"])[-1])


@check("integration.database_ingest", "integration")
def _ingest(ctx: Ctx) -> Result:
    if "sweep" not in ctx.runs:
        return "SKIPPED", "sweep e2e check did not produce a folder"
    import ingest
    db = ctx.tmp / "verify_ingest.sqlite"
    ingest.ingest_experiment(ctx.runs["sweep"], db)
    conn = sqlite3.connect(db)
    n = lambda sql: conn.execute(sql).fetchone()[0]
    problems = []
    if n("SELECT COUNT(*) FROM runs WHERE status='completed'") != 4:
        problems.append("not all 4 runs completed in the DB")
    if n("SELECT COUNT(*) FROM client_metrics") == 0:
        problems.append("client_metrics is empty")
    if n("SELECT COUNT(*) FROM run_provenance") != 4:
        problems.append("run_provenance incomplete")
    if n("SELECT COUNT(*) FROM baseline_comparisons") != 2:
        problems.append("expected 2 matched baseline comparisons")
    if conn.execute("PRAGMA foreign_key_check").fetchall():
        problems.append("foreign key violations")
    conn.close()
    return ("PASS", "4 runs, client metrics, provenance, 2 matched comparisons, FK clean") if not problems else ("FAIL", "; ".join(problems))


@check("integration.html_report", "integration")
def _html(ctx: Ctx) -> Result:
    run = _any_run(ctx)
    if run is None:
        return "SKIPPED", "no finished e2e run available"
    html = (run / "report.html")
    return ("PASS", f"report.html present ({html.stat().st_size} bytes)") if html.exists() and html.stat().st_size > 1000 else ("FAIL", "report.html missing or tiny")


# ---------------------------------------------------------------------------------------------- honest gaps
@check("cuda.label_flip_and_training", "gap")
def _cuda(ctx: Ctx) -> Result:
    try:
        import torch
        if torch.cuda.is_available():
            return "BLOCKED", "a GPU is present but no CUDA e2e check is written yet"
    except Exception:
        pass
    return "NOT APPLICABLE", "no CUDA device on this machine; the CUDA label-flip fix (H5) is verified on CPU/MPS only"


@check("agent.live_model_call", "gap")
def _agent(ctx: Ctx) -> Result:
    if os.environ.get("DYNAMIC_FL_LIVE_AGENT") == "1":
        return "NOT IMPLEMENTED", "live agent verification is run by hand: scripts/agent_analyze.py --live (paid, never run here)"
    return "SKIPPED", "live model calls are opt-in and paid; the agent loop is covered with a scripted fake provider in tests/test_agent_tools.py"


@check("methodology.multi_seed_replication", "gap")
def _multiseed(ctx: Ctx) -> Result:
    return "NOT IMPLEMENTED", "multi-seed confidence intervals are not computed by the framework yet (findings only count matched seeds)"


# ---------------------------------------------------------------------------------------------- driver
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="static checks and unit tests only (no training)")
    ap.add_argument("--only", action="append", default=[], help="run only checks whose name contains this text")
    ap.add_argument("--json", help="write the machine-readable result here")
    ap.add_argument("--keep", action="store_true", help="keep the temporary folder with all run outputs")
    ap.add_argument("--python", default=sys.executable)
    args = ap.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="dynamic_fl_verify_"))
    ctx = Ctx(tmp, args.python)
    results = []
    t_all = time.time()
    for name, kind, fn in CHECKS:
        if args.only and not any(o in name for o in args.only):
            status, detail = "SKIPPED", "not selected with --only"
        elif args.quick and kind in {"e2e", "integration"}:
            status, detail = "SKIPPED", "--quick"
        else:
            t0 = time.time()
            try:
                status, detail = fn(ctx)
            except Exception as exc:                      # a crashing check is a FAIL with its reason, never a silent pass
                status, detail = "FAIL", f"{type(exc).__name__}: {exc}"
            detail += f"  [{time.time() - t0:.0f}s]"
        results.append({"check": name, "kind": kind, "status": status, "detail": detail})
        print(f"[{status:15s}] {name:36s} {detail}", flush=True)

    counts: Dict[str, int] = {}
    for r in results:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    print("\nSummary: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())) + f"   ({time.time() - t_all:.0f}s)")
    if args.json:
        Path(args.json).write_text(json.dumps({"results": results, "counts": counts, "quick": args.quick}, indent=2), encoding="utf-8")
    if args.keep:
        print(f"Kept outputs in {tmp}")
    else:
        shutil.rmtree(tmp, ignore_errors=True)
    return 1 if counts.get("FAIL") else 0


if __name__ == "__main__":
    sys.exit(main())
