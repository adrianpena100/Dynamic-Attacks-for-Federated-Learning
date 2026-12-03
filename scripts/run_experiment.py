#!/usr/bin/env python3
"""Run an experiment TOML: expand it into runs, check them, run them, and build the reports.

Usage:
  ./run.sh experiments/quick-test.toml            (the usual way)
  python scripts/run_experiment.py experiments/quick-test.toml --dry-run

Steps: (1) plan the runs, (2) pre-flight check every run, (3) show the run count and ask before big
sweeps, (4) run each one with the same runner as a single run, (5) write report.html per run and one
index.html for the whole experiment under logs/experiments/<name>__<timestamp>/.

Resume an interrupted experiment: --resume logs/experiments/<folder>  (finished runs are skipped).
"""

from __future__ import annotations

import argparse
import os
import csv
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Tuple, Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import experiment_plan as ep  # noqa: E402

CONFIRM_ABOVE = 12  # ask before launching more runs than this (unless --yes)
CSV_COLS = ["label", "kind", "attack", "strategy", "seed", "combo_key", "status", "folder", "seconds"]


class RunFailed(RuntimeError):
    """A run did not produce usable results. Carries its folder so the log is kept, not lost."""

    def __init__(self, message: str, run_dir: str = ""):
        super().__init__(message)
        self.run_dir = run_dir


def _existing_dir(text: str) -> Path | None:
    """A real folder, or None. Path("") is "." (the current directory), which must never be moved."""
    text = (text or "").strip()
    if not text:
        return None
    p = Path(text)
    return p if p.is_dir() else None


def preflight_all(plan: ep.Plan) -> List[str]:
    """Run the same checks as ./run.sh --preflight on every distinct run config. Returns error lines."""
    import preflight  # heavy import (torch); only needed here

    problems: List[str] = []
    seen = set()
    for r in plan.runs:
        key = json.dumps(r.run_config, sort_keys=True, default=str) + str(r.federation_config)
        if key in seen:
            continue
        seen.add(key)
        fed_over = {}
        if r.federation_config:
            k, v = r.federation_config.split("=", 1)
            fed_over[k.split(".")[-1]] = v    # "options.num-supernodes" -> "num-supernodes"
        res = preflight.analyze(dict(r.run_config), r.federation, fed_over)
        for e in res["errors"]:
            problems.append(f"{r.label}: {e}")
        for w in res["warnings"]:
            line = f"{r.label}: {w}"
            if line not in plan.warnings:
                plan.warnings.append(line)
    return problems


def _stop_process_tree(pid: int, grace: float = 10.0) -> None:
    """Stop a process and every descendant (Flower, Ray workers). Flower puts itself in its own process
    group, so killing the group is not enough: descendants are collected first, while the parent still
    exists. Only processes descended from `pid` are touched, never another experiment that may be running."""
    import psutil
    try:
        root = psutil.Process(pid)
        procs = root.children(recursive=True) + [root]
    except psutil.NoSuchProcess:
        return
    for p in procs:
        try:
            p.terminate()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(procs, timeout=grace)
    for p in alive:
        try:
            p.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(alive, timeout=5)


def run_one(spec: ep.RunSpec, png_graphs: bool = False, timeout_s: float = 0.0) -> str:
    """Run one spec through the normal runner. Returns the run directory it produced, or raises.

    timeout_s > 0 stops a run that takes longer than that (it is then reported as failed, and the
    experiment moves on)."""
    cmd = [sys.executable, str(ROOT / "scripts" / "run_simulation_and_log.py"),
           "--project-root", str(ROOT), "--print-log-dir"]
    if not png_graphs:
        cmd.append("--no-png")     # report.html replaces the ~45 PNG charts per run
    if spec.federation:
        cmd += ["--federation", spec.federation]
    if spec.federation_config:
        cmd += ["--federation-config", spec.federation_config]
    cmd += ["--run-config", ep.run_config_string(spec.run_config)]
    # stdout carries only the run directory; live logs go to stderr (shown in the terminal).
    # A timeout or Ctrl-C stops this run's whole process tree (and nothing else).
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, cwd=ROOT)
    timed_out = False
    try:
        out, _ = proc.communicate(timeout=timeout_s or None)
    except subprocess.TimeoutExpired:
        timed_out = True
        _stop_process_tree(proc.pid)
        out, _ = proc.communicate()
    except BaseException:           # Ctrl-C or any error in this script: do not leave the run orphaned
        _stop_process_tree(proc.pid)
        raise
    lines = [ln.strip() for ln in (out or "").splitlines() if ln.strip()]
    run_dir = lines[-1] if lines else ""
    if timed_out:
        raise RunFailed(f"timed out after {timeout_s / 60:.1f} minutes and was stopped", run_dir)

    if proc.returncode != 0:
        raise RunFailed(f"runner exited with code {proc.returncode}", run_dir)
    if not run_dir or not Path(run_dir).is_dir():
        raise RunFailed("runner did not report a run folder", run_dir)
    if not (Path(run_dir) / "metrics" / "evaluate_server__accuracy.csv").exists():
        log = Path(run_dir) / "stdout.log"
        tail = ""
        if log.exists():
            nonempty = [ln.strip() for ln in log.read_text(errors="replace").splitlines() if ln.strip()]
            tail = nonempty[-1][:200] if nonempty else ""
        raise RunFailed(f"no accuracy metrics were written. Last log line: {tail!r}", run_dir)
    return run_dir


def store_in_database(plan: ep.Plan, root: Path) -> Tuple[str, str]:
    """Put the finished runs into the results database. A problem here never discards the logs. Returns (status, detail)."""
    sys.path.insert(0, str(ROOT / "db"))
    try:
        import ingest
        db_path = None if plan.database is True else (ROOT / str(plan.database))
        target = db_path or ingest.DB_PATH
        ingest.ingest_experiment(root, db_path)
        print(f"Stored in database: {target}")
        return "ok", str(target)
    except Exception as e:
        print(f"WARNING: could not store results in the database ({type(e).__name__}: {e}). "
              f"The logs in {root} are intact. Retry with: ./run.sh {plan.source} --resume {root} --stages-only", file=sys.stderr)
        return "failed", f"{type(e).__name__}: {e}"


def compute_findings(plan: ep.Plan, root: Path) -> Tuple[str, str]:
    """Compare this experiment with the knowledge base and the stored results; write findings.json.

    With database = false the comparison runs on a throw-away database, so it still sees the
    knowledge base but has no history from earlier experiments. A problem here never discards the logs.
    """
    sys.path.insert(0, str(ROOT / "db"))
    try:
        import compare
        import ingest
        if plan.database:
            db_path = ROOT / str(plan.database) if plan.database is not True else ingest.DB_PATH
        else:
            # database = false: an experiment-local database (never the results database), rebuilt every time.
            db_path = root / "analysis.sqlite"
            if db_path.exists():
                db_path.unlink()
            ingest.ingest_experiment(root, db_path)
        import sqlite3
        conn = sqlite3.connect(str(db_path))
        conn.execute("PRAGMA foreign_keys = ON")
        row = conn.execute("SELECT sweep_id FROM sweeps WHERE sweep_name = ?", (root.name,)).fetchone()
        if row is None:
            raise RuntimeError("experiment is not in the database yet")
        findings = compare.compare_sweep(conn, row[0], write=True)   # the experiment-local database (database = false) needs them too, for the agent tools
        kb = dict(conn.execute("SELECT key, value FROM kb_meta").fetchall())
        conn.commit()
        conn.close()
        (root / "findings.json").write_text(
            json.dumps({"experiment": root.name, "knowledge_base": kb, "findings": findings}, indent=2, default=str),
            encoding="utf-8")
        print(f"Compared with the knowledge base: {len(findings)} finding(s) -> {root / 'findings.json'}")
        return "ok", f"{len(findings)} finding(s)"
    except Exception as e:
        print(f"WARNING: could not compare with the knowledge base ({type(e).__name__}: {e}). "
              f"The logs in {root} are intact.", file=sys.stderr)
        return "failed", f"{type(e).__name__}: {e}"


def run_agent_stage(plan: ep.Plan, root: Path) -> Tuple[str, str]:
    """Optional, PAID model analysis through the read-only agent tools. Off unless [experiment] agent = true.

    It never runs without an API key and model id (status 'skipped', nothing is charged), and a failure never touches the
    results. The agent reads the experiment's own database (the results database, or analysis.sqlite when database = false)
    and is told the exact experiment name, so its tools are scoped to this experiment."""
    if not plan.agent:
        return "disabled", "[experiment] agent = false"
    model = plan.agent_model or os.environ.get("ANTHROPIC_MODEL", "")
    if not os.environ.get("ANTHROPIC_API_KEY") or not model:
        return "skipped", "needs ANTHROPIC_API_KEY and a model ([experiment] agent_model or ANTHROPIC_MODEL); nothing was called"
    sys.path.insert(0, str(ROOT / "db"))
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import ingest
        import agent_analyze
        from agent_tools import AgentTools
        db_path = (ROOT / str(plan.database) if plan.database is not True else ingest.DB_PATH) if plan.database else root / "analysis.sqlite"
        question = plan.agent_question or (
            f"Summarise experiment '{root.name}': for each defense and attack, the accuracy drop against the matched clean baseline, "
            "the number of seeds, the caveats, and what the knowledge base says. Use only this experiment.")
        if root.name not in question:
            question = f"(Experiment name: '{root.name}'.) " + question
        result = agent_analyze.run_agent(agent_analyze.AnthropicProvider(model), AgentTools(Path(db_path)), question)
        (root / "agent_report.md").write_text(result["answer"] + "\n", encoding="utf-8")
        (root / "agent_tool_calls.json").write_text(json.dumps(result["tool_calls"], indent=2, default=str), encoding="utf-8")
        return "ok", f"{result['steps']} step(s) -> agent_report.md"
    except BaseException as e:           # SystemExit from a missing package counts too; results stay untouched
        return "failed", f"{type(e).__name__}: {e}"


def write_stage_status(root: Path, stages: Dict[str, Dict[str, str]]) -> None:
    (root / "stage_status.json").write_text(json.dumps(stages, indent=2), encoding="utf-8")
    print("\nStages:")
    for name, s in stages.items():
        print(f"  {name:<10} {s['status']:<9} {s['detail']}")


def read_done(csv_path: Path) -> Dict[str, Dict[str, str]]:
    if not csv_path.exists():
        return {}
    with csv_path.open(newline="", encoding="utf-8") as f:
        return {r["label"]: r for r in csv.DictReader(f)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", help="Path to an experiment .toml")
    ap.add_argument("--dry-run", action="store_true", help="Show the plan and run count, then stop")
    ap.add_argument("--yes", "-y", action="store_true", help=f"Do not ask before launching more than {CONFIRM_ABOVE} runs")
    ap.add_argument("--resume", default=None, help="Existing experiment folder to continue (finished runs are skipped)")
    ap.add_argument("--skip-preflight", action="store_true")
    ap.add_argument("--stages-only", action="store_true",
                    help="With --resume: run nothing, only redo the downstream stages (database, findings, index.html) for the "
                         "runs that already finished. Use it to retry a failed stage without retraining.")
    args = ap.parse_args()
    if args.stages_only and not args.resume:
        print("--stages-only needs --resume <experiment folder>", file=sys.stderr)
        return 1

    plan = ep.build_plan(Path(args.experiment))
    if plan.errors:
        print("Experiment file has problems:", file=sys.stderr)
        for e in plan.errors:
            print(f"  ERROR: {e}", file=sys.stderr)
        return 1

    if not args.skip_preflight:
        problems = preflight_all(plan)
        if problems:
            print("Pre-flight check failed. Nothing was run:", file=sys.stderr)
            for p in problems:
                print(f"  ERROR: {p}", file=sys.stderr)
            return 1

    print(ep.summarize(plan))
    for w in plan.warnings:
        print(f"  WARNING: {w}")
    if args.dry_run:
        print("\nRuns that would be launched:")
        for i, r in enumerate(plan.runs, 1):
            print(f"  {i:>3}. {r.label}   [{r.kind}]")
        print("\n(dry run, nothing was executed)")
        return 0

    if len(plan.runs) > CONFIRM_ABOVE and not args.yes:
        if not sys.stdin.isatty():
            print(f"\n{len(plan.runs)} runs is more than {CONFIRM_ABOVE}. Re-run with --yes to confirm.", file=sys.stderr)
            return 1
        if input(f"\nLaunch {len(plan.runs)} runs? [y/N] ").strip().lower() not in {"y", "yes"}:
            print("Cancelled.")
            return 1

    if args.resume:
        root = Path(args.resume).resolve()
        if not root.is_dir():
            print(f"--resume folder not found: {root}", file=sys.stderr)
            return 1
    else:
        stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
        # DYNAMIC_FL_EXPERIMENTS_DIR lets a caller (scripts/verify_framework.py) keep experiment folders isolated.
        base = Path(os.environ.get("DYNAMIC_FL_EXPERIMENTS_DIR") or ROOT / "logs" / "experiments")
        root = base / f"{plan.name}__{stamp}"
        root.mkdir(parents=True, exist_ok=True)
        shutil.copy(plan.source, root / "experiment.toml")
    runs_csv = root / "runs.csv"
    done = read_done(runs_csv)
    if not runs_csv.exists():
        with runs_csv.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(CSV_COLS)

    import generate_experiment_html as gx
    import generate_html_report as gr

    rows: List[Dict[str, Any]] = [dict(r, seed=int(r["seed"])) for r in done.values()]
    failures = 0
    interrupted = False
    try:
        for i, spec in enumerate(plan.runs, 1):
            if args.stages_only:
                continue
            if spec.label in done and done[spec.label]["status"] == "ok":
                print(f"[{i}/{len(plan.runs)}] skip (already finished): {spec.label}")
                continue
            print(f"\n[{i}/{len(plan.runs)}] {spec.label}", flush=True)
            t0 = time.time()
            status, folder = "ok", ""
            try:
                run_dir = None
                for attempt in range(plan.retries + 1):
                    try:
                        run_dir = Path(run_one(spec, png_graphs=plan.png_graphs,
                                               timeout_s=plan.timeout_minutes * 60))
                        break
                    except RunFailed as rf:
                        if attempt >= plan.retries:
                            raise
                        print(f"  Attempt {attempt + 1} failed ({rf}). Retrying "
                              f"({plan.retries - attempt} left).", file=sys.stderr)
                        fd = _existing_dir(rf.run_dir)
                        if fd is not None:    # keep the failed attempt's log, never delete it
                            shutil.move(str(fd), str(root / f"{spec.label}__FAILED_attempt{attempt + 1}__{fd.name}"))
                folder = f"{spec.label}__{run_dir.name}"
                shutil.move(str(run_dir), str(root / folder))
                try:
                    gr.write_report(root / folder)
                except Exception as e:  # report problems are visible, but never discard a finished run
                    print(f"  WARNING: report.html failed for {folder}: {type(e).__name__}: {e}", file=sys.stderr)
            except KeyboardInterrupt:
                raise
            except Exception as e:
                status = f"failed: {e}"
                failures += 1
                # Keep the failed run's folder (its stdout.log says why) inside the experiment.
                failed_dir = _existing_dir(getattr(e, "run_dir", ""))
                if failed_dir is not None:
                    folder = f"{spec.label}__FAILED__{failed_dir.name}"
                    shutil.move(str(failed_dir), str(root / folder))
                    print(f"  Log kept in: {root / folder / 'stdout.log'}", file=sys.stderr)
                print(f"  ERROR: {spec.label} {status}", file=sys.stderr)
            row = {"label": spec.label, "kind": spec.kind, "attack": spec.attack, "strategy": spec.strategy,
                   "seed": spec.seed, "combo_key": spec.combo_key, "status": status, "folder": folder,
                   "seconds": f"{time.time() - t0:.0f}"}
            with runs_csv.open("a", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=CSV_COLS).writerow(row)
            rows = [r for r in rows if r["label"] != spec.label] + [row]
    except KeyboardInterrupt:
        interrupted = True
        print("\nInterrupted. Writing the summary for the runs that finished.", file=sys.stderr)

    ok = sum(1 for r in rows if r["status"] == "ok")
    stages: Dict[str, Dict[str, str]] = {"runs": {"status": "ok" if not failures else "partial", "detail": f"{ok}/{len(plan.runs)} finished"}}
    try:
        (root / "index.html").write_text(gx.build_index(plan.name, root, rows, len(plan.runs)), encoding="utf-8")
        stages["report"] = {"status": "ok", "detail": "index.html"}
    except Exception as e:
        stages["report"] = {"status": "failed", "detail": f"{type(e).__name__}: {e}"}
        print(f"WARNING: index.html failed ({e}). The run folders are intact.", file=sys.stderr)

    if plan.database and ok:
        st, det = store_in_database(plan, root)
        stages["database"] = {"status": st, "detail": det}
    elif not plan.database:
        print("Database storage is off for this experiment ([experiment] database = false).")
        stages["database"] = {"status": "disabled", "detail": "[experiment] database = false (findings use analysis.sqlite inside the experiment folder)"}
    else:
        stages["database"] = {"status": "skipped", "detail": "no finished runs"}
    if ok and plan.findings:
        st, det = compute_findings(plan, root)
        stages["findings"] = {"status": st, "detail": det}
    else:
        stages["findings"] = {"status": "disabled" if not plan.findings else "skipped",
                              "detail": "[experiment] findings = false" if not plan.findings else "no finished runs"}
    if ok:
        st, det = run_agent_stage(plan, root)
    else:
        st, det = "skipped", "no finished runs"
    stages["agent"] = {"status": st, "detail": det}
    write_stage_status(root, stages)
    print(f"\nFinished {ok}/{len(plan.runs)} runs ({failures} failed).")
    print(f"Open your results:  {root / 'index.html'}")
    if interrupted:
        print(f"Resume with:  ./run.sh {args.experiment} --resume {root}")
        return 130
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
