"""Tests for run_experiment.py (CLI, no training) and generate_experiment_html.py (synthetic folders)."""

import subprocess

import pytest
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import generate_experiment_html as gx  # noqa: E402


def _cli(*args):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "run_experiment.py"), *args],
                          capture_output=True, text=True, cwd=ROOT, timeout=300)


def test_dry_run_lists_runs_and_starts_nothing():
    r = _cli("experiments/quick-test.toml", "--dry-run")
    assert r.returncode == 0, r.stderr
    assert "6  (4 attacked + 2 clean baselines)" in r.stdout
    assert "dry run, nothing was executed" in r.stdout


def test_bad_experiment_stops_before_running(tmp_path):
    f = tmp_path / "bad.toml"
    f.write_text("[defense]\nname = 'fedmedian'\n[attack]\npreset = 'not-a-preset'\n")
    r = _cli(str(f))
    assert r.returncode == 1
    assert "unknown preset" in r.stderr


def test_preflight_errors_block_the_run(tmp_path):
    f = tmp_path / "bad2.toml"
    f.write_text("[data]\ndataset='ylecun/mnist'\npartitioner='natural'\n[model]\nname='simple-cnn'\n"
                 "[training]\nclients=10\n[defense]\nname='fedmedian'\n[attack]\npreset='none'\n")
    r = _cli(str(f))
    assert r.returncode == 1
    assert "Pre-flight check failed" in r.stderr and "real client identity" in r.stderr


def test_large_sweep_needs_confirmation_when_not_interactive(tmp_path):
    f = tmp_path / "big.toml"
    f.write_text("[experiment]\nseeds=[1,2,3]\n[data]\ndataset='ylecun/mnist'\npartitioner='iid'\n"
                 "[model]\nname='simple-cnn'\n[training]\nclients=10\n"
                 "[defense]\nname=['fedmedian','foolsgold','flram']\n[attack]\npreset=['fixed-alie','mab-churn']\n")
    r = _cli(str(f))     # 3x2x3 + 3x3 = 27 runs, stdin is not a terminal under pytest
    assert r.returncode == 1
    assert "--yes" in r.stderr


def _row(label, kind, attack, strategy, seed, folder, key="k1", status="ok"):
    return {"label": label, "kind": kind, "attack": attack, "strategy": strategy, "seed": seed,
            "combo_key": key, "status": status, "folder": folder, "seconds": "1"}


def _mk(root: Path, folder: str, acc: float):
    d = root / folder / "metrics"
    d.mkdir(parents=True)
    (d / "evaluate_server__accuracy.csv").write_text(f"round,value\n1,0.1\n2,{acc}\n")


def test_index_uses_paired_baseline_and_reports_sd_across_seeds(tmp_path):
    _mk(tmp_path, "b1", 0.90); _mk(tmp_path, "a1", 0.70)     # seed 1: drop 20 pp
    _mk(tmp_path, "b2", 0.80); _mk(tmp_path, "a2", 0.70)     # seed 2: drop 10 pp
    rows = [_row("b1", "baseline", "none", "fedmedian", 1, "b1", "s1"),
            _row("a1", "attacked", "fixed-alie", "fedmedian", 1, "a1", "s1"),
            _row("b2", "baseline", "none", "fedmedian", 2, "b2", "s2"),
            _row("a2", "attacked", "fixed-alie", "fedmedian", 2, "a2", "s2")]
    page = gx.build_index("t", tmp_path, rows, 4)
    assert "15.0 &plusmn; 7.1" in page          # mean 15, sample SD (ddof=1) of [20, 10] = 7.07
    assert "n=2" in page


def test_index_flags_failed_and_missing_runs(tmp_path):
    rows = [_row("x", "baseline", "none", "fedmedian", 1, "", status="failed: boom")]
    page = gx.build_index("t", tmp_path, rows, 3)
    assert "failed or are missing" in page and "failed: boom" in page
    assert "http://" not in page and "<script" not in page


def _fake_spec():
    import experiment_plan as ep
    return ep.RunSpec(label="x", kind="baseline", attack="none", strategy="fedavg", seed=1, combo_key="k", run_config={})


def test_timeout_stops_the_whole_process_tree_and_reports_failure(tmp_path, monkeypatch):
    """A run that hangs must be killed, including grandchildren (Flower/Ray workers), and reported as failed."""
    import os, subprocess, sys, time
    import run_experiment as rx
    marker = tmp_path / "grandchild.pid"
    script = tmp_path / "fake_runner.py"
    script.write_text(
        "import subprocess, sys, time\n"
        f"g = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(300)'])\n"
        f"open(r'{marker}', 'w').write(str(g.pid))\n"
        "time.sleep(300)\n")
    real_popen = subprocess.Popen
    monkeypatch.setattr(rx.subprocess, "Popen", lambda cmd, **kw: real_popen([sys.executable, str(script)], **kw))
    t0 = time.time()
    with pytest.raises(rx.RunFailed) as ei:
        rx.run_one(_fake_spec(), timeout_s=2)
    assert "timed out" in str(ei.value) and time.time() - t0 < 40
    time.sleep(0.5)
    gpid = int(marker.read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(gpid, 0)          # the grandchild is gone too


def test_plan_reads_and_validates_timeout_retries_and_unknown_experiment_keys(tmp_path):
    import experiment_plan as ep
    base = ('[data]\ndataset="ylecun/mnist"\npartitioner="iid"\n[model]\nname="simple-cnn"\n'
            '[training]\nrounds=2\nclients=10\n[defense]\nname="fedmedian"\n')
    f = tmp_path / "a.toml"
    f.write_text('[experiment]\nname="a"\ntimeout_minutes=2.5\nretries=1\n' + base)
    plan = ep.build_plan(f)
    assert not plan.errors and plan.timeout_minutes == 2.5 and plan.retries == 1
    f.write_text('[experiment]\nname="a"\ntimeout_minute=2\n' + base)
    assert any("unknown setting 'timeout_minute'" in e for e in ep.build_plan(f).errors)
    f.write_text('[experiment]\nname="a"\nretries=-1\n' + base)
    assert any("retries" in e for e in ep.build_plan(f).errors)


def test_empty_run_dir_is_never_treated_as_the_current_directory():
    import run_experiment as rx
    assert rx._existing_dir("") is None and rx._existing_dir("   ") is None
    assert rx._existing_dir("/definitely/not/here") is None
    assert rx._existing_dir(str(Path(__file__).parent)) == Path(__file__).parent
