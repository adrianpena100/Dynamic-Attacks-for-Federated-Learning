"""Tests for scripts/generate_html_report.py using a tiny synthetic run folder (no training)."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import generate_html_report as rep  # noqa: E402


def _w(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _make_run(tmp: Path, attacked: bool = True) -> Path:
    run = tmp / "run"
    _w(run / "meta.json", json.dumps({"strategy": "foolsgold", "dataset": "demo/data",
                                      "partitioner": "dirichlet", "dirichlet-alpha": "0.5"}))
    _w(run / "metrics/evaluate_server__accuracy.csv", "round,value\n1,0.2\n2,0.5\n3,0.4\n")
    _w(run / "metrics/evaluate_server__loss.csv", "round,value\n1,2.0\n2,1.0\n3,1.5\n")
    if attacked:
        _w(run / "summaries/attack_timeline.csv",
           "round,attack_name,intensity,malicious_fraction_used,attack_active,num_selected_clients,num_malicious\n"
           "1,alie,1.0,0.25,1,4,1\n2,sign_flip,1.0,0.25,1,4,1\n3,alie,1.0,0.25,1,4,1\n")
        _w(run / "summaries/malicious_clients_by_round.csv",
           "round,malicious_client_ids\n1,c1\n2,c1\n3,c1\n")
        _w(run / "summaries/trust_strategy_by_round.csv",
           "round,strategy,client_id,trust_score\n1,foolsgold,c1,0.1\n1,foolsgold,c2,1.0\n"
           "2,foolsgold,c1,0.2\n2,foolsgold,c2,1.0\n")
        _w(run / "summaries/adaptive_bandit_state.csv",
           "round,attack_name,reward,cumulative_reward,estimated_value,times_selected,selected_this_round\n"
           "3,alie,0.1,0.2,0.1,2,1\n3,sign_flip,0.3,0.3,0.3,1,0\n")
    return run


def test_report_for_attacked_run(tmp_path):
    run = _make_run(tmp_path)
    page = rep.build(run)
    assert "foolsgold on demo/data" in page
    assert "Which attack ran each round" in page
    assert "What the adaptive attacker learned" in page
    assert "malicious clients" in page          # trust chart has a malicious series
    assert "no matched clean baseline" in page.lower()
    assert "<script src" not in page            # inline explorers only; no external script, so it stays offline
    assert "http://" not in page.replace("http://www.w3.org", "") and "https://" not in page


def test_report_for_clean_run_skips_attack_sections(tmp_path):
    run = _make_run(tmp_path, attacked=False)
    page = rep.build(run)
    assert "Which attack ran each round" not in page
    assert "Server accuracy" in page


def test_cli_writes_file(tmp_path):
    run = _make_run(tmp_path)
    out = tmp_path / "r.html"
    r = subprocess.run([sys.executable, str(ROOT / "scripts/generate_html_report.py"), str(run), "--out", str(out)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert out.exists() and out.stat().st_size > 500


def test_missing_dir_is_an_error(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "scripts/generate_html_report.py"), str(tmp_path / "nope")],
                       capture_output=True, text=True)
    assert r.returncode == 1


def test_experiment_index_shows_findings_with_conservative_wording(tmp_path):
    import json
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import generate_experiment_html as g
    finding = {"strategy": "fedmedian", "scenario": "fixed-sign-flip", "status": "known_weakness_reproduced",
               "mean_drop_pp": 22.4, "sd_drop_pp": None, "n_seeds": 1, "status_text": "t", "status_reason": "r",
               "atlas": [{"id": "AML.T0147.002", "name": "Model Update Poisoning"}], "kb_vulns": [], "papers": [],
               "novel_dimensions": [], "attack_primitives": {"sign_flip": 3}, "prior_runs": 0,
               "caveats": ["1 seed(s): needs 3+"]}
    (tmp_path / "findings.json").write_text(json.dumps({"knowledge_base": {"version": "1.0"}, "findings": [finding]}))
    page = g.build_index("x", tmp_path, [], 0)
    assert "Known weakness reproduced" in page and "AML.T0147.002" in page and "tentative" in page
    assert "Nothing here is a confirmed new" in page


def test_run_report_has_extended_sections_on_a_real_run_folder(tmp_path):
    import glob, shutil
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import generate_html_report as gr
    src = sorted(glob.glob(str(Path(__file__).resolve().parents[1] / "logs" / "experiments" / "quick-test__*" / "mab-churn__fedmedian*")))
    if not src:
        return  # no local experiment logs on this machine
    run = tmp_path / "run"
    shutil.copytree(src[-1], run, ignore=shutil.ignore_patterns("checkpoints", "graphs", "plots"))
    page = gr.build(run)
    for needle in ("Settings used", "F1, precision and recall", "Accuracy per class", "Accuracy by client",
                   "Damage intensity", "Update size"):
        assert needle in page, needle
    (run / "metrics" / "per_client_metrics.json").unlink()
    assert "Accuracy by client" not in gr.build(run)   # missing file: section skipped, no crash
