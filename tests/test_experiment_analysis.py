"""index.html analysis: conservative wording, baselines only mentioned when something is wrong."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import experiment_analysis as ea  # noqa: E402


def _run(tmp, name, acc, attacked=False):
    d = tmp / name; (d / "metrics").mkdir(parents=True); (d / "summaries").mkdir()
    (d / "metrics" / "evaluate_server__accuracy.csv").write_text("round,value\n" + "".join(f"{i + 1},{v}\n" for i, v in enumerate(acc)))
    if attacked:
        (d / "summaries" / "attack_timeline.csv").write_text(
            "round,attack_name,intensity,malicious_fraction_used,attack_active,num_malicious,num_selected_clients\n" +
            "".join(f"{i + 1},alie,1,0.3,1,3,10\n" for i in range(len(acc))))
    return d


def _rows(base, att):
    k = "k"
    return [{"kind": "baseline", "status": "ok", "strategy": "multikrum", "attack": "none", "seed": 1, "combo_key": k, "folder": base},
            {"kind": "attacked", "status": "ok", "strategy": "multikrum", "attack": "fixed-alie", "seed": 1, "combo_key": k, "folder": att}]


def test_healthy_baseline_is_not_mentioned_and_damage_is_stated(tmp_path):
    _run(tmp_path, "b", [0.5, 0.8, 0.95, 0.96, 0.96]); _run(tmp_path, "a", [0.5, 0.6, 0.3, 0.2, 0.1], attacked=True)
    out = ea.analysis_section(tmp_path, _rows("b", "a"))
    assert "drop of 86.0 percentage points" in out and "Problems with the clean baselines" not in out
    assert "candidate observations" in out.lower() and "1 seed(s)" in out


def test_unfinished_low_baseline_is_flagged(tmp_path):
    _run(tmp_path, "b", [0.02, 0.05, 0.1, 0.2, 0.3]); _run(tmp_path, "a", [0.02, 0.04, 0.05, 0.05, 0.05], attacked=True)
    out = ea.analysis_section(tmp_path, _rows("b", "a"))
    assert "still improving" in out and "low (30.0%)" in out


def test_no_baseline_means_no_damage_claim(tmp_path):
    _run(tmp_path, "a", [0.5, 0.4], attacked=True)
    rows = [{"kind": "attacked", "status": "ok", "strategy": "x", "attack": "a", "seed": 1, "combo_key": "z", "folder": "a"}]
    assert "cannot be stated" in ea.analysis_section(tmp_path, rows)
