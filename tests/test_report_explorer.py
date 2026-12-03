"""report.html extras: embedded data matches the run's files, clean runs hide attacker-only sections."""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import generate_html_report as g  # noqa: E402


def _run(tmp, attacked):
    d = tmp / "r"; (d / "metrics").mkdir(parents=True); (d / "summaries").mkdir()
    (d / "metrics" / "evaluate_server__accuracy.csv").write_text("round,value\n1,0.5\n2,0.6\n")
    (d / "metrics" / "evaluate_server__class_0_accuracy.csv").write_text("round,value\n1,0.5\n2,0.7\n")
    (d / "metrics" / "per_client_metrics.json").write_text(json.dumps(
        {"evaluate_client": {"99": {"eval_acc": [[1, 0.4], [2, 0.8]]}}, "train_client": {"0": {"train_loss": [[1, 1.0]]}}}))
    (d / "summaries" / "client_number_map.csv").write_text("client_number,src_node_id\n1,99\n")
    (d / "summaries" / "client_identity_map.csv").write_text("node_id,partition_id,client_number\n99,0,1\n")
    (d / "summaries" / "confusion_matrix.csv").write_text("round,true_class,pred_class,count\n2,0,0,7\n2,0,1,3\n")
    if not attacked:
        (d / "summaries" / "adaptive_reward_observations.csv").write_text(
            "round,attack_used,source,metric,previous,current,reward,observed,reason,consecutive_fails\n1,none,client,accuracy,,,,0,x,0\n")
    return d


def test_embedded_client_data_uses_logical_numbers_and_real_values(tmp_path):
    html = g.build(_run(tmp_path, False))
    D = json.loads(re.search(r"id='xdata'>(.*?)</script>", html, re.S).group(1).replace("<\\/", "</"))
    assert D["clients"]["1"]["eval_acc"] == [[1, 0.4], [2, 0.8]]
    assert D["clients"]["1"]["train_loss"] == [[1, 1.0]]          # partition 0 -> client 1
    assert D["confusion"] == [[2, 0, 0, 7], [2, 0, 1, 3]]
    assert "Accuracy per class" in html and "70%" in html          # value shown in the heatmap


def test_clean_run_does_not_show_attacker_feedback_section(tmp_path):
    assert "adaptive attacker saw" not in g.build(_run(tmp_path, False))
