"""Round-zero evaluation is parsed from Flower's output, and unparseable metric lines are counted, not dropped."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_simulation_and_log as rs  # noqa: E402

LOG = """\
INFO :      Initial global evaluation results: {'accuracy': 0.0855, 'loss': 2.3}
INFO :      [ROUND 1/2]
INFO :      Global evaluation
INFO :      \t└──> MetricRecord: {'accuracy': 0.5, 'loss': 1.1}
INFO :      [ROUND 2/2]
INFO :      Global evaluation
INFO :      \t└──> MetricRecord: {'accuracy': 0.6, 'loss': 0.9}
"""


def test_round_zero_evaluation_is_parsed_but_kept_out_of_the_per_round_series(tmp_path):
    parsed = rs.parse_flwr_output(LOG)
    assert parsed.round0 == {"accuracy": 0.0855, "loss": 2.3}
    assert parsed.series["evaluate_server"]["accuracy"] == [(1, 0.5), (2, 0.6)]   # existing consumers still start at round 1
    rs.write_metrics(tmp_path, parsed)
    assert (tmp_path / "metrics" / "evaluate_server_round0.csv").read_text().splitlines() == ["metric,value", "accuracy,0.0855", "loss,2.3"]


def test_unparseable_metric_line_is_counted():
    st = rs.ParseState()
    for line in ["INFO :      [ROUND 1/2]", "INFO :      Initial global evaluation results: {'accuracy': ", "INFO :      Aggregated MetricRecord: {broken"]:
        st.feed_line(line)
    assert st.malformed_lines >= 1


def test_runtime_warning_row_is_appended(tmp_path):
    rs._append_runtime_warning(tmp_path, "metric_lines_unparsed", "x")
    rs._append_runtime_warning(tmp_path, "metric_lines_unparsed", "y")
    rows = (tmp_path / "summaries" / "runtime_warnings.csv").read_text().splitlines()
    assert rows[0] == "round,kind,message" and len(rows) == 3
