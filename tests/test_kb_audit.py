import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import kb_audit  # noqa: E402


def test_kb_and_atlas_audit_has_no_failures():
    res = kb_audit.run_audit()
    fails = [c for c in res["checks"] if c["status"] == "FAIL"]
    assert not fails, fails
    assert res["papers"] == 205
