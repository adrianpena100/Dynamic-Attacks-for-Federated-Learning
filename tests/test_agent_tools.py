"""Agent tools are read-only and scoped; the agent loop works against a scripted fake provider (no network, no key)."""
import json
import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "db"))
sys.path.insert(0, str(ROOT / "tests"))

import agent_analyze  # noqa: E402
import agent_tools  # noqa: E402
import ingest  # noqa: E402
from test_db_ingest import _run  # noqa: E402


@pytest.fixture()
def db(tmp_path):
    conn = ingest._ensure_db(tmp_path / "a.sqlite")
    conn.execute("INSERT INTO sweeps (sweep_id, sweep_name, created_at) VALUES ('s','exp1','2026-12-03')")
    _run(conn, "b", 1, 0.9, label="BASELINE_clean"); _run(conn, "a", 0, 0.5, label="FIXED_ALIE", attack_mode="weighted_random")
    conn.execute("UPDATE runs SET sweep_id='s'")
    ingest._compute_baseline_comparisons(conn)
    conn.commit(); conn.close()
    return tmp_path / "a.sqlite"


def test_database_is_opened_read_only(db):
    t = agent_tools.AgentTools(db)
    with pytest.raises(sqlite3.OperationalError):
        t.conn.execute("DELETE FROM runs")
    with pytest.raises(sqlite3.OperationalError):
        t.conn.execute("DROP TABLE runs")


def test_tools_return_data_and_reject_bad_calls(db):
    t = agent_tools.AgentTools(db)
    assert json.loads(t.call("list_experiments", {}))["experiments"][0]["sweep_name"] == "exp1"
    assert len(json.loads(t.call("list_runs", {"experiment": "exp1"}))["runs"]) == 2
    cmp_ = json.loads(t.call("get_baseline_comparison", {"run_id": "a"}))["comparison"][0]
    assert abs(cmp_["accuracy_drop"] - 0.4) < 1e-9 and cmp_["is_preliminary"] == 1
    assert "error" in json.loads(t.call("drop_everything", {}))              # unknown tool
    assert "error" in json.loads(t.call("list_runs", {"path": "/etc/passwd"}))   # no tool takes a path
    kb = json.loads(t.call("kb_lookup", {"attack": "alie", "defense": "multikrum"}))
    assert kb["defense"] == "krum" and "not evidence that the pair is novel" in kb["note"]


def test_every_spec_has_a_matching_method_and_no_path_arguments():
    for s in agent_tools.TOOL_SPECS:
        assert hasattr(agent_tools.AgentTools, s["name"])
        assert not any("path" in p or "file" in p for p in s["input_schema"]["properties"])


class FakeProvider:
    def __init__(self, script):
        self.script, self.seen = list(script), []

    def create(self, system, messages, tools):
        self.seen.append((system, len(messages), len(tools)))
        return self.script.pop(0)


def test_agent_loop_calls_tools_then_answers_with_system_prompt_forbidding_novelty(db):
    fake = FakeProvider([
        {"stop_reason": "tool_use", "content": [{"type": "tool_use", "id": "t1", "name": "list_runs", "input": {"experiment": "exp1"}}]},
        {"stop_reason": "end_turn", "content": [{"type": "text", "text": "2 runs, 1 attacked; single seed, preliminary."}]},
    ])
    out = agent_analyze.run_agent(fake, agent_tools.AgentTools(db), "summarise exp1")
    assert out["answer"].startswith("2 runs") and out["steps"] == 2
    assert out["tool_calls"][0]["tool"] == "list_runs"
    assert "never call a result novel" in fake.seen[0][0].lower()
    assert len(agent_analyze.SYSTEM_PROMPT) < 1200                         # no giant static prompt


def test_agent_loop_stops_at_max_steps(db):
    loop = {"stop_reason": "tool_use", "content": [{"type": "tool_use", "id": "x", "name": "list_experiments", "input": {}}]}
    out = agent_analyze.run_agent(FakeProvider([loop] * 3), agent_tools.AgentTools(db), "q", max_steps=3)
    assert out["answer"].startswith("[stopped after 3 steps") and len(out["tool_calls"]) == 3


def test_default_cli_is_a_dry_run_without_network(db, capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["agent_analyze", "--db", str(db), "--question", "q"])
    assert agent_analyze.main() == 0
    assert "DRY RUN" in capsys.readouterr().out


def test_every_tool_runs_against_a_real_schema(db):
    """Catches column-name drift: each tool is called once with plausible arguments and must not return an error."""
    t = agent_tools.AgentTools(db)
    args = {"experiment": "exp1", "run_id": "a", "attack": "alie", "defense": "multikrum"}
    for spec in agent_tools.TOOL_SPECS:
        out = json.loads(t.call(spec["name"], {k: args[k] for k in spec["input_schema"]["properties"]}))
        assert "error" not in out, (spec["name"], out)
    assert json.loads(t.call("atlas_for_attack", {"attack": "alie"}))["links"], "alie has ATLAS links"
