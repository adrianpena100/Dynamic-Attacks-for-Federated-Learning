"""Downstream stages of ./run.sh <experiment>.toml: configurable, statuses recorded, nothing paid unless asked."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import experiment_plan as ep  # noqa: E402
import run_experiment as rx  # noqa: E402
from test_experiment_plan import plan_from  # noqa: E402


def test_stage_switches_default_to_free_and_off(tmp_path):
    p = plan_from(tmp_path)
    assert p.findings is True and p.agent is False and p.agent_model == ""


def test_stage_switches_are_read_and_validated(tmp_path):
    f = tmp_path / "e.toml"
    f.write_text((ROOT / "experiments" / "quick-test.toml").read_text().replace(
        "retries = 1", 'retries = 1\nfindings = false\nagent = true\nagent_model = "some-model"'))
    p = ep.build_plan(f)
    assert not p.errors and p.findings is False and p.agent is True and p.agent_model == "some-model"
    f.write_text(f.read_text().replace("agent = true", 'agent = "yes"'))
    assert any("agent must be true or false" in e for e in ep.build_plan(f).errors)


def test_agent_stage_is_disabled_by_default_and_never_calls_without_a_key(tmp_path, monkeypatch):
    p = plan_from(tmp_path)
    assert rx.run_agent_stage(p, tmp_path)[0] == "disabled"
    p.agent = True
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_MODEL", raising=False)
    status, detail = rx.run_agent_stage(p, tmp_path)
    assert status == "skipped" and "nothing was called" in detail


def test_agent_stage_names_the_experiment_and_preserves_results_on_failure(tmp_path, monkeypatch):
    import agent_analyze
    p = plan_from(tmp_path)
    p.agent, p.database = True, False
    root = tmp_path / "exp__2026"
    root.mkdir()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy")
    monkeypatch.setenv("ANTHROPIC_MODEL", "dummy-model")
    seen = {}

    class FakeProvider:
        def __init__(self, model):
            seen["model"] = model

    def fake_run_agent(provider, tools, question, max_steps=8):
        seen["question"] = question
        return {"answer": "ok", "steps": 1, "tool_calls": []}

    # AgentTools opens analysis.sqlite read-only: give it an empty valid database
    import sqlite3
    sqlite3.connect(root / "analysis.sqlite").close()
    monkeypatch.setattr(agent_analyze, "AnthropicProvider", FakeProvider)
    monkeypatch.setattr(agent_analyze, "run_agent", fake_run_agent)
    status, _ = rx.run_agent_stage(p, root)
    assert status == "ok" and seen["model"] == "dummy-model" and "exp__2026" in seen["question"]
    assert (root / "agent_report.md").read_text().strip() == "ok"

    def boom(*a, **k):
        raise RuntimeError("model unavailable")
    monkeypatch.setattr(agent_analyze, "run_agent", boom)
    (root / "findings.json").write_text("{}")
    status, detail = rx.run_agent_stage(p, root)
    assert status == "failed" and "model unavailable" in detail
    assert (root / "findings.json").read_text() == "{}"            # earlier results untouched


def test_stage_status_file_is_written(tmp_path):
    rx.write_stage_status(tmp_path, {"runs": {"status": "ok", "detail": "1/1"}})
    assert json.loads((tmp_path / "stage_status.json").read_text())["runs"]["status"] == "ok"
