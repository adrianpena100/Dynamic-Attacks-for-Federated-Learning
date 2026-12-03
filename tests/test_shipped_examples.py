"""Guards for what a new user touches first: the shipped experiment files, the docs that point at them,
and the launcher routing. If one of these breaks, a first-time user hits it immediately."""

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import experiment_plan as ep  # noqa: E402

EXAMPLES = sorted(p for p in (ROOT / "experiments").glob("*.toml")) + [ROOT / "experiment.toml"]


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.name)
def test_every_shipped_experiment_file_builds_a_valid_plan(path):
    plan = ep.build_plan(path)
    assert not plan.errors, plan.errors
    assert plan.n_baselines >= 1 and plan.n_attacked >= 1


def test_shipped_examples_do_not_write_to_the_users_database_by_default_when_marked_throwaway():
    for name in ("quick-test", "cohort-scheduling", "bandit-knobs"):
        assert ep.build_plan(ROOT / "experiments" / f"{name}.toml").database is False, name


def test_files_mentioned_in_the_docs_exist():
    text = (ROOT / "docs" / "QUICKSTART.md").read_text(encoding="utf-8") + (ROOT / "README.md").read_text(encoding="utf-8")
    for rel in set(re.findall(r"(?:experiments|defenses|docs)/[A-Za-z0-9_./-]+\.(?:toml|py|md)", text)):
        if Path(rel).name.startswith("my_") or Path(rel).name.startswith("my-"):
            continue      # placeholder names the reader is told to create
        assert (ROOT / rel).exists(), f"docs mention {rel} but it does not exist"


def test_template_documents_every_experiment_attack_shortcut():
    template = (ROOT / "experiments" / "template.toml").read_text(encoding="utf-8")
    for key in ("selection", "churn_fraction", "epsilon", "reward_source", "arms", "params", "cooldown_rounds"):
        assert key in template, f"template.toml does not mention {key}"


def test_dashboard_forces_a_single_run_and_run_sh_understands_the_flag():
    run_sh = (ROOT / "run.sh").read_text(encoding="utf-8")
    dash = (ROOT / "dashboard" / "app.py").read_text(encoding="utf-8")
    assert '"--single"' in dash, "the dashboard must not trigger the experiment.toml sweep"
    assert "--single" in run_sh and 'experiment.toml' in run_sh


def test_requirements_list_what_the_new_code_imports():
    reqs = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    for pkg in ("psutil", "tomli", "flwr", "torch"):
        assert pkg in reqs, pkg
