"""Tests for scripts/experiment_plan.py (planning only, nothing is trained)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import experiment_plan as ep  # noqa: E402

BASE = """
[experiment]
name = "t"
seeds = {seeds}
[data]
dataset = "ylecun/mnist"
partitioner = "dirichlet"
alpha = 0.5
[model]
name = "simple-cnn"
[training]
rounds = 3
clients = 10
[defense]
name = {defenses}
[attack]
preset = {attacks}
"""


def plan_from(tmp_path, seeds="[1]", defenses='["fedmedian"]', attacks='["fixed-alie"]', extra=""):
    f = tmp_path / "e.toml"
    f.write_text(BASE.format(seeds=seeds, defenses=defenses, attacks=attacks) + extra)
    return ep.build_plan(f)


def test_shipped_quick_test_expands_to_six_runs():
    p = ep.build_plan(ROOT / "experiments" / "quick-test.toml")
    assert not p.errors, p.errors
    assert (p.n_attacked, p.n_baselines) == (4, 2)


def test_lists_multiply_and_baselines_are_per_defense_and_seed(tmp_path):
    p = plan_from(tmp_path, seeds="[1, 2]", defenses='["fedmedian", "foolsgold"]',
                  attacks='["fixed-alie", "mab-churn"]')
    assert not p.errors, p.errors
    assert p.n_attacked == 2 * 2 * 2          # defenses x attacks x seeds
    assert p.n_baselines == 2 * 2             # defenses x seeds, NOT multiplied by attacks


def test_every_attacked_run_has_a_matching_baseline(tmp_path):
    p = plan_from(tmp_path, seeds="[1, 2]", defenses='["fedmedian", "foolsgold"]')
    base_keys = {r.combo_key for r in p.runs if r.kind == "baseline"}
    for r in p.runs:
        if r.kind == "attacked":
            assert r.combo_key in base_keys


def test_baseline_is_clean_and_attacked_is_not(tmp_path):
    p = plan_from(tmp_path)
    base = next(r for r in p.runs if r.kind == "baseline")
    att = next(r for r in p.runs if r.kind == "attacked")
    assert base.run_config["attack-preset"] == "off"
    assert att.run_config["attack-preset"] == "alie_only"


def test_client_count_sets_federation_override(tmp_path):
    p = plan_from(tmp_path)
    assert p.runs[0].federation_config == "options.num-supernodes=10"
    assert p.runs[0].run_config["num-total-clients"] == 10


def test_defense_defaults_applied_and_user_advanced_wins(tmp_path):
    p = plan_from(tmp_path, defenses='["flram"]',
                  extra='\n[advanced.run_config]\n"flram-min-score" = 0.2\n')
    assert p.runs[0].run_config["flram-min-score"] == 0.2          # user override wins over the preset (0.05)
    (tmp_path / "q").mkdir()
    q = plan_from(tmp_path / "q", defenses='["flram"]')
    assert q.runs[0].run_config["flram-min-score"] == 0.05         # preset applied when the user says nothing


def test_trust_settings_are_not_duplicated_in_presets_and_defense_keys_reach_run_config(tmp_path):
    p = plan_from(tmp_path, defenses='["foolsgold"]')
    for k in ("trust-aggregation-strength", "trust-min-weight", "trust-warmup-rounds"):
        assert k not in p.runs[0].run_config                        # shared defaults live only in trust_config.py
    f = tmp_path / "t.toml"
    f.write_text(BASE.format(seeds="[1]", defenses='["foolsgold"]', attacks='["fixed-alie"]').replace(
        '[defense]', '[defense]\ntrust_strength = 0.5\ntrust_warmup_rounds = 2\ntrust_level = "weak"'))
    r = ep.build_plan(f).runs[0].run_config
    assert r["trust-aggregation-strength"] == 0.5 and r["trust-warmup-rounds"] == 2 and r["trust-level"] == "weak"


def test_none_attack_gives_clean_runs_only(tmp_path):
    p = plan_from(tmp_path, attacks='"none"')
    assert p.n_attacked == 0 and p.n_baselines == 1


def test_baselines_can_be_turned_off(tmp_path):
    f = tmp_path / "e.toml"
    f.write_text(BASE.format(seeds="[1]", defenses='["fedmedian"]', attacks='["fixed-alie"]')
                 .replace('seeds = [1]', 'seeds = [1]\nbaselines = false'))
    p = ep.build_plan(f)
    assert p.n_baselines == 0 and p.n_attacked == 1


def test_delayed_onset_opens_the_window(tmp_path):
    p = plan_from(tmp_path, extra="")
    f = tmp_path / "d.toml"
    f.write_text((tmp_path / "e.toml").read_text() + "\nstart_round = 5\n")
    p = ep.build_plan(f)
    att = next(r for r in p.runs if r.kind == "attacked")
    assert att.run_config["attack-window-start-round"] == 5
    assert att.run_config["attack-window-end-round"] >= 1000


def test_unknown_preset_section_and_key_are_errors(tmp_path):
    assert any("unknown preset" in e for e in plan_from(tmp_path, attacks='["nope"]').errors)
    assert any("Unknown section" in e for e in plan_from(tmp_path, extra="\n[surprise]\nx = 1\n").errors)
    bad = plan_from(tmp_path, extra="")
    f = tmp_path / "k.toml"
    f.write_text((tmp_path / "e.toml").read_text().replace("rounds = 3", "rounds = 3\nbogus_knob = 1"))
    assert any("bogus-knob" in e for e in ep.build_plan(f).errors)


def test_missing_defense_and_duplicate_runs_are_errors(tmp_path):
    f = tmp_path / "n.toml"
    f.write_text("[experiment]\nname='x'\n[data]\ndataset='ylecun/mnist'\n")
    assert any("[defense] name is required" in e for e in ep.build_plan(f).errors)
    assert any("Duplicate run label" in e for e in plan_from(tmp_path, attacks='["fixed-alie", "fixed-alie"]').errors)


def test_run_config_string_quotes_like_toml():
    s = ep.run_config_string({"a": "x", "b": 3, "c": 0.5, "d": True})
    assert s == 'a="x" b=3 c=0.5 d=true'


def test_every_shipped_attack_preset_is_valid_in_pyproject():
    allowed = ep.allowed_run_config_keys()
    for name, keys in ep.load_attack_presets().items():
        assert set(keys) <= allowed, (name, set(keys) - allowed)
    for name, keys in ep.load_defense_defaults().items():
        assert set(keys) <= allowed, (name, set(keys) - allowed)


def test_baseline_and_attacked_runs_share_the_defense_assumption(tmp_path):
    import experiment_plan as ep
    f = tmp_path / "e.toml"
    f.write_text('[experiment]\nname="m"\nseeds=[1]\n[data]\ndataset="ylecun/mnist"\n[model]\nname="simple-cnn"\n'
                 '[training]\nrounds=2\nclients=10\n[defense]\nname="multikrum"\n[attack]\npreset=["fixed-alie"]\nmalicious_fraction=0.3\n')
    plan = ep.build_plan(f)
    assert not plan.errors, plan.errors
    vals = {r.kind: r.run_config.get("defense-assumed-malicious-fraction") for r in plan.runs}
    assert vals == {"baseline": 0.3, "attacked": 0.3}


def test_explicit_assumption_is_not_overridden(tmp_path):
    import experiment_plan as ep
    f = tmp_path / "e.toml"
    f.write_text('[experiment]\nname="m"\nseeds=[1]\n[data]\ndataset="ylecun/mnist"\n[model]\nname="simple-cnn"\n'
                 '[training]\nrounds=2\nclients=10\n[defense]\nname="multikrum"\nassumed_malicious_fraction=0.1\n'
                 '[attack]\npreset=["fixed-alie"]\nmalicious_fraction=0.3\n')
    assert {r.run_config["defense-assumed-malicious-fraction"] for r in ep.build_plan(f).runs} == {0.1}


def _cfgs(p):
    return {(r.strategy, r.kind): r.run_config for r in p.runs}


def test_per_defense_overrides_reach_only_their_defense(tmp_path):
    p = plan_from(tmp_path, defenses='["fedtrimmedavg", "flram", "fedmedian"]', extra="""
[defense.overrides.fedtrimmedavg]
trimmed_beta = 0.3
[defense.overrides.flram]
flram_min_score = 0.2
trust_strength = 0.5
""")
    assert not p.errors, p.errors
    c = _cfgs(p)
    for kind in ("baseline", "attacked"):
        assert c[("fedtrimmedavg", kind)]["trimmed-beta"] == 0.3
        assert c[("flram", kind)]["flram-min-score"] == 0.2 and c[("flram", kind)]["trust-aggregation-strength"] == 0.5
        assert "trimmed-beta" not in c[("flram", kind)] and "flram-min-score" not in c[("fedtrimmedavg", kind)]
        assert "trust-aggregation-strength" not in c[("fedmedian", kind)]
        assert not set(c[("fedmedian", kind)]) & {"trimmed-beta", "flram-min-score"}


def test_override_for_a_setting_the_defense_does_not_read_is_rejected(tmp_path):
    p = plan_from(tmp_path, defenses='["fedmedian"]', extra="[defense.overrides.fedmedian]\ntrimmed_beta = 0.3\n")
    assert any("not used by fedmedian" in e for e in p.errors), p.errors
    p = plan_from(tmp_path, defenses='["fedmedian"]', extra="[defense.overrides.fedmedian]\ntrust_strength = 0.5\n")
    assert any("not used by fedmedian" in e for e in p.errors), p.errors


def test_override_range_and_defense_membership_are_checked(tmp_path):
    p = plan_from(tmp_path, defenses='["fedtrimmedavg"]', extra="[defense.overrides.fedtrimmedavg]\ntrimmed_beta = 0.7\n")
    assert any("trimmed-beta" in e for e in p.errors), p.errors
    p = plan_from(tmp_path, defenses='["fedtrimmedavg"]', extra="[defense.overrides.flram]\nflram_min_score = 0.2\n")
    assert any("not one of the defenses" in e for e in p.errors), p.errors


def test_advanced_key_of_an_absent_defense_is_an_error_not_a_silent_noop(tmp_path):
    p = plan_from(tmp_path, defenses='["fedmedian"]', extra='[advanced.run_config]\n"trimmed-beta" = 0.3\n')
    assert any("trimmed-beta" in e and "none of which" in e for e in p.errors), p.errors
