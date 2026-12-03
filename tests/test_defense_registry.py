"""Tests for the defense registry (pytorchexample/defense_registry.py) and the plugin API."""

import re
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pytorchexample import defense_registry as reg  # noqa: E402


@pytest.fixture(autouse=True)
def clean_registry():
    before = dict(reg._REGISTRY), dict(reg._LOADED_FROM)
    yield
    reg._REGISTRY.clear(); reg._REGISTRY.update(before[0])
    reg._LOADED_FROM.clear(); reg._LOADED_FROM.update(before[1])


def test_every_builtin_name_reaches_a_strategy_and_unknown_names_fail():
    from pytorchexample import server_app, strategy_params as sp
    kw = dict(fraction_train=1.0, fraction_evaluate=1.0, min_train_nodes=2, min_evaluate_nodes=2, min_available_nodes=2)
    for canon, spec in sp.SPECS.items():
        if canon == "fltrust":
            continue                                    # needs a root dataset; covered in test_fltrust_variants
        for alias in (canon,) + spec.aliases:
            rc = {"proximal-mu": 0.01} if canon == "fedprox" else {}
            s = server_app.build_strategy(alias, rc, kw, num_malicious_nodes=1, num_nodes_to_select=2, spec=None, lr=0.1, model_factory=None)
            assert hasattr(s, "set_attack_engine"), f"{alias} is not attack-capable"
    with pytest.raises(ValueError, match="Unknown strategy"):
        server_app.build_strategy("fedmedain", {}, kw, num_malicious_nodes=0, num_nodes_to_select=0, spec=None, lr=0.1, model_factory=None)


def test_register_and_lookup():
    @reg.register_defense("my-test-defense", "mtd")
    class D:  # noqa: B903
        pass
    assert reg.is_custom("MY-TEST-DEFENSE") and reg.get_defense("mtd") is D
    assert "my-test-defense" in reg.all_known_names() and "fedavg" in reg.all_known_names()


@pytest.mark.parametrize("bad", ["fedavg", "Bad Name", "", "-x"])
def test_bad_names_are_rejected(bad):
    with pytest.raises(reg.DefenseRegistryError):
        reg.register_defense(bad)(type("X", (), {}))


def test_duplicate_name_from_a_different_class_is_rejected():
    reg.register_defense("dup-defense")(type("A", (), {}))
    with pytest.raises(reg.DefenseRegistryError):
        reg.register_defense("dup-defense")(type("B", (), {}))


def test_plugin_folder_loads_and_reports_broken_files(tmp_path):
    (tmp_path / "good.py").write_text(textwrap.dedent('''
        from pytorchexample.defense_registry import register_defense
        @register_defense("folder-defense")
        class G: pass
    '''))
    (tmp_path / "broken.py").write_text("raise ValueError('oops')\n")
    (tmp_path / "_ignored.py").write_text("raise SystemExit('should not be imported')\n")
    errors = reg.load_plugins(tmp_path)
    assert reg.is_custom("folder-defense")
    assert len(errors) == 1 and "broken.py" in errors[0] and "oops" in errors[0]
    assert reg.is_custom("folder-defense") and reg.load_plugins(tmp_path) is not None  # repeating is safe


def test_defense_params_parsing():
    assert reg.defense_params({}) == {}
    assert reg.defense_params({"defense-params": '{"a": 1}'}) == {"a": 1}
    assert reg.defense_params({"defense-params": "a=1,b=2.5,c=true,d=fast"}) == {"a": 1, "b": 2.5, "c": True, "d": "fast"}
    assert reg.defense_params({"defense-params": reg.encode_params({"x": 1.5, "on": False})}) == {"x": 1.5, "on": False}
    with pytest.raises(reg.DefenseRegistryError):
        reg.defense_params({"defense-params": "{not json"})
    with pytest.raises(reg.DefenseRegistryError):
        reg.defense_params({"defense-params": "no-equals-sign"})
    with pytest.raises(reg.DefenseRegistryError):
        reg.encode_params({"bad": "has space"})


def test_example_plugin_loads_and_weights_big_updates_down():
    assert reg.load_plugins() == []
    cls = reg.get_defense("norm-weighted-mean")
    obj = cls.__new__(cls)
    obj.params = {}
    clients = [{"client_id": i, "norm": n} for i, n in enumerate([1.0, 1.0, 1.0, 10.0])]
    w = cls.client_weights(obj, 1, clients)
    assert w[0] == w[1] == w[2] == 1.0 and abs(w[3] - 0.1) < 1e-9


def test_preflight_accepts_plugin_and_rejects_unknown_names():
    sys.path.insert(0, str(ROOT / "scripts"))
    import preflight
    ok = preflight.analyze({"strategy": "norm-weighted-mean"}, None, {})
    assert not ok["errors"], ok["errors"]
    bad = preflight.analyze({"strategy": "nope-defense"}, None, {})
    assert any("not a known defense" in e for e in bad["errors"])
    badp = preflight.analyze({"strategy": "norm-weighted-mean", "defense-params": "{not json"}, None, {})
    assert any("not valid JSON" in e for e in badp["errors"])


def test_experiment_file_accepts_a_custom_defense_with_params(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import experiment_plan as ep
    f = tmp_path / "e.toml"
    f.write_text('[experiment]\nname="x"\nseeds=[1]\n[data]\ndataset="ylecun/mnist"\npartitioner="iid"\n'
                 '[model]\nname="simple-cnn"\n[training]\nrounds=2\nclients=10\n'
                 '[defense]\nname="norm-weighted-mean"\nparams={clip_factor=1.5}\n[attack]\npreset="fixed-sign-flip"\n')
    plan = ep.build_plan(f)
    assert not plan.errors, plan.errors
    cmd = [ep.run_config_string(r.run_config) for r in plan.runs]
    assert all('defense-params="clip_factor=1.5"' in c for c in cmd), cmd
