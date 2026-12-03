"""H8: malicious cohorts are drawn on stable partition ids, not on Flower's random per-run node ids."""

import csv
import random

import pytest

from pytorchexample import task


def _engine(tmp_path, selection, seed=1337, **extra):
    rc = {"artifact-dir": str(tmp_path), "attack-enabled": True, "attack-preset": "alie_only", "attack-seed": seed,
          "attack-malicious-fraction": 0.3, "attack-selection-mode": selection, "attack-churn-fraction": 0.5, **extra}
    return task.AttackEngine(run_config=rc, num_rounds=8)


def _run(tmp_path, selection, node_seed, seed=1337, rounds=6):
    """One 'run': 10 partitions get fresh random node ids each time (as Flower does), cohorts are planned per round."""
    rnd = random.Random(node_seed)
    nodes = rnd.sample(range(10**6, 10**18), 10)
    node_to_part = {n: i for i, n in enumerate(nodes)}
    e = _engine(tmp_path, selection, seed)
    e.set_node_partition_map(node_to_part)
    per_round = []
    for r in range(1, rounds + 1):
        plan = e.plan_round(server_round=r, selected_client_ids=list(nodes))
        per_round.append(sorted(node_to_part[n] for n in plan["malicious_client_ids"]))
        assert sorted(plan["malicious_partition_ids"]) == per_round[-1]
    return per_round, e


@pytest.mark.parametrize("selection", ["sticky", "churn", "per_round_random", "sticky_k"])
def test_same_seed_gives_same_malicious_partitions_whatever_the_node_ids(tmp_path, selection):
    a, _ = _run(tmp_path / "a", selection, node_seed=1)
    b, _ = _run(tmp_path / "b", selection, node_seed=2)          # completely different node ids
    assert a == b and all(len(x) == 3 for x in a)                # ceil(0.3 * 10) = 3 every round


def test_different_attack_seeds_give_different_cohorts(tmp_path):
    a, _ = _run(tmp_path / "a", "per_round_random", node_seed=1, seed=1)
    b, _ = _run(tmp_path / "b", "per_round_random", node_seed=1, seed=2)
    assert a != b


def test_without_the_mapping_the_old_node_id_behaviour_remains(tmp_path):
    e = _engine(tmp_path, "sticky")
    nodes = [11, 22, 33, 44, 55, 66, 77, 88, 99, 100]
    plan = e.plan_round(server_round=1, selected_client_ids=nodes)
    assert set(plan["malicious_client_ids"]) <= set(nodes) and plan["malicious_partition_ids"] == plan["malicious_client_ids"]


def test_identity_map_file_and_client_numbers_use_the_partition(tmp_path):
    _, e = _run(tmp_path, "sticky", node_seed=3, rounds=2)
    rows = list(csv.DictReader((tmp_path / "summaries" / "client_identity_map.csv").open()))
    assert len(rows) == 10 and [int(r["partition_id"]) for r in rows] == list(range(10))
    assert all(int(r["client_number"]) == int(r["partition_id"]) + 1 for r in rows)


def test_cooldown_and_churn_state_is_keyed_on_logical_ids(tmp_path):
    _, e = _run(tmp_path, "churn", node_seed=4, rounds=3)
    assert set(e._malicious_last_round) <= set(range(10))        # partition ids, not 10**6+ node ids
    assert set(e._prev_round_malicious) <= set(range(10))
