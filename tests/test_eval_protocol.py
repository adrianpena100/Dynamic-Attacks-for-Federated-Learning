"""FEMNIST evaluation protocol (audit H11): held-out writers are deterministic and disjoint from the client pool."""
import pytest

from pytorchexample.task import (FEMNIST_HELDOUT_KEY, _writer_is_heldout, eval_protocol_info, femnist_heldout_fraction)


def test_heldout_split_is_deterministic_and_roughly_the_requested_fraction():
    ids = [f"w{i}" for i in range(5000)]
    a = [_writer_is_heldout(w, 0.1) for w in ids]
    assert a == [_writer_is_heldout(w, 0.1) for w in ids]
    assert 0.07 < sum(a) / len(a) < 0.13


def test_larger_fraction_only_adds_writers():
    ids = [f"w{i}" for i in range(2000)]
    small = {w for w in ids if _writer_is_heldout(w, 0.1)}
    big = {w for w in ids if _writer_is_heldout(w, 0.3)}
    assert small <= big


def test_fraction_validation():
    assert femnist_heldout_fraction({}) == 0.1                      # new FEMNIST experiments default to held-out writers
    assert femnist_heldout_fraction({FEMNIST_HELDOUT_KEY: -1}) == 0.1
    assert femnist_heldout_fraction({FEMNIST_HELDOUT_KEY: 0}) == 0.0  # explicit legacy protocol
    assert femnist_heldout_fraction({FEMNIST_HELDOUT_KEY: 0.2}) == 0.2
    for bad in (1.0, 1.5):
        with pytest.raises(ValueError):
            femnist_heldout_fraction({FEMNIST_HELDOUT_KEY: bad})


def test_protocol_info_flags_overlap_only_for_legacy_femnist():
    legacy = eval_protocol_info("flwrlabs/femnist", "test", "train", 0.0)
    assert legacy["eval_overlaps_client_training_data"] and legacy["eval_protocol"] == "legacy-train-split"
    held = eval_protocol_info("flwrlabs/femnist", "test", "train", 0.1)
    assert not held["eval_overlaps_client_training_data"] and held["eval_protocol"] == "heldout-writers-v1"
    mnist = eval_protocol_info("ylecun/mnist", "test", "test", -1.0)
    assert not mnist["eval_overlaps_client_training_data"]


def test_default_source_is_reported():
    from pytorchexample.task import femnist_heldout_source
    assert femnist_heldout_source({}) == "default"
    assert femnist_heldout_source({FEMNIST_HELDOUT_KEY: 0}) == "explicit-legacy"
    assert femnist_heldout_source({FEMNIST_HELDOUT_KEY: 0.3}) == "explicit"
