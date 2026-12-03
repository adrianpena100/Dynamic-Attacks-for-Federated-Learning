import pytest

from pytorchexample.detection_metrics import decision_metrics, weight_share_metrics


def test_decision_metrics_hand_computed():
    # 10 candidates, malicious {1,2,3}; defense rejects {1,2,7,8}: TP=2, FN=1, FP=2, TN=5
    m = decision_metrics(range(10), [1, 2, 7, 8], [1, 2, 3])
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (2, 1, 2, 5)
    assert m["precision"] == pytest.approx(0.5) and m["recall"] == pytest.approx(2 / 3)
    assert m["false_positive_rate"] == pytest.approx(2 / 7) and m["f1"] == pytest.approx(2 * 0.5 * (2 / 3) / (0.5 + 2 / 3))


def test_clean_round_has_undefined_recall_not_zero():
    m = decision_metrics(range(5), [4], [])
    assert m["recall"] is None and m["precision"] == 0.0 and m["fp"] == 1 and m["tn"] == 4


def test_ground_truth_outside_candidates_is_ignored():
    m = decision_metrics([1, 2, 3], [], [3, 99])
    assert m["malicious_candidates"] == 1 and m["fn"] == 1


def test_weight_share_and_derived_flags():
    # uniform share 0.25; malicious clients 3 and 4 hold 0.05 each, honest hold 0.45 each
    m = weight_share_metrics({1: 0.45, 2: 0.45, 3: 0.05, 4: 0.05}, [3, 4], flag_ratio=0.5)
    assert m["malicious_weight_share"] == pytest.approx(0.1) and m["malicious_count_share"] == 0.5
    assert m["malicious_influence_ratio"] == pytest.approx(0.2)
    assert (m["derived_tp"], m["derived_fp"], m["derived_fn"]) == (2, 0, 0)


def test_plain_average_gives_influence_ratio_one():
    m = weight_share_metrics({1: .25, 2: .25, 3: .25, 4: .25}, [4])
    assert m["malicious_influence_ratio"] == pytest.approx(1.0) and m["derived_tp"] == 0
