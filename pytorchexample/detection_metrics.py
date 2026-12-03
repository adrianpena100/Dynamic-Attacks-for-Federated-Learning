"""Defense-side detection metrics (pure functions, no I/O).

Ground truth is the set of clients the attack DESIGNATED as malicious in that round (known only to the experiment
harness, never given to a defense). "Positive" means "flagged as malicious", i.e. rejected by a selection defense.

Meaning of the cells, for one round:
    TP  malicious client rejected          FN  malicious client accepted (slipped through)
    FP  honest client rejected             TN  honest client accepted

Only defenses that make a real accept/reject decision (Krum, MultiKrum, Bulyan stage 1, plugins that exclude clients)
have true detection metrics. Defenses that only re-weight clients (FoolsGold, FLRAM, MAB-RFL, FLTrust) get weight-share
metrics, and an optional DERIVED hard decision (weight below `flag_ratio` x the uniform share counts as flagged). Derived
columns are prefixed `derived_` everywhere so they are never mistaken for the defense's own decision.
Ratios are None (empty CSV cell) when the denominator is zero, never 0.
"""

from __future__ import annotations

from typing import Dict, Iterable, Mapping, Optional


def _ratio(num: float, den: float) -> Optional[float]:
    return None if den == 0 else num / den


def decision_metrics(candidates: Iterable[int], rejected: Iterable[int], malicious: Iterable[int]) -> Dict[str, Optional[float]]:
    cand = set(int(c) for c in candidates)
    rej = set(int(c) for c in rejected) & cand
    mal = set(int(c) for c in malicious) & cand          # ground truth restricted to clients that were candidates
    tp = len(rej & mal)
    fp = len(rej - mal)
    fn = len(mal - rej)
    tn = len(cand - mal - rej)
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    f1 = None if precision is None or recall is None or (precision + recall) == 0 else 2 * precision * recall / (precision + recall)
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "precision": precision, "recall": recall,
            "false_positive_rate": _ratio(fp, fp + tn), "f1": f1,
            "malicious_candidates": len(mal), "honest_candidates": len(cand - mal)}


def weight_share_metrics(weights: Mapping[int, float], malicious: Iterable[int], flag_ratio: float = 0.5) -> Dict[str, Optional[float]]:
    """Share of the final aggregation weight held by designated-malicious clients, compared with their head-count share."""
    w = {int(k): float(v) for k, v in weights.items()}
    mal = set(int(c) for c in malicious) & set(w)
    total = sum(w.values())
    n = len(w)
    mal_share = _ratio(sum(w[c] for c in mal), total)
    count_share = _ratio(len(mal), n)
    flagged = {c for c, v in w.items() if n and v < flag_ratio / n * (total if total > 0 else 1.0)}
    d = decision_metrics(w.keys(), flagged, mal)
    out: Dict[str, Optional[float]] = {
        "num_clients": n, "num_malicious": len(mal), "malicious_weight_share": mal_share, "malicious_count_share": count_share,
        # >1 means the defense gave malicious clients MORE influence than a plain average would; <1 means less
        "malicious_influence_ratio": None if mal_share is None or not count_share else mal_share / count_share,
    }
    out.update({f"derived_{k}": v for k, v in d.items() if k in {"tp", "fp", "tn", "fn", "precision", "recall", "false_positive_rate"}})
    out["derived_flag_ratio"] = flag_ratio
    return out
