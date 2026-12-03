"""Base class that makes a custom defense a one-method job.

    from pytorchexample.defense_api import WeightedDefense
    from pytorchexample.defense_registry import register_defense

    @register_defense("my-defense")
    class MyDefense(WeightedDefense):
        def client_weights(self, server_round, clients):
            # clients: list of {"client_id", "norm", "delta" (flat torch tensor), "num_examples"}
            return {c["client_id"]: 1.0 for c in clients}      # weight in [0, 1]; 0 = excluded

The aggregated model is the weighted average of the client updates (weight x number of examples).
Scores are written to summaries/trust_strategy_by_round.csv, so the report's trust charts work for your
defense. Need something else (median, clustering, ...)? Subclass flwr's FedAvg and override
`aggregate_train` yourself; @register_defense works for any such class.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List

from flwr.serverapp.strategy import FedAvg


class WeightedDefense(FedAvg):
    """Subclasses implement `client_weights`. Everything else (logging, fallback) is handled here."""

    defense_name = "custom"

    @classmethod
    def from_run_config(cls, run_config: Dict[str, Any], common_kwargs: Dict[str, Any], info: Dict[str, Any]):
        from pytorchexample.defense_registry import defense_params
        obj = cls(**common_kwargs)
        obj.params = defense_params(run_config)
        obj.info = dict(info)  # e.g. num_malicious_nodes, num_nodes_to_select
        return obj

    params: Dict[str, Any] = {}
    info: Dict[str, Any] = {}

    def client_weights(self, server_round: int, clients: List[Dict[str, Any]]) -> Dict[int, float]:
        raise NotImplementedError("implement client_weights(self, server_round, clients) -> {client_id: weight}")

    def aggregate_train(self, server_round: int, replies):
        # Helpers live in server_app (already imported by the time this runs).
        from pytorchexample import server_app as sa

        replies_list = list(replies)
        global_arrays = getattr(self, "_last_finite_global_arrays", None)
        global_state, records = sa._collect_update_records(replies_list, global_arrays)
        if global_state is None or not records:
            return super().aggregate_train(server_round, replies_list)

        raw = self.client_weights(int(server_round), records)
        ids = [int(r["client_id"]) for r in records]
        if not isinstance(raw, dict):
            raise TypeError(f"{self.defense_name}.client_weights must return a dict {{client_id: weight}}, got {type(raw).__name__}")
        missing = [c for c in ids if c not in raw]
        if missing:
            raise KeyError(f"{self.defense_name}.client_weights returned no weight for client ids {missing[:5]} "
                           f"(keys must be the int client_id values passed in; got keys such as {list(raw)[:3]})")
        bad = [c for c in ids if not isinstance(raw[c], (int, float)) or not math.isfinite(float(raw[c]))]
        if bad:
            raise ValueError(f"{self.defense_name}.client_weights returned a non-finite or non-numeric weight for {bad[:5]}")
        weights = {c: float(max(0.0, min(1.0, raw[c]))) for c in ids}      # weights outside 0..1 are clipped
        rows = [{"client_id": int(r["client_id"]), "trust_score": weights[int(r["client_id"])],
                 "update_norm": float(r["norm"]), "cosine_to_center": 0.0, "history_score": 0.0,
                 "reputation": weights[int(r["client_id"])], "num_examples": int(r["num_examples"]),
                 "details": {"weight": weights[int(r["client_id"])]}} for r in records]
        arrays, weights, _report = sa._finish_trust_round(
            self, server_round=int(server_round), name=self.defense_name, rows=rows, raw_weights=weights,
            client_ids=ids, replies_list=replies_list, global_state=global_state, processed=weights)
        if arrays is None:       # every weight was 0: the rows above are logged with fallback=1
            return super().aggregate_train(server_round, replies_list)
        metrics = sa._metric_record_from_trust(
            strategy=self.defense_name, trust_scores=list(weights.values()),
            selected_count=sum(1 for w in weights.values() if w > 0.0), total_count=len(weights))
        return arrays, metrics
