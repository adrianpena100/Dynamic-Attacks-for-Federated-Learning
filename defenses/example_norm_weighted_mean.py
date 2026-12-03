"""Example custom defense: down-weight clients whose update is much larger than the typical one.

Use it:   [defense] name = "norm-weighted-mean"
          params = { clip_factor = 1.0 }          # optional; weight = min(1, clip_factor * median_norm / norm)

It is a simple illustration of the plugin API, not a published defense. Copy this file, rename the class
and the registered name, and change `client_weights`.
"""

import statistics

from pytorchexample.defense_api import WeightedDefense
from pytorchexample.defense_registry import register_defense


@register_defense("norm-weighted-mean")
class NormWeightedMean(WeightedDefense):
    def client_weights(self, server_round, clients):
        factor = float(self.params.get("clip_factor", 1.0))
        limit = factor * statistics.median(c["norm"] for c in clients)
        return {c["client_id"]: 1.0 if c["norm"] <= limit or c["norm"] == 0 else limit / c["norm"] for c in clients}
