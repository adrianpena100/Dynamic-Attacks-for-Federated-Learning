"""pytorchexample: A Flower / PyTorch app."""

from __future__ import annotations

import copy
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, MetricRecord, RecordDict
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import (
    Bulyan,
    FedAdagrad,
    FedAdam,
    FedAvg,
    FedAvgM,
    FedMedian,
    FedProx,
    FedTrimmedAvg,
    FedYogi,
    Krum,
    MultiKrum,
    QFedAvg,
)
from pytorchexample import defense_registry, strategy_params
from pytorchexample.effective_config import build_effective_config, write_effective_config
from pytorchexample.trust_config import SHARED_DEFAULTS, resolve_trust_settings
from pytorchexample.task import (
    attack_config_limitations,
    eval_protocol_info,
    femnist_heldout_fraction,
    femnist_heldout_source,
    AttackEngine,
    describe_resolution,
    get_task_from_run_config,
    load_attack_config,
    load_centralized_dataset,
    test,
    evaluate_backdoor,
    backdoor_attack_possible,
)

# Create ServerApp
app = ServerApp()


def _arrays_all_finite(arrays: ArrayRecord) -> bool:
    """Return True if all array values are finite (no NaN/Inf)."""
    try:
        for nd in arrays.to_numpy_ndarrays():
            if not np.isfinite(nd).all():
                return False
        return True
    except Exception:
        # Best-effort: if we can't check, don't block training.
        return True


def _state_has_non_float(arrays: ArrayRecord) -> bool:
    try:
        return any(not _is_float_tensor(v) for v in arrays.to_torch_state_dict().values())
    except Exception:
        return False


def _float_only(arrays: ArrayRecord) -> ArrayRecord:
    sd = arrays.to_torch_state_dict()
    return ArrayRecord({k: v for k, v in sd.items() if _is_float_tensor(v)})


def _restore_non_float(aggregated: ArrayRecord, reference: ArrayRecord) -> ArrayRecord:
    """Put the reference model's non-float tensors (e.g. BatchNorm `num_batches_tracked`) back, in the reference key order."""
    agg = aggregated.to_torch_state_dict()
    ref = reference.to_torch_state_dict()
    return ArrayRecord({k: (agg[k] if k in agg else v) for k, v in ref.items()})


# Policy for non-floating-point model state (audit H9). Flower's robust strategies apply coordinate-wise medians,
# trimmed means or pairwise distances to EVERY tensor. For integer BatchNorm counters (`num_batches_tracked`)
# that either crashes (FedMedian, FedTrimmedAvg, Bulyan: TypeError) or lets a counter dominate Krum distances.
# So for these strategies only floating-point state is aggregated, and the server keeps its own value of integer
# buffers. Runs without integer buffers (e.g. simple-cnn) are not affected at all. FedAvg is left unchanged.
_FLOAT_ONLY_POLICY_STRATEGIES = (FedMedian, FedTrimmedAvg, Bulyan, MultiKrum)


class _SelectionRecorder:
    """Captures what a Krum-family defense REALLY selects during one `aggregate_train` call (audit H3/H4).

    It wraps the defense's own selection function for the duration of the call and records its inputs and outputs, so
    nothing is reconstructed afterwards. Krum and MultiKrum select once. Bulyan's selection is its first stage
    (theta clients); its final coordinate-wise trimming does not produce a per-client decision, which is recorded as
    stage "bulyan_stage1_selection". Defenses that only reweight (FoolsGold, FLRAM, ...) are not wrapped; their
    per-client weights are in trust_strategy_by_round.csv.
    """

    def __init__(self, strategy: Any, replies: List[Any]) -> None:
        self.strategy = strategy
        self.src_by_content = {id(getattr(r, "content", None)): _src_node_id(r) for r in replies}
        self.calls: List[Dict[str, Any]] = []
        self._undo: Any = None

    def _wrap(self, original: Any) -> Any:
        def wrapped(contents, num_malicious_nodes, num_nodes_to_select):
            out = original(contents, num_malicious_nodes=num_malicious_nodes, num_nodes_to_select=num_nodes_to_select)
            self.calls.append({
                "candidates": [self.src_by_content.get(id(c), -1) for c in contents],
                "selected": [self.src_by_content.get(id(c), -1) for c in out],
                "assumed_malicious": int(num_malicious_nodes), "num_to_select": int(num_nodes_to_select),
            })
            return out
        return wrapped

    def __enter__(self) -> "_SelectionRecorder":
        import flwr.serverapp.strategy.multikrum as mk

        st = self.strategy
        if isinstance(st, MultiKrum):          # Krum is a MultiKrum subclass
            orig = mk.select_multikrum
            mk.select_multikrum = self._wrap(orig)
            self._undo = lambda: setattr(mk, "select_multikrum", orig)
        elif isinstance(st, Bulyan):
            orig_rule = st.selection_rule
            st.selection_rule = self._wrap(orig_rule)
            self._undo = lambda: setattr(st, "selection_rule", orig_rule)
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._undo is not None:
            self._undo()

    def flush(self, engine: Any, server_round: int) -> None:
        name = "bulyan" if isinstance(self.strategy, Bulyan) else ("krum" if isinstance(self.strategy, Krum) else "multikrum")
        stage = "bulyan_stage1_selection" if name == "bulyan" else "selection"
        for c in self.calls:
            engine.record_defense_decision(
                server_round=int(server_round), defense=name, stage=stage, candidate_ids=c["candidates"],
                selected_ids=c["selected"], assumed_malicious_nodes=c["assumed_malicious"],
                num_to_select_configured=c["num_to_select"])


class AttackInjectedStrategyMixin:
    """Mixin that injects dynamic attacks in `aggregate_train`.

    Works with Flower ServerApp strategies (FedAvg/FedAdam/etc) which expose
    `configure_train` and `aggregate_train`.
    """

    def set_attack_engine(self, engine: AttackEngine) -> None:
        self._attack_engine = engine
        self._selected_by_round: dict[int, list[int]] = {}
        self._last_finite_global_arrays: ArrayRecord | None = None
        self._trust_csv_path: Path | None = None
        try:
            artifact_dir = getattr(engine, "artifact_dir", None)
            if artifact_dir is not None:
                summaries_dir = Path(artifact_dir) / "summaries"
                summaries_dir.mkdir(parents=True, exist_ok=True)
                self._trust_csv_path = summaries_dir / "trust_strategy_by_round.csv"
                if not self._trust_csv_path.exists():
                    self._trust_csv_path.write_text(
                        "round,strategy,client_id,trust_score,selected_for_aggregation,"
                        "update_norm,cosine_to_center,history_score,reputation,num_examples,details_json,"
                        "raw_score,processed_weight,effective_weight,warmup_active,excluded,fallback\n",
                        encoding="utf-8",
                    )
        except Exception:
            self._trust_csv_path = None

    def _log_trust_round(self, *, server_round: int, strategy: str, rows: List[Dict[str, Any]]) -> None:
        p = getattr(self, "_trust_csv_path", None)
        if p is None:
            return
        try:
            with p.open("a", encoding="utf-8") as f:
                for row in rows:
                    details = row.get("details") or {}
                    if not isinstance(details, dict):
                        details = {"value": str(details)}
                    f.write(
                        f"{int(server_round)},{str(strategy)},"
                        f"{int(row.get('client_id', -1))},"
                        f"{float(row.get('trust_score', 0.0)):.10g},"
                        f"{int(1 if bool(row.get('selected_for_aggregation', False)) else 0)},"
                        f"{float(row.get('update_norm', 0.0)):.10g},"
                        f"{float(row.get('cosine_to_center', 0.0)):.10g},"
                        f"{float(row.get('history_score', 0.0)):.10g},"
                        f"{float(row.get('reputation', 0.0)):.10g},"
                        f"{int(row.get('num_examples', 0) or 0)},"
                        f"{json.dumps(details, sort_keys=True).replace(',', ';')},"
                        f"{float(row.get('raw_score', row.get('trust_score', 0.0))):.10g},"
                        f"{float(row.get('processed_weight', 0.0)):.10g},"
                        f"{float(row.get('effective_weight', 0.0)):.10g},"
                        f"{int(1 if row.get('warmup_active') else 0)},"
                        f"{int(1 if row.get('excluded') else 0)},"
                        f"{int(1 if row.get('fallback') else 0)}\n"
                    )
        except (OSError, ValueError, TypeError) as exc:      # a lost trust log must be visible, not silent
            eng = getattr(self, "_attack_engine", None)
            if eng is not None:
                eng.record_warning(kind="log_write_failed", message=f"trust log could not be written: {exc}", server_round=int(server_round))
            else:
                print(f"[Trust] WARNING: trust log round {server_round} could not be written: {exc}")

    def configure_train(self, server_round: int, arrays: ArrayRecord, config: ConfigRecord, grid: Grid):
        engine = getattr(self, "_attack_engine", None)
        if engine is not None:
            engine.set_current_global_arrays(arrays)

        # Keep a rollback checkpoint of the last known-finite global model.
        if _arrays_all_finite(arrays):
            self._last_finite_global_arrays = arrays

        messages = list(super().configure_train(server_round, arrays, config, grid))
        selected: list[int] = []
        for m in messages:
            dst = getattr(getattr(m, "metadata", None), "dst_node_id", None)
            if dst is not None:
                try:
                    selected.append(int(dst))
                except Exception:
                    pass
        self._selected_by_round[int(server_round)] = selected

        # Plan round attack once here so clients can receive instructions
        # for dataset-poisoning attacks (label_flip/backdoor).
        if engine is not None:
            try:
                plan = engine.plan_round(server_round=int(server_round), selected_client_ids=list(selected))
            except Exception:
                plan = None

            if plan is not None:
                def _copy_config_record(cfg_rec: ConfigRecord) -> ConfigRecord:
                    """Return a fresh ConfigRecord instance with the same contents.

                    Some Flower strategies reuse the same ConfigRecord/RecordDict object across
                    all messages in a round. If we mutate in-place, values from the last client
                    can leak to all clients. This helper makes copying robust.
                    """
                    # 1) Try deepcopy (often works and preserves types)
                    try:
                        cfg_dc = copy.deepcopy(cfg_rec)
                        if isinstance(cfg_dc, ConfigRecord) and (cfg_dc is not cfg_rec):
                            return cfg_dc
                    except Exception:
                        pass

                    # 2) Try to rebuild from keys
                    try:
                        cfg_dict: dict = {}
                        keys = getattr(cfg_rec, "keys", None)
                        if callable(keys):
                            for k in list(keys()):
                                try:
                                    cfg_dict[k] = cfg_rec[k]
                                except Exception:
                                    continue
                            return ConfigRecord(cfg_dict)
                    except Exception:
                        pass

                    # 3) Final fallback: best-effort cast
                    try:
                        return ConfigRecord(dict(cfg_rec))  # type: ignore[arg-type]
                    except Exception:
                        return ConfigRecord({})

                for m in messages:
                    dst = getattr(getattr(m, "metadata", None), "dst_node_id", None)
                    if dst is None:
                        continue
                    try:
                        cid = int(dst)
                    except Exception:
                        continue

                    try:
                        cfg_rec = m.content["config"]
                    except Exception:
                        continue

                    # Always rebuild a fresh RecordDict per message with a copied ConfigRecord.
                    # This avoids cross-client leakage when Flower reuses objects.
                    cfg_rec_copy = _copy_config_record(cfg_rec)
                    try:
                        arrays_rec = m.content["arrays"]
                    except Exception:
                        arrays_rec = None

                    if arrays_rec is not None:
                        m.content = RecordDict({"arrays": arrays_rec, "config": cfg_rec_copy})
                    else:
                        m.content = RecordDict({"config": cfg_rec_copy})

                    cfg_rec = cfg_rec_copy

                    try:
                        engine.apply_client_attack_config(
                            server_round=int(server_round),
                            client_id=cid,
                            config=cfg_rec,
                        )
                    except Exception as exc:
                        # Training continues, but a client that did not get its attack settings must not go unnoticed:
                        # the run's attack accounting would otherwise be wrong without any trace.
                        engine.record_warning(kind="client_attack_config_not_delivered",
                                              message=f"client {cid}: {exc!r}", server_round=int(server_round))
        return messages

    def configure_evaluate(self, server_round: int, arrays: ArrayRecord, config: ConfigRecord, grid: Grid):
        messages = list(super().configure_evaluate(server_round, arrays, config, grid))

        # Add server_round to evaluation config so client-side eval metrics can be
        # plotted against true rounds (instead of inferred event indices).
        for m in messages:
            try:
                cfg_rec = m.content["config"]
            except Exception:
                continue

            dst = getattr(getattr(m, "metadata", None), "dst_node_id", None)
            client_id = None
            if dst is not None:
                try:
                    client_id = int(dst)
                except Exception:
                    client_id = None

            try:
                cfg_dict = {k: cfg_rec[k] for k in cfg_rec.keys()}  # type: ignore[attr-defined]
                cfg_dict["server_round"] = int(server_round)
                if client_id is not None:
                    cfg_dict["client_id"] = int(client_id)
                cfg_rec_copy = ConfigRecord(cfg_dict)

                try:
                    arrays_rec = m.content["arrays"]
                except Exception:
                    arrays_rec = None

                if arrays_rec is not None:
                    m.content = RecordDict({"arrays": arrays_rec, "config": cfg_rec_copy})
                else:
                    m.content = RecordDict({"config": cfg_rec_copy})
            except Exception:
                # Best-effort: fall back to in-place mutation.
                try:
                    cfg_rec["server_round"] = int(server_round)
                    if client_id is not None:
                        cfg_rec["client_id"] = int(client_id)
                except Exception:
                    pass

        return messages

    def aggregate_evaluate(self, server_round: int, replies):
        replies_list = list(replies)
        result = super().aggregate_evaluate(server_round, iter(replies_list))

        engine = getattr(self, "_attack_engine", None)
        if engine is not None:
            try:
                cfg = engine.attack_config
                if (str(getattr(cfg, "adaptive_reward_source", "server")).strip().lower() == "client"
                        and str(cfg.mode).strip().lower() == "adaptive"):
                    plan = engine._round_plan.get(int(server_round), {})
                    malicious_ids = set(int(x) for x in (plan.get("malicious_client_ids") or []))

                    if malicious_ids:
                        malicious_metrics = {}
                        for msg in replies_list:
                            src = getattr(getattr(msg, "metadata", None), "src_node_id", None)
                            if src is None:
                                continue
                            cid = int(src)
                            if cid not in malicious_ids:
                                continue
                            try:
                                mr = msg.content["metrics"]
                                md = {}
                                for k in mr.keys():
                                    try:
                                        md[str(k)] = float(mr[k])
                                    except Exception:
                                        continue
                                malicious_metrics[cid] = md
                            except Exception:
                                continue

                        if malicious_metrics:
                            engine.observe_malicious_client_evaluate(
                                server_round=int(server_round),
                                malicious_client_metrics=malicious_metrics,
                            )
            except Exception as exc:  # visible, but must not stop training
                engine.record_warning(kind="observe_client_evaluate_failed", message=repr(exc), server_round=int(server_round))

        return result

    def aggregate_train(self, server_round: int, replies):
        replies_list = list(replies)
        engine = getattr(self, "_attack_engine", None)
        if engine is not None:
            selected = self._selected_by_round.get(int(server_round))
            if not selected:
                selected = []
                for r in replies_list:
                    src = getattr(getattr(r, "metadata", None), "src_node_id", None)
                    if src is not None:
                        try:
                            selected.append(int(src))
                        except Exception:
                            pass
            engine.maybe_inject_attacks(
                server_round=int(server_round),
                selected_client_ids=list(selected),
                replies=replies_list,
            )


        recorder = _SelectionRecorder(self, replies_list)
        reference = getattr(self, "_last_finite_global_arrays", None)
        float_only = False
        originals: list[tuple[Any, Any]] = []
        if isinstance(self, _FLOAT_ONLY_POLICY_STRATEGIES) and reference is not None and _state_has_non_float(reference):
            float_only = True
            for r in replies_list:
                try:
                    originals.append((r, r.content["arrays"]))
                    r.content["arrays"] = _float_only(r.content["arrays"])
                except Exception:       # a reply without arrays is an error reply: flwr handles it
                    originals = [o for o in originals if o[0] is not r]
        try:
            with recorder:
                aggregated_arrays, aggregated_metrics = super().aggregate_train(server_round, replies_list)
        finally:
            for r, arr in originals:
                r.content["arrays"] = arr
        if float_only and aggregated_arrays is not None:
            aggregated_arrays = _restore_non_float(aggregated_arrays, reference)
        if engine is not None and recorder.calls:
            try:
                recorder.flush(engine, int(server_round))
            except Exception as exc:     # telemetry must not stop training, but must not vanish either
                engine.record_warning(kind="defense_decision_logging_failed", message=repr(exc), server_round=int(server_round))
        if engine is not None and aggregated_arrays is None:
            engine.record_warning(kind="aggregation_returned_no_model",
                                  message="the defense produced no aggregate this round (for example Bulyan with too few replies); the global model is unchanged",
                                  server_round=int(server_round))

        # If the aggregated global model becomes non-finite, training metrics can
        # collapse into constant accuracy (~class-0 fraction on MNIST) and NaN loss.
        # Reject the update and roll back to the last known-finite global model.
        if aggregated_arrays is not None and not _arrays_all_finite(aggregated_arrays):
            fallback = getattr(self, "_last_finite_global_arrays", None)
            print(
                "WARNING: Aggregated global arrays contain NaN/Inf; "
                "reverting to last finite global model.",
                flush=True,
            )
            if engine is not None:
                engine.record_warning(kind="non_finite_global_update_rolled_back",
                                      message="aggregate contained NaN/Inf; reverted to the last finite global model",
                                      server_round=int(server_round))
            if aggregated_metrics is None:
                aggregated_metrics = MetricRecord({})
            try:
                aggregated_metrics["non_finite_global_update"] = 1.0
            except Exception:
                pass
            if fallback is not None:
                return fallback, aggregated_metrics
            return aggregated_arrays, aggregated_metrics

        if aggregated_arrays is not None and _arrays_all_finite(aggregated_arrays):
            self._last_finite_global_arrays = aggregated_arrays

        return aggregated_arrays, aggregated_metrics


class AttackFedAvg(AttackInjectedStrategyMixin, FedAvg):
    pass


class AttackFedAvgM(AttackInjectedStrategyMixin, FedAvgM):
    pass


class AttackFedProx(AttackInjectedStrategyMixin, FedProx):
    pass


class AttackQFedAvg(AttackInjectedStrategyMixin, QFedAvg):
    pass


class AttackFedAdagrad(AttackInjectedStrategyMixin, FedAdagrad):
    pass


class AttackFedAdam(AttackInjectedStrategyMixin, FedAdam):
    pass


class AttackFedYogi(AttackInjectedStrategyMixin, FedYogi):
    pass


class AttackFedMedian(AttackInjectedStrategyMixin, FedMedian):
    pass


class AttackFedTrimmedAvg(AttackInjectedStrategyMixin, FedTrimmedAvg):
    pass


class AttackKrum(AttackInjectedStrategyMixin, Krum):
    pass


class AttackMultiKrum(AttackInjectedStrategyMixin, MultiKrum):
    pass


class AttackBulyan(AttackInjectedStrategyMixin, Bulyan):
    pass


# ---------------------------------------------------------------------------
# FLTrust (Cao et al., 2021) — trust-score robust aggregation
# ---------------------------------------------------------------------------
# Two variants, selected with `fltrust-variant` and recorded in the trust log (strategy column) and effective config:
#
#   "framework" (default, the variant every earlier run of this repo used; NOT the paper's algorithm):
#       trust score = ReLU(cosine(client update, server root update)); the weight goes through the shared trust layer
#       (strength/floor/warmup), is multiplied by the client's num_examples, normalised, and the client MODELS are
#       averaged. Client updates are NOT rescaled to the server update's norm, and the server update is not applied.
#   "faithful" (opt-in, Cao et al. 2021, Algorithm 1):
#       g = sum_i TS_i * (||g0|| / ||g_i||) * g_i / sum_i TS_i,   new_model = model + global_lr * g
#       (global_lr = 1.0 here; g0 = server update from the root data). num_examples, floor and warmup are NOT used,
#       so the trust-* settings have no effect. If every TS is 0 the global model is left unchanged.
#       Only floating-point state is updated; integer buffers (BatchNorm counters) keep the server value.
# The root set is a stratified subsample of the dataset's train data (see `fltrust-root-size`).

class FLTrustStrategy(FedAvg):
    """FLTrust aggregation built on top of FedAvg's client selection logic."""

    def __init__(
        self,
        root_dataloader,
        model_factory,
        device,
        server_lr: float = 0.1,
        server_epochs: int = 1,
        trust_strength: float = SHARED_DEFAULTS["strength"],
        min_weight: float = SHARED_DEFAULTS["min_weight"],
        warmup_rounds: int = int(SHARED_DEFAULTS["warmup_rounds"]),
        variant: str = "framework",
        **kwargs,
    ):
        super().__init__(**kwargs)
        variant = str(variant or "framework").strip().lower()
        if variant not in {"framework", "faithful"}:
            raise ValueError(f"fltrust-variant must be 'framework' or 'faithful', got {variant!r}")
        self._fltrust_variant = variant
        self._fltrust_root_loader = root_dataloader
        self._fltrust_model_factory = model_factory
        self._fltrust_device = device
        self._fltrust_lr = server_lr
        self._fltrust_epochs = server_epochs
        self._trust_strength = float(max(0.0, min(1.0, trust_strength)))
        self._trust_min_weight = float(max(0.0, min(1.0, min_weight)))
        self._trust_warmup_rounds = int(max(0, warmup_rounds))

    # -- aggregation ---------------------------------------------------------
    def aggregate_train(self, server_round: int, replies):
        replies_list = list(replies)
        global_arrays = getattr(self, "_last_finite_global_arrays", None)
        if global_arrays is None or not replies_list:
            return super().aggregate_train(server_round, replies_list)

        global_sd = global_arrays.to_torch_state_dict()
        param_keys = list(global_sd.keys())

        # 1. Server update via training on root data ----------------------
        srv = self._fltrust_model_factory()
        srv.load_state_dict({k: v.clone() for k, v in global_sd.items()})
        srv.to(self._fltrust_device)
        srv.train()
        opt = torch.optim.SGD(srv.parameters(), lr=self._fltrust_lr)
        crit = torch.nn.CrossEntropyLoss()
        for _epoch in range(self._fltrust_epochs):
            for batch in self._fltrust_root_loader:
                inputs = batch["img"].to(self._fltrust_device) if "img" in batch else batch["x"].to(self._fltrust_device)
                labels = batch["label"].to(self._fltrust_device)
                opt.zero_grad()
                crit(srv(inputs), labels).backward()
                opt.step()

        srv_sd = srv.state_dict()
        srv_flat = torch.cat([(srv_sd[k].cpu().float() - global_sd[k].cpu().float()).flatten() for k in param_keys])
        srv_norm = torch.norm(srv_flat).item()
        if srv_norm < 1e-10:
            return super().aggregate_train(server_round, replies_list)

        # 2. Score each client update -------------------------------------
        client_flats: list[torch.Tensor] = []
        client_ids: list[int] = []
        trust_scores: list[float] = []
        trust_rows: list[dict[str, Any]] = []
        for reply in replies_list:
            try:
                c_sd = reply.content["arrays"].to_torch_state_dict()
            except Exception:
                continue
            c_flat = torch.cat([(c_sd[k].cpu().float() - global_sd[k].cpu().float()).flatten() for k in param_keys])
            c_norm = torch.norm(c_flat).item()
            if c_norm < 1e-10:
                ts = 0.0
            else:
                ts = max(0.0, float(torch.dot(srv_flat, c_flat) / (srv_norm * c_norm)))
            client_flats.append(c_flat)
            cid = _src_node_id(reply)
            client_ids.append(int(cid))
            trust_scores.append(ts)
            trust_rows.append(
                {
                    "client_id": int(cid),
                    "trust_score": float(ts),
                    "selected_for_aggregation": bool(ts > 1e-10),
                    "update_norm": float(c_norm),
                    "cosine_to_center": float(ts),
                    "history_score": 0.0,
                    "reputation": float(ts),
                    "num_examples": int(_num_examples(reply)),
                    "details": {
                        "server_update_norm": float(srv_norm),
                        "trust_strength": float(self._trust_strength),
                        "min_weight": float(self._trust_min_weight),
                        "warmup_rounds": int(self._trust_warmup_rounds),
                    },
                }
            )

        total_ts = sum(trust_scores)
        if not client_flats:
            return super().aggregate_train(server_round, replies_list)

        if self._fltrust_variant == "faithful":
            return self._aggregate_faithful(server_round, global_sd, param_keys, srv_flat, srv_norm,
                                            client_flats, client_ids, trust_scores, trust_rows, total_ts)

        raw_weights = {
            int(cid): float(max(0.0, min(1.0, ts)))
            for cid, ts in zip(client_ids, trust_scores)
        }
        # Default framework mode: aggregate ordinary client deltas with a FedAvg-compatible trust
        # multiplier (strength 1 / floor 0 = hard trust weighting). Telemetry comes from this aggregation.
        arrays, effective_weights, _report = _finish_trust_round(
            self, server_round=int(server_round), name="fltrust", rows=trust_rows, raw_weights=raw_weights,
            client_ids=client_ids, replies_list=replies_list, global_state=global_sd,
        )
        for row in trust_rows:   # legacy column: for FLTrust "reputation" has always been the processed weight
            row["reputation"] = float(row.get("processed_weight", 0.0))
        if arrays is None:
            return super().aggregate_train(server_round, replies_list)

        selected_count = sum(1 for w in effective_weights.values() if float(w) > 0.0)
        agg_metrics = MetricRecord({
            "fltrust_avg_trust": float(total_ts / len(trust_scores)),
            "fltrust_zero_trust_count": float(sum(1 for t in trust_scores if t < 1e-10)),
            "fltrust_selected_count": float(selected_count),
        })
        return arrays, agg_metrics

    def _aggregate_faithful(self, server_round, global_sd, param_keys, srv_flat, srv_norm,
                            client_flats, client_ids, trust_scores, trust_rows, total_ts):
        """Cao et al. 2021, Algorithm 1 (see the header comment). Telemetry rows are logged from this same computation."""
        if total_ts <= 1e-12:
            agg_flat = torch.zeros_like(srv_flat)       # nobody is trusted: keep the global model
            shares = {cid: 0.0 for cid in client_ids}
        else:
            agg_flat = torch.zeros_like(srv_flat)
            for flat, ts in zip(client_flats, trust_scores):
                n = torch.norm(flat).item()
                if ts > 0.0 and n >= 1e-10:
                    agg_flat += (ts / total_ts) * (srv_norm / n) * flat
            shares = {cid: ts / total_ts for cid, ts in zip(client_ids, trust_scores)}
        new_state: Dict[str, torch.Tensor] = {}
        offset = 0
        for k in param_keys:
            ref = global_sd[k]
            n_el = ref.numel()
            if torch.is_floating_point(ref):
                step = agg_flat[offset:offset + n_el].view_as(ref).to(ref.dtype)
                new_state[k] = ref.cpu() + step
            else:
                new_state[k] = ref.cpu().clone()          # integer buffers keep the server value
            offset += n_el
        for row in trust_rows:
            cid = int(row["client_id"])
            row["selected_for_aggregation"] = shares.get(cid, 0.0) > 0.0
            row["raw_score"] = float(row["trust_score"])
            row["processed_weight"] = float(row["trust_score"])
            row["effective_weight"] = float(shares.get(cid, 0.0))
            row["warmup_active"] = False
            row["excluded"] = shares.get(cid, 0.0) <= 0.0
            row["fallback"] = False
            row["reputation"] = float(row["trust_score"])
            row.setdefault("details", {})["variant"] = "faithful"
        if hasattr(self, "_log_trust_round"):
            self._log_trust_round(server_round=int(server_round), strategy="fltrust-faithful", rows=trust_rows)
        _engine = getattr(self, "_attack_engine", None)
        if _engine is not None:
            _engine.record_weight_share(server_round=int(server_round), defense="fltrust-faithful", weights_by_client=shares)
        agg_metrics = MetricRecord({
            "fltrust_avg_trust": float(total_ts / len(trust_scores)),
            "fltrust_zero_trust_count": float(sum(1 for t in trust_scores if t < 1e-10)),
            "fltrust_selected_count": float(sum(1 for s in shares.values() if s > 0.0)),
        })
        return ArrayRecord(new_state), agg_metrics

class AttackFLTrust(AttackInjectedStrategyMixin, FLTrustStrategy):
    pass


# ---------------------------------------------------------------------------
# Trust-based robust aggregation helpers and strategies
# ---------------------------------------------------------------------------

def _byzantine_cap(strategy_name: str, n: int) -> Optional[int]:
    """Return the max Byzantine nodes the defense can tolerate, or None if unconstrained.

    Bulyan requires n >= 4f + 3  →  max f = (n - 3) // 4
    Krum / MultiKrum require n >= 2f + 3  →  max f = (n - 3) // 2
    All other strategies have no strict Byzantine bound on num_malicious_nodes.
    """
    s = strategy_name.lower()
    if s == "bulyan":
        return max(0, (n - 3) // 4)
    if s in {"krum", "multikrum"}:
        return max(0, (n - 3) // 2)
    return None


def _src_node_id(reply: Any) -> int:
    try:
        return int(getattr(getattr(reply, "metadata", None), "src_node_id", -1) or -1)
    except Exception:
        return -1


def _num_examples(reply: Any) -> int:
    try:
        metrics = reply.content.get("metrics")
    except Exception:
        metrics = None
    if metrics is None:
        return 1
    for key in ("num-examples", "num_examples"):
        try:
            return int(metrics[key])
        except Exception:
            pass
        try:
            getter = getattr(metrics, "get", None)
            if callable(getter):
                return int(getter(key, 1))
        except Exception:
            pass
    return 1


def _is_float_tensor(t: torch.Tensor) -> bool:
    return torch.is_floating_point(t) or t.dtype.is_complex


def _reply_state(reply: Any) -> Optional[Dict[str, torch.Tensor]]:
    try:
        return reply.content["arrays"].to_torch_state_dict()
    except Exception:
        return None


def _flatten_delta(
    state: Dict[str, torch.Tensor],
    global_state: Dict[str, torch.Tensor],
) -> Tuple[Optional[torch.Tensor], List[str]]:
    parts: List[torch.Tensor] = []
    keys: List[str] = []
    for k, t_global in global_state.items():
        t_client = state.get(k)
        if not isinstance(t_client, torch.Tensor) or not isinstance(t_global, torch.Tensor):
            continue
        if not _is_float_tensor(t_client) or not _is_float_tensor(t_global):
            continue
        d = (t_client.detach().cpu().float() - t_global.detach().cpu().float()).flatten()
        if not torch.isfinite(d).all():
            return None, []
        parts.append(d)
        keys.append(k)
    if not parts:
        return None, []
    return torch.cat(parts), keys


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    an = float(torch.norm(a).item())
    bn = float(torch.norm(b).item())
    if an <= 1e-12 or bn <= 1e-12:
        return 0.0
    return float(torch.dot(a, b).item() / (an * bn))


def _aggregate_state_from_weights(
    *,
    replies: List[Any],
    global_state: Dict[str, torch.Tensor],
    weights_by_client: Dict[int, float],
    report: Optional[Dict[str, Any]] = None,
) -> Optional[ArrayRecord]:
    """Weighted average of client deltas. If `report` is given it receives the REALISED per-client share
    (processed weight x examples, normalised) of the clients that were actually consumed, and `fallback`."""
    weighted_total = 0.0
    used: Dict[int, float] = {}
    agg: Dict[str, torch.Tensor] = {}
    initialized = False

    for reply in replies:
        cid = _src_node_id(reply)
        trust = float(max(0.0, weights_by_client.get(cid, 0.0)))
        if trust <= 0.0:
            continue
        state = _reply_state(reply)
        if state is None:
            continue
        weight = trust * float(max(1, _num_examples(reply)))
        if weight <= 0.0:
            continue

        if not initialized:
            for k, t_global in global_state.items():
                if isinstance(t_global, torch.Tensor) and _is_float_tensor(t_global):
                    agg[k] = torch.zeros_like(t_global.detach().cpu().float())
            initialized = True

        for k, t_global in global_state.items():
            t_client = state.get(k)
            if not isinstance(t_client, torch.Tensor) or not isinstance(t_global, torch.Tensor):
                continue
            if not _is_float_tensor(t_client) or not _is_float_tensor(t_global):
                continue
            d = t_client.detach().cpu().float() - t_global.detach().cpu().float()
            if not torch.isfinite(d).all():
                continue
            agg[k] += d * float(weight)
        weighted_total += float(weight)
        used[int(cid)] = used.get(int(cid), 0.0) + float(weight)

    if report is not None:
        report["fallback"] = bool(weighted_total <= 0.0 or not initialized)
        report["shares"] = {c: w / weighted_total for c, w in used.items()} if weighted_total > 0.0 else {}
    if weighted_total <= 0.0 or not initialized:
        return None

    out: Dict[str, torch.Tensor] = {}
    for k, t_global in global_state.items():
        if isinstance(t_global, torch.Tensor) and _is_float_tensor(t_global) and k in agg:
            out[k] = (t_global.detach().cpu().float() + agg[k] / float(weighted_total)).to(t_global.dtype)
        else:
            out[k] = t_global.detach().cpu() if isinstance(t_global, torch.Tensor) else t_global
    return ArrayRecord(out)


def _trust_breakdown(
    *,
    raw_weights: Dict[int, float],
    client_ids: List[int],
    server_round: int,
    trust_strength: float,
    min_weight: float,
    warmup_rounds: int,
) -> Dict[int, Dict[str, Any]]:
    """Per-client trust processing, step by step (the single implementation).

    1. raw       the defense's own score, clipped to [0, 1]
    2. blended   (1 - strength) + strength * raw      (strength 0 = plain average weight, 1 = raw score)
    3. processed blended, floored at `min_weight` unless it is exactly 0, clipped to [0, 1]
    During warmup (round <= warmup_rounds) processed is 1.0 for everyone (the defense is off).
    The final aggregation weight additionally multiplies by the client's example count and is
    normalised across clients; that happens in `_aggregate_state_from_weights`.
    """

    ids = [int(x) for x in client_ids]
    strength = float(max(0.0, min(1.0, trust_strength)))
    floor = float(max(0.0, min(1.0, min_weight)))
    warm = int(server_round) <= int(max(0, warmup_rounds))
    out: Dict[int, Dict[str, Any]] = {}
    for cid in ids:
        raw = raw_weights.get(int(cid), 0.0)
        raw = 0.0 if not math.isfinite(float(raw)) else float(max(0.0, min(1.0, raw)))   # NaN/inf score = no trust
        blended = (1.0 - strength) + strength * raw
        if warm:
            processed = 1.0
        else:
            processed = max(floor, blended) if blended > 0.0 else 0.0
            processed = float(max(0.0, min(1.0, processed)))
        out[int(cid)] = {"raw": raw, "blended": float(blended), "processed": float(processed), "warmup_active": warm}
    return out


def _effective_trust_weights(
    *,
    raw_weights: Dict[int, float],
    client_ids: List[int],
    server_round: int,
    trust_strength: float,
    min_weight: float,
    warmup_rounds: int,
) -> Dict[int, float]:
    """Processed trust weight per client (see `_trust_breakdown` for the exact order of operations)."""

    bd = _trust_breakdown(raw_weights=raw_weights, client_ids=client_ids, server_round=server_round,
                          trust_strength=trust_strength, min_weight=min_weight, warmup_rounds=warmup_rounds)
    return {cid: float(v["processed"]) for cid, v in bd.items()}


def _finish_trust_round(
    strategy: Any,
    *,
    server_round: int,
    name: str,
    rows: List[Dict[str, Any]],
    raw_weights: Dict[int, float],
    client_ids: List[int],
    replies_list: List[Any],
    global_state: Dict[str, torch.Tensor],
    processed: Optional[Dict[int, float]] = None,
) -> Tuple[Optional[ArrayRecord], Dict[int, float], Dict[str, Any]]:
    """Process trust, aggregate, and log trust telemetry taken from that real aggregation.

    `processed` (plugin defenses) supplies final per-client weights directly and skips the shared blend/floor/warmup.

    Returns (arrays or None when the caller must fall back to FedAvg, processed weights, report).
    Rows are logged in every case, including the fallback case, with `fallback=1`.
    """

    if processed is None:
        bd = _trust_breakdown(raw_weights=raw_weights, client_ids=client_ids, server_round=server_round,
                              trust_strength=strategy._trust_strength, min_weight=strategy._trust_min_weight,
                              warmup_rounds=strategy._trust_warmup_rounds)
    else:
        bd = {int(c): {"raw": float(raw_weights.get(int(c), 0.0)), "blended": float(processed[int(c)]),
                       "processed": float(processed[int(c)]), "warmup_active": False} for c in client_ids}
    weights = {cid: float(v["processed"]) for cid, v in bd.items()}
    report: Dict[str, Any] = {}
    arrays = _aggregate_state_from_weights(replies=replies_list, global_state=global_state,
                                           weights_by_client=weights, report=report)
    fallback = arrays is None
    if fallback:
        # The caller will run plain FedAvg over every reply: shares are the example-count shares.
        ex = {_src_node_id(r): float(max(1, _num_examples(r))) for r in replies_list}
        tot = sum(ex.values()) or 1.0
        report["shares"] = {cid: n / tot for cid, n in ex.items()}
    shares = report.get("shares", {})
    for row in rows:
        cid = int(row["client_id"])
        b = bd.get(cid, {})
        share = float(shares.get(cid, 0.0))
        row["selected_for_aggregation"] = share > 0.0
        row["raw_score"] = float(b.get("raw", 0.0))
        row["processed_weight"] = float(b.get("processed", 0.0))
        row["effective_weight"] = share
        row["warmup_active"] = bool(b.get("warmup_active", False))
        row["excluded"] = share <= 0.0
        row["fallback"] = bool(fallback)
        row.setdefault("details", {})["effective_weight"] = float(b.get("processed", 0.0))
    if hasattr(strategy, "_log_trust_round"):
        strategy._log_trust_round(server_round=int(server_round), strategy=name, rows=rows)
    _engine = getattr(strategy, "_attack_engine", None)
    if _engine is not None and not fallback:
        _engine.record_weight_share(server_round=int(server_round), defense=name,
                                    weights_by_client={int(c): float(s) for c, s in shares.items()})
    return arrays, weights, report


def _collect_update_records(
    replies: List[Any],
    global_arrays: Optional[ArrayRecord],
) -> Tuple[Optional[Dict[str, torch.Tensor]], List[Dict[str, Any]]]:
    if global_arrays is None:
        return None, []
    try:
        global_state = global_arrays.to_torch_state_dict()
    except Exception:
        return None, []

    records: List[Dict[str, Any]] = []
    for reply in replies:
        state = _reply_state(reply)
        if state is None:
            continue
        delta, _keys = _flatten_delta(state, global_state)
        if delta is None:
            continue
        cid = _src_node_id(reply)
        records.append(
            {
                "reply": reply,
                "client_id": int(cid),
                "num_examples": int(max(1, _num_examples(reply))),
                "delta": delta,
                "norm": float(torch.norm(delta).item()),
            }
        )
    return global_state, records


def _metric_record_from_trust(
    *,
    strategy: str,
    trust_scores: List[float],
    selected_count: int,
    total_count: int,
) -> MetricRecord:
    vals = [float(x) for x in trust_scores]
    if vals:
        avg = float(sum(vals) / len(vals))
        mn = float(min(vals))
        mx = float(max(vals))
    else:
        avg = mn = mx = 0.0
    prefix = str(strategy).replace("-", "_")
    return MetricRecord(
        {
            f"{prefix}_avg_trust": avg,
            f"{prefix}_min_trust": mn,
            f"{prefix}_max_trust": mx,
            f"{prefix}_selected_count": float(selected_count),
            f"{prefix}_total_count": float(total_count),
        }
    )


class FoolsGoldStrategy(FedAvg):
    """FoolsGold-inspired historical-similarity trust weighting.

    This compact implementation keeps cumulative client update histories and
    down-weights clients whose histories are highly cosine-similar to others.
    """

    def __init__(
        self,
        *,
        epsilon: float = 1e-6,
        trust_strength: float = SHARED_DEFAULTS["strength"],
        min_weight: float = SHARED_DEFAULTS["min_weight"],
        warmup_rounds: int = int(SHARED_DEFAULTS["warmup_rounds"]),
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._fg_history: Dict[int, torch.Tensor] = {}
        self._fg_epsilon = float(epsilon)
        self._trust_strength = float(max(0.0, min(1.0, trust_strength)))
        self._trust_min_weight = float(max(0.0, min(1.0, min_weight)))
        self._trust_warmup_rounds = int(max(0, warmup_rounds))

    def aggregate_train(self, server_round: int, replies):
        replies_list = list(replies)
        global_arrays = getattr(self, "_last_finite_global_arrays", None)
        global_state, records = _collect_update_records(replies_list, global_arrays)
        if global_state is None or not records:
            return super().aggregate_train(server_round, replies_list)

        for rec in records:
            cid = int(rec["client_id"])
            d = rec["delta"].detach().cpu().float()
            old = self._fg_history.get(cid)
            self._fg_history[cid] = d.clone() if old is None or old.shape != d.shape else old + d

        ids = [int(r["client_id"]) for r in records]
        hist = [self._fg_history[int(cid)].detach().cpu().float() for cid in ids]
        max_sims: Dict[int, float] = {int(cid): 0.0 for cid in ids}
        for i, cid_i in enumerate(ids):
            for j, cid_j in enumerate(ids):
                if i == j:
                    continue
                sim = max(0.0, _cosine(hist[i], hist[j]))
                max_sims[int(cid_i)] = max(float(max_sims[int(cid_i)]), float(sim))

        raw = {cid: max(0.0, 1.0 - float(max_sims[cid])) for cid in ids}
        mx = max(raw.values()) if raw else 0.0
        raw_weights = {cid: (raw[cid] / mx if mx > self._fg_epsilon else 1.0) for cid in ids}
        raw_weights = {cid: float(max(0.0, min(1.0, w))) for cid, w in raw_weights.items()}
        rows: List[Dict[str, Any]] = []
        for rec in records:
            cid = int(rec["client_id"])
            rows.append(
                {
                    "client_id": cid,
                    "trust_score": float(raw_weights.get(cid, 0.0)),
                    "update_norm": float(rec["norm"]),
                    "cosine_to_center": 0.0,
                    "history_score": float(max_sims.get(cid, 0.0)),
                    "reputation": float(raw_weights.get(cid, 0.0)),
                    "num_examples": int(rec["num_examples"]),
                    "details": {
                        "max_history_cosine": float(max_sims.get(cid, 0.0)),
                        "trust_strength": float(self._trust_strength),
                        "min_weight": float(self._trust_min_weight),
                        "warmup_rounds": int(self._trust_warmup_rounds),
                    },
                }
            )
        arrays, weights, _report = _finish_trust_round(
            self, server_round=int(server_round), name="foolsgold", rows=rows, raw_weights=raw_weights,
            client_ids=ids, replies_list=replies_list, global_state=global_state,
        )
        for row in rows:   # legacy column: for FoolsGold "reputation" has always been the processed weight
            row["reputation"] = float(row.get("processed_weight", 0.0))
        if arrays is None:
            return super().aggregate_train(server_round, replies_list)

        metrics = _metric_record_from_trust(
            strategy="foolsgold",
            trust_scores=[float(raw_weights.get(cid, 0.0)) for cid in ids],
            selected_count=sum(1 for cid in ids if float(weights.get(cid, 0.0)) > 0.0),
            total_count=len(ids),
        )
        torch.cuda.empty_cache()
        return arrays, metrics


class FLRAMStrategy(FedAvg):
    """FLRAM-inspired credibility-weighted aggregation.

    Scores each update by robust norm consistency, direction agreement with the
    median update, and sign agreement. Updates below `min_score` are excluded.
    """

    def __init__(
        self,
        *,
        min_score: float = 0.05,
        trust_strength: float = SHARED_DEFAULTS["strength"],
        min_weight: float = SHARED_DEFAULTS["min_weight"],
        warmup_rounds: int = int(SHARED_DEFAULTS["warmup_rounds"]),
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._flram_min_score = float(max(0.0, min_score))
        self._trust_strength = float(max(0.0, min(1.0, trust_strength)))
        self._trust_min_weight = float(max(0.0, min(1.0, min_weight)))
        self._trust_warmup_rounds = int(max(0, warmup_rounds))

    def aggregate_train(self, server_round: int, replies):
        replies_list = list(replies)
        global_arrays = getattr(self, "_last_finite_global_arrays", None)
        global_state, records = _collect_update_records(replies_list, global_arrays)
        if global_state is None or not records:
            return super().aggregate_train(server_round, replies_list)

        stack = torch.stack([r["delta"] for r in records], dim=0)
        center = torch.median(stack, dim=0).values
        center_sign = torch.sign(center)
        norms = [float(r["norm"]) for r in records]
        med_norm = float(np.median(norms)) if norms else 0.0
        mad = float(np.median([abs(x - med_norm) for x in norms])) if norms else 0.0
        scale = max(mad * 1.4826, 1e-8)

        raw_weights: Dict[int, float] = {}
        rows: List[Dict[str, Any]] = []
        for rec in records:
            cid = int(rec["client_id"])
            d = rec["delta"]
            norm = float(rec["norm"])
            z = abs(norm - med_norm) / scale
            norm_score = math.exp(-0.5 * min(25.0, z * z))
            cos = _cosine(d, center)
            dir_score = max(0.0, (cos + 1.0) / 2.0)
            if center_sign.numel() > 0:
                sign_score = float(torch.mean((torch.sign(d) == center_sign).float()).item())
            else:
                sign_score = 0.0
            score = float(max(0.0, min(1.0, norm_score * dir_score * sign_score)))
            if score < self._flram_min_score:
                score = 0.0
            raw_weights[cid] = score
            rows.append(
                {
                    "client_id": cid,
                    "trust_score": score,
                    "selected_for_aggregation": score > 0.0,
                    "update_norm": norm,
                    "cosine_to_center": cos,
                    "history_score": sign_score,
                    "reputation": score,
                    "num_examples": int(rec["num_examples"]),
                    "details": {
                        "norm_z": float(z),
                        "norm_score": float(norm_score),
                        "direction_score": float(dir_score),
                        "sign_score": float(sign_score),
                        "median_norm": float(med_norm),
                        "mad": float(mad),
                        "trust_strength": float(self._trust_strength),
                        "min_weight": float(self._trust_min_weight),
                        "warmup_rounds": int(self._trust_warmup_rounds),
                    },
                }
            )

        arrays, weights, _report = _finish_trust_round(
            self, server_round=int(server_round), name="flram", rows=rows, raw_weights=raw_weights,
            client_ids=[int(r["client_id"]) for r in records], replies_list=replies_list, global_state=global_state,
        )
        for row in rows:  # kept for backward compatibility: for FLRAM "reputation" has always been the processed weight
            row["reputation"] = float(row.get("processed_weight", 0.0))
        if arrays is None:
            return super().aggregate_train(server_round, replies_list)

        metrics = _metric_record_from_trust(
            strategy="flram",
            trust_scores=[float(raw_weights.get(int(r["client_id"]), 0.0)) for r in records],
            selected_count=sum(1 for v in weights.values() if float(v) > 0.0),
            total_count=len(records),
        )
        torch.cuda.empty_cache()
        return arrays, metrics


class MABRFLStrategy(FedAvg):
    """MAB-RFL-inspired reputation trust weighting.

    A lightweight centralized adaptation: current-round coherence scores update a
    per-client reputation, and aggregation weights mix reputation with the current
    score. This makes delayed-onset and reputation-farming attacks measurable.
    """

    def __init__(
        self,
        *,
        reputation_decay: float = 0.8,
        current_weight: float = 0.5,
        min_score: float = 0.05,
        trust_strength: float = SHARED_DEFAULTS["strength"],
        min_weight: float = SHARED_DEFAULTS["min_weight"],
        warmup_rounds: int = int(SHARED_DEFAULTS["warmup_rounds"]),
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._mab_reputation: Dict[int, float] = {}
        self._mab_decay = float(max(0.0, min(0.999, reputation_decay)))
        self._mab_current_weight = float(max(0.0, min(1.0, current_weight)))
        self._mab_min_score = float(max(0.0, min_score))
        self._trust_strength = float(max(0.0, min(1.0, trust_strength)))
        self._trust_min_weight = float(max(0.0, min(1.0, min_weight)))
        self._trust_warmup_rounds = int(max(0, warmup_rounds))

    def aggregate_train(self, server_round: int, replies):
        replies_list = list(replies)
        global_arrays = getattr(self, "_last_finite_global_arrays", None)
        global_state, records = _collect_update_records(replies_list, global_arrays)
        if global_state is None or not records:
            return super().aggregate_train(server_round, replies_list)

        stack = torch.stack([r["delta"] for r in records], dim=0)
        center = torch.median(stack, dim=0).values
        norms = [float(r["norm"]) for r in records]
        med_norm = float(np.median(norms)) if norms else 0.0
        mad = float(np.median([abs(x - med_norm) for x in norms])) if norms else 0.0
        scale = max(mad * 1.4826, 1e-8)

        raw_weights: Dict[int, float] = {}
        rows: List[Dict[str, Any]] = []
        cw = float(self._mab_current_weight)
        for rec in records:
            cid = int(rec["client_id"])
            d = rec["delta"]
            norm = float(rec["norm"])
            cos = _cosine(d, center)
            dir_score = max(0.0, (cos + 1.0) / 2.0)
            z = abs(norm - med_norm) / scale
            norm_score = math.exp(-0.5 * min(25.0, z * z))
            current_score = float(max(0.0, min(1.0, dir_score * norm_score)))

            old_rep = float(self._mab_reputation.get(cid, 0.5))
            new_rep = float(self._mab_decay * old_rep + (1.0 - self._mab_decay) * current_score)
            self._mab_reputation[cid] = new_rep
            trust = float((1.0 - cw) * new_rep + cw * current_score)
            if trust < self._mab_min_score:
                trust = 0.0
            raw_weights[cid] = trust
            rows.append(
                {
                    "client_id": cid,
                    "trust_score": trust,
                    "selected_for_aggregation": trust > 0.0,
                    "update_norm": norm,
                    "cosine_to_center": cos,
                    "history_score": current_score,
                    "reputation": new_rep,
                    "num_examples": int(rec["num_examples"]),
                    "details": {
                        "old_reputation": float(old_rep),
                        "current_score": float(current_score),
                        "norm_score": float(norm_score),
                        "direction_score": float(dir_score),
                        "reputation_decay": float(self._mab_decay),
                        "current_weight": float(cw),
                        "trust_strength": float(self._trust_strength),
                        "min_weight": float(self._trust_min_weight),
                        "warmup_rounds": int(self._trust_warmup_rounds),
                    },
                }
            )

        arrays, weights, _report = _finish_trust_round(
            self, server_round=int(server_round), name="mab-rfl", rows=rows, raw_weights=raw_weights,
            client_ids=[int(r["client_id"]) for r in records], replies_list=replies_list, global_state=global_state,
        )
        if arrays is None:
            return super().aggregate_train(server_round, replies_list)

        metrics = _metric_record_from_trust(
            strategy="mab_rfl",
            trust_scores=[float(raw_weights.get(int(r["client_id"]), 0.0)) for r in records],
            selected_count=sum(1 for v in weights.values() if float(v) > 0.0),
            total_count=len(records),
        )
        return arrays, metrics


class AttackFoolsGold(AttackInjectedStrategyMixin, FoolsGoldStrategy):
    pass


class AttackFLRAM(AttackInjectedStrategyMixin, FLRAMStrategy):
    pass


class AttackMABRFL(AttackInjectedStrategyMixin, MABRFLStrategy):
    pass


def _identity_handshake(grid: Grid, engine: Any, timeout: float = 120.0) -> None:
    """Ask every node for its partition id and give the mapping to the attack engine (audit H8).

    A failed or incomplete handshake is never silent: it is printed and written to runtime_warnings.csv, and the
    run falls back to the legacy behaviour (node ids as identities, not reproducible across runs).
    """
    from flwr.app import Message
    from flwr.common import MessageType

    node_ids = [int(n) for n in grid.get_node_ids()]
    msgs = [Message(content=RecordDict({"config": ConfigRecord({"probe": 1})}), dst_node_id=n,
                    message_type=MessageType.QUERY) for n in node_ids]
    mapping: Dict[int, int] = {}
    try:
        for reply in grid.send_and_receive(msgs, timeout=timeout):
            if reply.has_error():
                continue
            mapping[int(reply.metadata.src_node_id)] = int(reply.content["identity"]["partition-id"])
    except Exception as exc:
        engine.record_warning(kind="identity_handshake_failed", message=repr(exc))
        return
    parts = list(mapping.values())
    if len(mapping) != len(node_ids) or len(set(parts)) != len(parts):
        engine.record_warning(kind="identity_handshake_incomplete",
                              message=f"{len(mapping)} of {len(node_ids)} nodes answered, {len(set(parts))} distinct partitions; "
                                      "falling back to node ids (not reproducible across runs)")
        return
    engine.set_node_partition_map(mapping)
    print(f"[Identity] mapped {len(mapping)} nodes to partition ids 0..{max(parts)}")


def build_strategy(strategy_name, run_config, common_kwargs, *, num_malicious_nodes, num_nodes_to_select, spec, lr, model_factory):
    """Construct the (attack-capable) aggregation strategy named `strategy_name`.

    Settings each strategy reads, their defaults and ranges are listed in `strategy_params.py`; an unknown name is an error.
    """
    name = strategy_params.canonical(strategy_name)
    problems = strategy_params.validate_run_config(strategy_name, run_config)
    if problems:
        raise ValueError("Invalid defense settings: " + "; ".join(problems))

    def _param(key):
        p = next(q for q in strategy_params.spec_for(strategy_name).params if q.key == key)
        v = run_config.get(key, p.default)
        return p.default if (p.sentinel is not None and v == p.sentinel) else float(v)

    if name == "fedavg":
        strategy = AttackFedAvg(**common_kwargs)
    elif name == "fedavgm":
        strategy = AttackFedAvgM(**common_kwargs)
    elif name == "fedprox":
        proximal_mu: float = float(run_config.get("proximal-mu", -1.0))
        if proximal_mu <= 0.0:
            raise ValueError("strategy 'fedprox' needs proximal-mu > 0 (for example 0.01); with mu = 0 it is plain FedAvg. "
                             "Set it with --run-config 'proximal-mu=0.01' or in [advanced.run_config].")
        strategy = AttackFedProx(proximal_mu=proximal_mu, **common_kwargs)
    elif name == "qfedavg":
        q_param: float = _param("q-param")
        strategy = AttackQFedAvg(client_learning_rate=float(lr), q=q_param, **common_kwargs)
    elif name == "fedadagrad":
        eta: float = _param("eta")
        eta_l: float = _param("eta-l")
        tau: float = _param("tau")
        strategy = AttackFedAdagrad(eta=eta, eta_l=eta_l, tau=tau, **common_kwargs)
    elif name == "fedadam":
        eta: float = _param("eta")
        eta_l: float = _param("eta-l")
        tau: float = _param("tau")
        beta_1: float = _param("beta-1")
        beta_2: float = _param("beta-2")
        strategy = AttackFedAdam(
            eta=eta,
            eta_l=eta_l,
            tau=tau,
            beta_1=beta_1,
            beta_2=beta_2,
            **common_kwargs,
        )
    elif name == "fedyogi":
        eta: float = _param("eta")
        eta_l: float = _param("eta-l")
        tau: float = _param("tau")
        beta_1: float = _param("beta-1")
        beta_2: float = _param("beta-2")
        strategy = AttackFedYogi(
            eta=eta,
            eta_l=eta_l,
            tau=tau,
            beta_1=beta_1,
            beta_2=beta_2,
            **common_kwargs,
        )
    elif name == "fedmedian":
        strategy = AttackFedMedian(**common_kwargs)
    elif name == "fedtrimmedavg":
        beta: float = _param("trimmed-beta")
        strategy = AttackFedTrimmedAvg(beta=beta, **common_kwargs)
    elif name == "krum":
        strategy = AttackKrum(num_malicious_nodes=num_malicious_nodes, **common_kwargs)
    elif name == "multikrum":
        strategy = AttackMultiKrum(
            num_malicious_nodes=num_malicious_nodes,
            num_nodes_to_select=num_nodes_to_select,
            **common_kwargs,
        )
    elif name == "bulyan":
        strategy = AttackBulyan(num_malicious_nodes=num_malicious_nodes, **common_kwargs)
    elif name == "foolsgold":
        _trust = resolve_trust_settings(run_config, strategy_name)
        trust_strength, trust_min_weight, trust_warmup_rounds = _trust.strength, _trust.min_weight, _trust.warmup_rounds
        strategy = AttackFoolsGold(
            trust_strength=trust_strength,
            min_weight=trust_min_weight,
            warmup_rounds=trust_warmup_rounds,
            **common_kwargs,
        )
    elif name == "flram":
        flram_min_score: float = _param("flram-min-score")
        _trust = resolve_trust_settings(run_config, strategy_name)
        trust_strength, trust_min_weight, trust_warmup_rounds = _trust.strength, _trust.min_weight, _trust.warmup_rounds
        strategy = AttackFLRAM(
            min_score=flram_min_score,
            trust_strength=trust_strength,
            min_weight=trust_min_weight,
            warmup_rounds=trust_warmup_rounds,
            **common_kwargs,
        )
    elif name == "mab-rfl":
        mab_decay: float = _param("mab-rfl-reputation-decay")
        mab_current: float = _param("mab-rfl-current-weight")
        mab_min_score: float = _param("mab-rfl-min-score")
        _trust = resolve_trust_settings(run_config, strategy_name)
        trust_strength, trust_min_weight, trust_warmup_rounds = _trust.strength, _trust.min_weight, _trust.warmup_rounds
        strategy = AttackMABRFL(
            reputation_decay=mab_decay,
            current_weight=mab_current,
            min_score=mab_min_score,
            trust_strength=trust_strength,
            min_weight=trust_min_weight,
            warmup_rounds=trust_warmup_rounds,
            **common_kwargs,
        )
    elif name == "fltrust":
        _nc = spec.num_classes or 10
        # Auto-compute root size: ~30 samples per class, min 500 (for class coverage)
        _raw_root = int(run_config.get("fltrust-root-size", 0) or 0)
        fltrust_root_size = _raw_root if _raw_root > 0 else max(500, _nc * 30)
        # Server epochs: 1 by default (paper-faithful). Override with fltrust-server-epochs.
        fltrust_epochs = int(run_config.get("fltrust-server-epochs", 0) or 0) or 1
        fltrust_batch_size: int = int(_param("fltrust-root-batch-size"))
        fltrust_lr: float = float(run_config.get("fltrust-server-lr", lr) or lr)
        _trust = resolve_trust_settings(run_config, strategy_name)
        trust_strength, trust_min_weight, trust_warmup_rounds = _trust.strength, _trust.min_weight, _trust.warmup_rounds
        print(f"[FLTrust] auto-config: num_classes={_nc}, root_size={fltrust_root_size}, "
              f"server_epochs={fltrust_epochs}, batch_size={fltrust_batch_size}, lr={fltrust_lr}, "
              f"trust_strength={trust_strength}, min_weight={trust_min_weight}, "
              f"warmup_rounds={trust_warmup_rounds}")
        _rc = dict(run_config)
        _root_loader = load_centralized_dataset(
            dataset=spec.dataset,
            dataset_subset=str(_rc.get("dataset-subset", "")),
            dataset_modality=str(_rc.get("dataset-modality", "auto")),
            train_split=str(_rc.get("dataset-train-split", "train")),
            eval_split=str(_rc.get("dataset-train-split", "train")),  # root = train split
            image_key=str(_rc.get("image-key", "")),
            text_key=str(_rc.get("text-key", "")),
            audio_key=str(_rc.get("audio-key", "")),
            label_key=str(_rc.get("label-key", "")),
            num_classes=int(_rc.get("num-classes", 0) or 0),
            hf_trust_remote_code=bool(_rc.get("hf-trust-remote-code", False)),
            batch_size=fltrust_batch_size,
            max_eval_examples=fltrust_root_size,
            heldout_writer_fraction=femnist_heldout_fraction(_rc),
            heldout_side="pool",     # the root set must come from writers the clients train on, never the evaluation writers
        )
        _device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        strategy = AttackFLTrust(
            root_dataloader=_root_loader,
            model_factory=model_factory,
            device=_device,
            server_lr=fltrust_lr,
            server_epochs=fltrust_epochs,
            trust_strength=trust_strength,
            min_weight=trust_min_weight,
            warmup_rounds=trust_warmup_rounds,
            variant=str(run_config.get("fltrust-variant", "framework")),
            **common_kwargs,
        )
    elif name is None and defense_registry.is_custom(strategy_name):
        # Plugin from defenses/: wrap it so attacks are injected exactly as for the built-in defenses.
        _plugin_cls = defense_registry.get_defense(strategy_name)
        _wrapped = type("Attack" + _plugin_cls.__name__, (AttackInjectedStrategyMixin, _plugin_cls), {})
        strategy = defense_registry.build_defense(
            strategy_name, dict(run_config), common_kwargs,
            {"num_malicious_nodes": num_malicious_nodes, "num_nodes_to_select": num_nodes_to_select,
             "num_classes": spec.num_classes},
            cls=_wrapped,
        )
        print(f"[Strategy] custom defense from defenses/: {strategy_name} ({_plugin_cls.__name__})")
    else:
        raise ValueError(
            f"Unknown strategy {strategy_name!r}. Built-in: {', '.join(sorted(strategy_params.SPECS))} "
            f"(aliases: {', '.join(sorted(a for a in strategy_params._ALIASES if a not in strategy_params.SPECS))}), "
            f"plus anything registered from defenses/. It used to fall back to FedAvg silently, which hid typos."
        )
    return strategy


@app.main()
def main(grid: Grid, context: Context) -> None:
    """Main entry point for the ServerApp."""

    # Read run config
    strategy_name = str(context.run_config.get("strategy", "fedavg")).strip().lower()
    _plugin_errors = defense_registry.load_plugins()
    if _plugin_errors and strategy_name not in defense_registry.BUILTIN_NAMES:
        raise RuntimeError("Could not load custom defenses:\n  " + "\n  ".join(_plugin_errors))
    spec, model_factory = get_task_from_run_config(dict(context.run_config))
    fraction_evaluate: float = context.run_config["fraction-evaluate"]
    num_rounds: int = context.run_config["num-server-rounds"]
    lr: float = context.run_config["learning-rate"]

    # Attack engine (no-op if disabled or if artifact-dir not provided)
    attack_engine = AttackEngine(run_config=dict(context.run_config), num_rounds=int(num_rounds))

    # Seed server-side model initialization and any strategy randomness from the
    # fully resolved attack seed. Sweeps can still override this with
    # attack-seed=<value>, while plain runs remain reproducible by default.
    resolved_seed = int(attack_engine.attack_config.seed)
    random.seed(resolved_seed)
    np.random.seed(resolved_seed)
    torch.manual_seed(resolved_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(resolved_seed)
    print(f"[Reproducibility] resolved_seed={resolved_seed}")

    # Log what AUTO resolution actually chose (dataset -> modality -> model). This
    # is the reproducibility record: it reports resolved values, not TOML requests.
    try:
        _res = describe_resolution(dict(context.run_config))
        print(
            "[Resolve] dataset={requested_dataset} modality={resolved_modality} "
            "task={resolved_task} feature_key={resolved_feature_key} "
            "label_key={resolved_label_key} num_classes={resolved_num_classes} "
            "input_channels={resolved_input_channels} model={resolved_model} "
            "partitioner={resolved_partitioner} "
            "natural_key={resolved_natural_partition_key}".format(**_res)
        )
        # Fail-fast/inform on image-space data attacks against non-vision data.
        _ac = attack_engine.attack_config
        _backdoor_active = bool(getattr(getattr(_ac, "backdoor", None), "enabled", False)) or (
            "backdoor" in [str(a).lower() for a in (getattr(_ac, "layered_attacks", []) or [])]
        ) or (float((getattr(_ac, "weights", {}) or {}).get("backdoor", 0.0)) > 0.0)
        if _ac.enabled and _backdoor_active and _res["resolved_modality"] != "vision":
            print(
                "[Compat] WARNING: backdoor is an image-patch (vision-only) attack but "
                f"modality={_res['resolved_modality']}. It will be a silent no-op on "
                "this dataset (label_flip and update-poisoning attacks still apply)."
            )
    except Exception as _exc:
        print(f"[Resolve] WARNING: could not log resolved config: {_exc}")

    fraction_train: float = float(context.run_config.get("fraction-train", 1.0))
    min_train_nodes: int = int(context.run_config.get("min-train-nodes", 2))
    min_evaluate_nodes: int = int(context.run_config.get("min-evaluate-nodes", 2))
    min_available_nodes: int = int(context.run_config.get("min-available-nodes", 2))

    # Auto-compute Byzantine defense parameters from attack config.
    # This makes strategy selection plug-and-play: users only set
    # `strategy` and `malicious_fraction`; the rest is derived.
    _attack_cfg = attack_engine.attack_config
    _total_clients = int(context.run_config.get("num-total-clients", 100))
    _selected_per_round = max(1, round(fraction_train * _total_clients))

    # How many malicious clients the DEFENSE assumes (Krum family, Bulyan). This is an assumption about the
    # threat, separate from how many clients the attack really uses. Priority (audit H10):
    #   1. num-malicious-nodes > 0                      explicit count
    #   2. defense-assumed-malicious-fraction >= 0      explicit fraction; identical for a clean baseline and its
    #                                                   attacked runs, so the pair differs only by the attack
    #   3. legacy auto: derived from the ATTACK's own malicious fraction (an oracle: the defense is told the true
    #      attack size; a clean run gets 0, so clean and attacked runs run different defenses). Kept for reproducing
    #      older runs; recorded as source "legacy-oracle-auto".
    _assumed_origin = str(context.run_config.get("defense-assumed-malicious-origin", "") or "").strip()
    _toml_malicious = int(context.run_config.get("num-malicious-nodes", 0))
    _assumed_fraction = float(context.run_config.get("defense-assumed-malicious-fraction", -1.0))
    if _toml_malicious > 0:
        num_malicious_nodes = _toml_malicious
        assumed_source = "num-malicious-nodes"
    elif _assumed_fraction >= 0.0:
        if _assumed_fraction > 1.0:
            raise ValueError(f"defense-assumed-malicious-fraction must be between 0 and 1, got {_assumed_fraction}")
        num_malicious_nodes = round(_assumed_fraction * _selected_per_round)
        assumed_source = "defense-assumed-malicious-fraction"
    elif _attack_cfg.enabled:
        num_malicious_nodes = round(_attack_cfg.malicious_fraction * _selected_per_round)
        assumed_source = "legacy-oracle-auto"
    else:
        num_malicious_nodes = 0
        assumed_source = "legacy-oracle-auto"

    # Provenance of the assumption: explicit (the researcher gave it) | auto-resolved (the experiment runner chose one shared
    # value for a clean baseline and its attacked runs) | derived-from-ground-truth (legacy oracle: taken from the attack itself).
    if assumed_source == "legacy-oracle-auto":
        _assumed_kind = "derived-from-ground-truth" if _attack_cfg.enabled else "auto-resolved"
    elif _assumed_origin == "experiment-auto" and assumed_source == "defense-assumed-malicious-fraction":
        _assumed_kind = "auto-resolved"
    else:
        _assumed_kind = "explicit"

    # For Byzantine-strict defenses (Bulyan, Krum/MultiKrum), cap num_malicious_nodes
    # at the defense's theoretical maximum so the strategy's correctness guarantees hold.
    # Bulyan: n >= 4f+3  →  max f = (n-3)//4
    # Krum/MultiKrum: n >= 2f+3  →  max f = (n-3)//2
    _byz_cap = _byzantine_cap(strategy_name, _selected_per_round)
    if _byz_cap is not None and num_malicious_nodes > _byz_cap:
        print(
            f"[Strategy] WARNING: '{strategy_name}' Byzantine bound exceeded — "
            f"requested {num_malicious_nodes} malicious out of {_selected_per_round} "
            f"selected clients, but max is {_byz_cap}. "
            f"Capping to {_byz_cap}. "
            f"Adjust malicious_fraction in pyproject.toml if this is unintentional."
        )
        num_malicious_nodes = _byz_cap

    _toml_select = int(context.run_config.get("num-nodes-to-select", 0))
    if _toml_select > 0:
        num_nodes_to_select = _toml_select
        _select_source = "num-nodes-to-select"
    else:
        num_nodes_to_select = max(1, _selected_per_round - num_malicious_nodes - 2)
        _select_source = "auto: selected_per_round - assumed_malicious - 2"

    # Canonical effective configuration: written for every run (clean baselines too), after all auto values are known.
    _eff_path = write_effective_config(
        attack_engine.artifact_dir,
        build_effective_config(
            requested=dict(context.run_config),
            strategy=strategy_name,
            total_clients=_total_clients,
            selected_per_round=_selected_per_round,
            assumed_malicious_nodes=num_malicious_nodes,
            assumed_source=assumed_source,
            assumed_kind=_assumed_kind,
            limitations=attack_config_limitations(_attack_cfg),
            byzantine_cap=_byz_cap,
            num_nodes_to_select=num_nodes_to_select,
            num_nodes_to_select_source=_select_source,
            attack_enabled=bool(_attack_cfg.enabled),
            actual_malicious_fraction=float(_attack_cfg.malicious_fraction),
            trust=resolve_trust_settings(context.run_config, strategy_name).as_dict(),
            seed=resolved_seed,
            eval_protocol=eval_protocol_info(
                spec.dataset, str(context.run_config.get("dataset-eval-split", "")), spec.central_eval_split,
                femnist_heldout_fraction(dict(context.run_config)), femnist_heldout_source(dict(context.run_config))),
        ),
    )
    if _eff_path is not None:
        print(f"[Provenance] effective config written to {_eff_path}")

    print(f"[Strategy] auto-config: strategy={strategy_name}, "
          f"total_clients={_total_clients}, selected_per_round={_selected_per_round}, "
          f"num_malicious_nodes={num_malicious_nodes}, "
          f"num_nodes_to_select={num_nodes_to_select}")

    # Load global model
    global_model = model_factory()
    arrays = ArrayRecord(global_model.state_dict())

    # Initialize strategy (selectable via `strategy` in run config)
    common_kwargs = dict(
        fraction_train=fraction_train,
        fraction_evaluate=fraction_evaluate,
        min_train_nodes=min_train_nodes,
        min_evaluate_nodes=min_evaluate_nodes,
        min_available_nodes=min_available_nodes,
    )
    strategy = build_strategy(
        strategy_name, dict(context.run_config), common_kwargs,
        num_malicious_nodes=num_malicious_nodes, num_nodes_to_select=num_nodes_to_select,
        spec=spec, lr=lr, model_factory=model_factory,
    )

    # Attach the engine to the (attack-capable) strategy.
    if hasattr(strategy, "set_attack_engine"):
        strategy.set_attack_engine(attack_engine)

    # Start strategy, run for `num_rounds`
    def evaluate_fn(server_round: int, arrays: ArrayRecord) -> MetricRecord:
        metrics = global_evaluate(server_round, arrays, dict(context.run_config))
        # Feed evaluation metrics back into the attack engine (used by mode="adaptive").
        try:
            attack_engine.observe_server_evaluate(server_round=int(server_round), metrics=metrics)
        except Exception as exc:  # a bandit bookkeeping bug must be visible, but must not stop training
            attack_engine.record_warning(kind="observe_server_evaluate_failed", message=repr(exc), server_round=int(server_round))
        return metrics

    _identity_handshake(grid, attack_engine)

    result = strategy.start(
        grid=grid,
        initial_arrays=arrays,
        train_config=ConfigRecord({"lr": lr}),
        num_rounds=num_rounds,
        evaluate_fn=evaluate_fn,
    )

    # Save the checkpoint with the run artifacts when artifact-dir is set. A
    # direct `flwr run .` without an artifact directory retains the historical
    # top-level fallback.
    state_dict = result.arrays.to_torch_state_dict()
    artifact_dir_raw = context.run_config.get("artifact-dir") or context.run_config.get("artifact_dir")
    if artifact_dir_raw:
        checkpoint_dir = Path(str(artifact_dir_raw)).resolve() / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = checkpoint_dir / "final_model.pt"
    else:
        checkpoint_path = Path("final_model.pt")
    print(f"\nSaving final model to: {checkpoint_path}")
    torch.save(state_dict, checkpoint_path)


def _write_confusion_matrix(run_config: dict, server_round: int, confusion: Dict[Tuple[int, int], int]) -> None:
    """Append this round's server-side confusion matrix to summaries/confusion_matrix.csv (long format, non-zero cells).

    Columns: round,true_class,pred_class,count. Rows sum to the per-class support of the central evaluation set.
    """
    artifact_dir = run_config.get("artifact-dir") or run_config.get("artifact_dir")
    if not artifact_dir:
        return
    path = Path(str(artifact_dir)) / "summaries" / "confusion_matrix.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    with path.open("a", encoding="utf-8") as f:
        if new_file:
            f.write("round,true_class,pred_class,count\n")
        for (t_cls, p_cls), n in sorted(confusion.items()):
            f.write(f"{int(server_round)},{t_cls},{p_cls},{n}\n")


def global_evaluate(
    server_round: int, arrays: ArrayRecord, run_config: dict
) -> MetricRecord:
    """Evaluate model on central data."""

    spec, model_factory = get_task_from_run_config(dict(run_config))
    model = model_factory()
    model.load_state_dict(arrays.to_torch_state_dict())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.cuda.empty_cache()
    model.to(device)

    dataset_modality: str = str(run_config.get("dataset-modality", "auto"))
    train_split: str = str(run_config.get("dataset-train-split", "train"))
    eval_split: str = str(run_config.get("dataset-eval-split", "test"))
    dataset_subset: str = str(run_config.get("dataset-subset", ""))
    hf_trust_remote_code: bool = bool(run_config.get("hf-trust-remote-code", False))
    image_key: str = str(run_config.get("image-key", ""))
    text_key: str = str(run_config.get("text-key", ""))
    audio_key: str = str(run_config.get("audio-key", ""))
    label_key: str = str(run_config.get("label-key", ""))
    num_classes: int = int(run_config.get("num-classes", 0) or 0)
    max_central_eval_examples: int = int(run_config.get("max-central-eval-examples", 0) or 0)

    test_dataloader = load_centralized_dataset(
        dataset=spec.dataset,
        dataset_subset=dataset_subset,
        dataset_modality=dataset_modality,
        train_split=train_split,
        eval_split=eval_split,
        image_key=image_key,
        text_key=text_key,
        audio_key=audio_key,
        label_key=label_key,
        num_classes=num_classes,
        hf_trust_remote_code=hf_trust_remote_code,
        max_eval_examples=max_central_eval_examples,
        heldout_writer_fraction=femnist_heldout_fraction(dict(run_config)),
    )
    confusion: Dict[Tuple[int, int], int] = {}
    test_loss, test_acc, per_class_acc, clf_metrics = test(model, test_dataloader, device, confusion_out=confusion)
    _write_confusion_matrix(run_config, server_round, confusion)

    # Optional: backdoor-triggered evaluation (ASR).
    # This uses the backdoor config from `[tool.flwr.attack.attacks.backdoor]`.
    attack_cfg = load_attack_config(run_config=dict(run_config))
    metrics: dict[str, float] = {"accuracy": float(test_acc), "loss": float(test_loss)}
    metrics.update(clf_metrics)
    for cls_id, cls_acc in per_class_acc.items():
        metrics[f"class_{cls_id}_accuracy"] = float(cls_acc)

    # Backdoor evaluation (protocol v2, see docs/remediation/REMEDIATION.md H1).
    # backdoor-eval: "auto" = only when this run's attack config can execute a backdoor,
    # "always" = also for clean controls (an explicit triggered-evaluation control),
    # "never" = off. Undefined values are omitted, never written as 0 or NaN.
    bd_mode = str(run_config.get("backdoor-eval", "auto") or "auto").strip().lower()
    if bd_mode not in {"auto", "always", "never"}:
        raise ValueError(f"backdoor-eval must be auto|always|never, got '{bd_mode}'")
    run_bd = (bd_mode == "always" and attack_cfg.backdoor.enabled) or (
        bd_mode == "auto" and backdoor_attack_possible(attack_cfg)
    )
    if run_bd:
        bd = attack_cfg.backdoor
        r = evaluate_backdoor(
            model,
            test_dataloader,
            device,
            target_label=int(bd.target_label),
            trigger_type=str(bd.trigger_type),
            patch_size=int(bd.patch_size),
            blend_alpha=float(bd.blend_alpha),
        )
        if r["asr"] is not None:
            metrics["backdoor_asr"] = float(r["asr"])
            metrics["backdoor_loss"] = float(r["loss"])
            metrics["backdoor_clean_target_rate"] = float(r["clean_target_rate"])
            metrics["backdoor_eligible_examples"] = float(r["eligible"])

    return MetricRecord(metrics)
