# Historical experiment impact assessment

Separate from `REMEDIATION.md` (software fixes). This file says which already-collected results may be affected by the
audit findings. It does not change, delete or re-label any historical file. Evidence is from read-only scans of `logs/`.
Wording is deliberately conservative: "may be affected" means the artifacts show the condition, not that a conclusion is wrong.

Status legend: CONFIRMED-IN-ARTIFACTS (the artifacts show it), CODE-ONLY (inferred from code, not yet seen in artifacts),
NOT-ASSESSED (still to do).

## What exists locally

`logs/experiments/*` holds only the 3-round, 10-client MNIST smoke runs made on 2026-12-02. The large historical set is
`logs/sweeps/sep16sweeps/` (190 run folders, FEMNIST sweeps with FIXED_* and MAB_* scenarios across 8 strategies) plus a few
older stub folders. The older April/May FEMNIST and MNIST sweeps referred to in project notes are not present as run folders here,
only as rows in `db/dynamic_fl.sqlite`. Findings below that depend on artifacts apply to what is on disk.

## H5-related and wider client failures (CONFIRMED-IN-ARTIFACTS)

Script: the scan in `historical_client_failure_scan.csv` (one row per `stdout.log`, 231 logs). It counts the Flower line
`Received N results and M failures` (train and evaluate rounds together) and the message
`Expected all tensors to be on the same device`.

- 69 runs contain the CUDA/CPU device-mismatch message. 19 of them are `FIXED_LABEL_FLIP` runs (all 19 label_flip runs). The other 50 contain the same message too and are not named label_flip (adaptive scenarios can select label_flip, which is the likely route, not yet confirmed per run).
- The dominant failure in the logs is different: CUDA out-of-memory and `CUDNN_STATUS_EXECUTION_FAILED / INTERNAL_ERROR` inside client actors (each appears in about 65 of the 190 sweep runs). This is a GPU resource failure on the cluster and is independent of the label_flip bug.
- Over `sep16sweeps`, 152 of 190 runs show at least one failed client reply. Share of client replies that failed (all rounds, train and evaluate combined):

| Group | failed share of replies |
|---|---|
| BASELINE_clean | 12% |
| FIXED_* (gaussian, sign flip, ALIE, mean shift, label flip, backdoor) | 72% to 83% |
| MAB_ADAPTIVE_* | 76% to 86% |
| fltrust (6 runs) | 0% |
| bulyan / fedmedian / flram / foolsgold / mab-rfl | 81% to 90% |
| fedtrimmedavg / multikrum | 59% / 54% |

Consequences that follow directly from this (still to be confirmed per run by reading round-level participation):

1. Attacked runs in this sweep may have aggregated far fewer client updates per round than the matched clean baselines (12% failed). Accuracy differences between attacked and baseline runs then mix the attack with a large difference in participation. The size of that mix is unknown.
2. `attack_timeline.csv` and `defense_filter_by_round.csv` in these runs still describe the planned cohort (for example 24 malicious of 100), not the clients whose replies arrived. Planned and executed attacks cannot be told apart from those files.
3. For `FIXED_LABEL_FLIP` the label-flip attack was not executed by any malicious client that reached the device-mismatch line, so those runs should not be read as label-flip results. The recorded accuracy then reflects mostly honest training with failures.
4. Whether other results in the same sweeps are usable depends on the per-round count of successful replies, which the existing logs only show indirectly.

Recoverable from artifacts: per-round counts of successful replies (from the console lines). Not recoverable: which specific clients failed.
Re-run needed for any claim that depends on label-flip behaviour or on attacked-vs-clean comparisons in this sweep.

## H1 backdoor ASR (CODE-ONLY until DB values are compared)

Every historical run in which `[attacks.backdoor] enabled = true` (the pyproject default) logged `backdoor_asr`, including clean baselines and
attacks that never used a backdoor. Old ASR counted samples already of the target class. Old values are therefore not comparable with protocol v2
values. They stay in the DB and CSVs untouched. Old ASR over roughly 1/num_classes is not evidence of poisoning; FEMNIST has 62 classes
(natural floor about 1.6% for a balanced model, but a collapsed model that predicts class 0 scores 100%).
Action: ASR in historical rows is `legacy protocol v1`; v1 rows must not be pooled with v2 rows (Phase 4 will record the protocol version).
Unaffected: accuracy, loss, F1 and per-class metrics.

## H2 trust defaults (CONFIRMED-IN-ARTIFACTS for sep16sweeps)

Read from `configs/activated_run_config.txt` of all 190 `sep16sweeps` runs (read-only scan): every FLRAM (26), FLTrust (6), FoolsGold (26) and
MAB-RFL (22) run used `trust-aggregation-strength=1.0`, `trust-min-weight=0.0`, `trust-warmup-rounds=3` (the sweep script's `--trust-level full`).
So the diluted pyproject default (0.15 / 0.75 / 5) did NOT affect these runs. What did apply: a 3-round warmup in which the trust defenses behaved like plain
FedAvg (rounds 1-3 of 50), and (because of the shared processing layer) example-count weighting on top of the trust weight. Bulyan, FedMedian, FedTrimmedAvg and MultiKrum do not use trust settings.
Not assessed: runs outside `sep16sweeps` (the DB-only April/May sweeps have no run folders locally).
The sweeps used several attack seeds (for example 1337, 42, 2024 in the FoolsGold folders), so some multi-seed data exists on disk. Whether each cell has three seeds with a matched baseline was not checked.

## H3 / H4 defense selection logs (CONFIRMED-IN-ARTIFACTS for Krum-family)

`defense_selection_by_round.csv` in the sep16 Bulyan/MultiKrum runs shows `num_selected_by_defense = 1` in every round while the strategy averaged about 73 to 74.
Slip-through numbers derived from these files describe a re-simulation with wrong parameters, not the defense. Accuracy and loss are unaffected by this reporting bug.
`defense_filter_by_round.csv` is a placeholder in all runs.

## H7 bandit reward (CODE-ONLY, partly visible in artifacts)

Runs with `adaptive_reward_source = "client"` mixed server and client values (visible in `adaptive_bandit_state.csv` of the 2026-12-02 smoke run: reward -0.8145 = 0.1135 - 0.9280).
CONFIRMED-IN-ARTIFACTS: all 51 `MAB_*` runs in `sep16sweeps` used `adaptive_reward_source = "client"`, so every one of them is subject to the server-value-overwrites-client-value mixing bug and their bandit trajectories (which attack the MAB converged to) should not be used as evidence of defense-specific weaknesses until re-run with the fixed reward path. Runs with the server source are unaffected by the mixing bug but share the
confounded-by-natural-progress limitation. In addition the sep16 MAB runs suffered the client failures above, so even the server-source bandit saw rewards from a heavily degraded federation.

## H8 identity, H10 baseline matching, H11 FEMNIST evaluation, H9 BatchNorm (NOT-ASSESSED)

- H11 (CONFIRMED by the code path and the cached dataset; the sep16 FEMNIST runs used `fraction-evaluate=0.1` and `max-central-eval-examples=5000`, i.e. a stratified 5,000-example subsample of the same training pool): `flwrlabs/femnist` has only a `train` split, so every historical FEMNIST run evaluated the global model on the clients' training pool (with `max-central-eval-examples=0` the whole pool). Reported FEMNIST accuracy, loss, F1 and per-class values are training-pool measurements, not held-out generalisation. Relative comparisons between defenses on the same protocol remain meaningful as comparisons, absolute levels do not describe unseen data. FLTrust's root set was drawn from the same pool. Nothing is re-labelled in the DB; new runs record `evaluation.eval_protocol` in `effective_config.json`.
- H12: all historical FLTrust runs are the `framework` variant (no norm rescaling, example-count weighted), not Cao et al.'s algorithm. Thesis text should not call it a reproduction of FLTrust.
- H10: baselines with `num-malicious-nodes` auto-computed with the attack off differ from attacked runs for Krum/MultiKrum/Bulyan. Old baselines were already known to use the wrong parameters (project notes).
- H9: no BatchNorm failure was seen in artifacts because the old FEMNIST sweeps used the simple CNN. The ResNet-18 combinations (CIFAR) have no run folders on disk here, so this cannot be reconciled.
- H8: seeds with the same `attack-seed` may have used different malicious partitions in different runs. Reproducibility of any individual historical run is not guaranteed.

## What is not affected

Plumbing smoke runs of 2026-12-02 are not research results. Accuracy/loss/F1 definitions themselves were not found wrong. The sep16 FLTrust runs (6 runs) show 0 failed replies.
