# The database and the knowledge base, explained

Plain-English guide for the demo. All example queries below were run against the demo scratch databases (`demo/demo.sqlite`, `demo/demo_v2.sqlite`). Never point demo queries at `db/dynamic_fl.sqlite`, which holds the historical research data.

## 1. Why there is a database at all
Every run writes dozens of CSV and JSON files. That is fine for looking at one run, but not for questions like "across all my experiments, which attack hurt FoolsGold most?" or "has anyone published this attack against this defense?". The database puts every run's results in one place so those questions become a query. It is SQLite, a single file, no server.

## 2. The flow, end to end
```
run folders (CSV/JSON)  --db/ingest.py-->  SQLite tables (runs, round_metrics, attack_events, ...)
                                                   |
                                                   v
                         baseline_comparisons  (each attacked run paired with its matched clean run)
                                                   |
                         db/compare.py  <--  knowledge base (205 papers, 99 known attack-vs-defense results)
                                                   |                 + MITRE ATLAS technique links
                                                   v
                         findings table + findings.json  --> index.html, agent tools, your queries
```
This happens automatically at the end of `./run.sh` (the `database` and `findings` stages), into the file named by `database =` in your experiment TOML.

## 3. What is stored (about 30 tables, grouped)
| Group | Tables | What they hold |
|---|---|---|
| Experiment and run identity | `sweeps`, `runs`, `run_config`, `run_provenance`, `client_identity` | which experiment, which defense, attack mode, seed, the resolved config, git commit, evaluation protocol |
| Per-round results | `round_metrics` (long format: run, round, metric name, value), `round0_evaluation`, `confusion_matrix`, `client_metrics` | accuracy, loss, F1, per-class accuracy, backdoor rates, per-client numbers |
| What the attacker did | `attack_events`, `attack_event_layers`, `client_attack_events`, `round_execution`, `adaptive_reward_observations`, `adaptive_attack_scores` | the attack chosen each round, which clients were malicious, designated versus executed, bandit rewards |
| What the defense did | `trust_metrics`, `defense_selection`, `defense_weight_share`, `defense_detection` | weights per client, which updates were kept, comparison with ground truth |
| Comparison and analysis | `baseline_comparisons`, `findings`, `agent_recommendations` | damage against the clean run, and the conclusions drawn from it |
| Knowledge base | `kb_papers`, `kb_known_vulnerabilities`, `kb_novel_dimensions`, `kb_terms`, `kb_meta` | the literature |
| MITRE ATLAS | `atlas_techniques`, `attack_atlas_map` | ATLAS technique ids and which of your attacks link to them |
| Health | `runtime_warnings` | problems recorded during a run, including CSV rows ingestion had to skip |

Per-client accuracy is deliberately kept out of the database and read from the run's JSON, because it is large.

Demo database sizes: 6 runs, 580 round-metric rows, 4 baseline comparisons, 4 findings, 205 papers, 99 known results, 11 ATLAS techniques.

## 4. The pairing that makes damage meaningful: `baseline_comparisons`
For each attacked run the ingest step looks for a clean run with the same dataset, partitioner, alpha, defense, seed, number of clients and rounds, training settings, evaluation protocol and (for Krum-family defenses) the same assumption about how many attackers exist. If one exists the pair is stored with the accuracy drop. Runs that differ in any of those are never paired, and empty or partial runs are skipped.
```sql
select a.strategy, a.attack_mode, a.selection_mode,
       round(bc.accuracy_drop*100,1) as drop_pp, bc.num_seeds, bc.is_preliminary
from baseline_comparisons bc join runs a on a.run_id = bc.attacked_run_id;
-- demo-v2: foolsgold | adaptive | per_round_random | 20.8 | 1 | 1
```
`is_preliminary = 1` means fewer than 3 matched seeds. Replication counts are computed from the pairs, not typed in.

## 5. The knowledge base: what it is and where it comes from
- **Source file:** `db/known_vulnerabilities.json`, loaded into the database by `db/kb_loader.py`. It holds 205 papers, 99 entries of the form "attack X versus defense Y", 6 attack names, the defenses, and 6 "novel dimensions".
- **A paper entry** has a key, title, year, venue, which attacks and defenses it tested, and flags such as adaptive, non-IID, composite.
- **A known-result entry** (`kb_known_vulnerabilities`) says: this attack, this defense, `effective` = 1 (the literature reports the attack beats the defense) or 0 (reported robust), who first demonstrated it, who confirmed it, and the mechanism. Example: `KV-057 alie vs foolsgold, effective = 1`.
- **Novel dimensions** are the project's own axes (for example "adaptive bandit attacker") together with how many papers were searched and how many matched. That is a literature-search record, not a claim.
- **What it is not:** a complete literature review. "Not in the knowledge base" is not evidence of novelty, and the system never says so.

## 6. How a finding is decided (`db/compare.py`)
For each (defense, attack scenario) the code collects the attack primitives that actually ran, finds knowledge-base entries for each primitive against that defense, and compares them with the observed drop. The threshold for "damage observed" is **5 percentage points**. Fewer than **3 seeds** is always labelled preliminary.

| Status | Meaning |
|---|---|
| `known_weakness_reproduced` | literature says the attack beats the defense, and damage was seen here |
| `unexpected_robust` | literature says it should work, little damage here (check settings and strength) |
| `known_robust_confirmed` | literature says the defense resists, little damage here |
| `unexpected_weakness` | candidate: literature says robust, damage seen here (needs replication) |
| `untested_pair_damaging` | candidate: the KB covers both names but not this pairing, and damage was seen |
| `no_effect_observed` | no literature entry, little damage |
| `no_kb_coverage` | the defense or attack is not in the KB, so no comparison is possible (not evidence of novelty) |
| `no_baseline` | no matched clean run, so damage cannot be measured |

**A caveat to say out loud for adaptive runs:** the lookup is per primitive. If the bandit used five attacks and *any one* of them has a "known weak" entry against the defense, the whole run gets `known_weakness_reproduced`. In demo-v2 that is why FoolsGold with the adaptive attacker shows that status: the KB has `alie vs foolsgold = effective`, and ALIE ran four times. It does not show that ALIE caused the damage. Present the label as "consistent with a reported weakness", not as a confirmation.

## 7. MITRE ATLAS
ATLAS is a catalogue of adversarial-ML techniques. `attack_atlas_map` links each of your attacks to ATLAS technique ids (`AML.T…`), and `atlas_techniques` holds the names and tactics, checked against ATLAS v2026.11. Every link is stored as `tentative`, because federated-learning attacks have no exact ATLAS equivalent. The mapping rationale is in `db/atlas_mapping.py`. Use ATLAS as a threat-model checklist, not as proof of anything. Phishing, credential access, prompt injection and similar categories are deliberately out of scope.

## 8. Things you can try live (all read-only)
```bash
# the conclusions
sqlite3 -header demo/demo_v2.sqlite "select strategy,scenario,status,round(mean_drop_pp,1) drop_pp,n_seeds from findings"
# what the attacker chose each round
sqlite3 -header demo/demo_v2.sqlite "select e.round, e.attack_name, e.num_malicious from attack_events e join runs r on r.run_id=e.run_id where r.attack_mode='adaptive' order by e.round"
# the bandit's rewards
sqlite3 -header demo/demo_v2.sqlite "select round, attack_used, round(reward,3) reward from adaptive_reward_observations where attack_used!='none' order by round"
# what the literature says about FoolsGold
sqlite3 -header demo/demo_v2.sqlite "select kv_id, attack, effective, mechanism from kb_known_vulnerabilities where defense='foolsgold'"
# how many papers tested FoolsGold
sqlite3 demo/demo_v2.sqlite "select count(*) from kb_papers where defenses_tested like '%foolsgold%'"
# a metric curve (metrics are stored long: one row per run, round and metric name)
sqlite3 -header demo/demo_v2.sqlite "select distinct metric_name from round_metrics limit 10"
```
The first query returns `foolsgold | mab-random | known_weakness_reproduced | 20.8 | 1`.

## 9. The optional agent
`scripts/agent_tools.py` gives an AI model nine read-only tools over the same database (`list_experiments`, `list_runs`, `get_findings`, `get_baseline_comparison`, `get_run_provenance`, `get_execution_summary`, `get_defense_detection`, `kb_lookup`, `atlas_for_attack`). It can read and compare; it cannot write or run experiments. `scripts/agent_analyze.py` runs a dry run by default (free). The live model call costs money and has **not been verified here**, so don't demo it.

## 10. Honest limits
- Findings from one seed are preliminary; confidence intervals across seeds are not computed.
- The knowledge base is a curated list, not a full review.
- ATLAS links are tentative.
- Never run `db/validate.py` after real data has been ingested; it rebuilds the database with dummy data.
- The historical database may contain results from before the December audit fixes; see `docs/remediation/HISTORICAL_IMPACT.md`.
