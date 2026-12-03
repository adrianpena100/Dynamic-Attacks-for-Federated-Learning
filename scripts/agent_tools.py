"""Read-only tools an analysis agent can call instead of receiving a giant static prompt.

Every tool takes small arguments, returns a small JSON-serialisable dict, and only READS:
  * the SQLite database is opened with mode=ro (a write attempt raises)
  * no tool accepts a file path, so nothing outside the database can be read
  * results are capped (MAX_ROWS) so one call cannot flood the model's context

`TOOL_SPECS` is the JSON-schema list handed to the model provider (Anthropic tool-use format).
Nothing here talks to a network or a model.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "db"))

MAX_ROWS = 50


def open_readonly(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{Path(db_path).resolve()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _rows(cur) -> List[dict]:
    rows = [dict(r) for r in cur.fetchmany(MAX_ROWS + 1)]
    out = rows[:MAX_ROWS]
    if len(rows) > MAX_ROWS:
        out.append({"truncated": f"more than {MAX_ROWS} rows; narrow the query"})
    return out


class AgentTools:
    def __init__(self, db_path: Path):
        self.conn = open_readonly(db_path)

    # -- tools ---------------------------------------------------------------------------------------------
    def list_experiments(self) -> dict:
        return {"experiments": _rows(self.conn.execute(
            "SELECT s.sweep_name, COUNT(r.run_id) AS runs, SUM(r.is_baseline) AS baselines, "
            "SUM(r.status != 'completed') AS not_completed FROM sweeps s LEFT JOIN runs r ON r.sweep_id = s.sweep_id "
            "GROUP BY s.sweep_id ORDER BY s.created_at DESC"))}

    def list_runs(self, experiment: str) -> dict:
        return {"runs": _rows(self.conn.execute(
            "SELECT r.run_id, r.label, r.strategy, r.dataset, r.seed, r.is_baseline, r.status, r.num_rounds "
            "FROM runs r JOIN sweeps s ON s.sweep_id = r.sweep_id WHERE s.sweep_name = ? ORDER BY r.label, r.seed", (experiment,)))}

    def get_findings(self, experiment: str) -> dict:
        return {"findings": _rows(self.conn.execute(
            "SELECT f.strategy, f.scenario, f.status, f.status_reason, f.n_seeds, f.mean_drop_pp, f.sd_drop_pp, "
            "f.mean_clean_accuracy, f.mean_attacked_accuracy, f.atlas_ids, f.caveats FROM findings f "
            "JOIN sweeps s ON s.sweep_id = f.sweep_id WHERE s.sweep_name = ?", (experiment,))),
            "note": "Statuses are observations compared with the knowledge base, never confirmed novel results."}

    def get_baseline_comparison(self, run_id: str) -> dict:
        return {"comparison": _rows(self.conn.execute("SELECT * FROM baseline_comparisons WHERE attacked_run_id = ?", (run_id,)))}

    def get_run_provenance(self, run_id: str) -> dict:
        return {"provenance": _rows(self.conn.execute(
            "SELECT run_id, git_commit, git_dirty, eval_protocol, eval_overlaps_training, backdoor_asr_protocol, "
            "defense_assumed_malicious, actual_malicious_per_round, assumption_source, trust_strength, trust_min_weight, "
            "trust_warmup_rounds FROM run_provenance WHERE run_id = ?", (run_id,)))}

    def get_execution_summary(self, run_id: str) -> dict:
        return {"rounds": _rows(self.conn.execute(
            "SELECT round, replies_ok, replies_error, designated_malicious, executed, failed FROM round_execution "
            "WHERE run_id = ? ORDER BY round", (run_id,)))}

    def get_defense_detection(self, run_id: str) -> dict:
        return {"selection_defense_rounds": _rows(self.conn.execute(
                    "SELECT round, tp, fp, tn, fn, precision, recall, false_positive_rate FROM defense_detection "
                    "WHERE run_id = ? ORDER BY round", (run_id,))),
                "reweighting_defense_rounds": _rows(self.conn.execute(
                    "SELECT round, malicious_weight_share, malicious_count_share, malicious_influence_ratio, "
                    "derived_tp, derived_fp, derived_fn FROM defense_weight_share WHERE run_id = ? ORDER BY round", (run_id,))),
                "note": "derived_* columns are not the defense's own decision."}

    def kb_lookup(self, attack: str, defense: str) -> dict:
        d = self._canonical("defense", defense)
        a = self._canonical("attack", attack)
        kv = _rows(self.conn.execute(
            "SELECT kv_id, attack, defense, effective, first_demonstrated, mechanism FROM kb_known_vulnerabilities "
            "WHERE attack = ? AND defense = ?", (a, d)))
        return {"attack": a, "defense": d, "known_results": kv,
                "note": "Empty means the knowledge base has no entry for this pair, which is not evidence that the pair is novel."}

    def atlas_for_attack(self, attack: str) -> dict:
        return {"links": _rows(self.conn.execute(
            "SELECT m.technique_id, m.confidence, m.note, t.name, t.tactic FROM attack_atlas_map m "
            "LEFT JOIN atlas_techniques t ON t.technique_id = m.technique_id WHERE m.attack_name = ?", (self._canonical("attack", attack),))),
            "note": "Every link is a tentative judgement, not an ATLAS fact."}

    # -- helpers -------------------------------------------------------------------------------------------
    def _canonical(self, kind: str, name: str) -> str:
        r = self.conn.execute("SELECT canonical FROM kb_terms WHERE kind = ? AND alias = ?", (kind, str(name).strip().lower())).fetchone()
        return r[0] if r else str(name).strip().lower()

    def call(self, name: str, arguments: Dict[str, Any]) -> str:
        """Dispatch one tool call. Unknown tools and bad arguments come back as an error string the model can read."""
        fn: Callable = getattr(self, name, None) if name in TOOL_NAMES else None
        if fn is None:
            return json.dumps({"error": f"unknown tool {name!r}", "available": sorted(TOOL_NAMES)})
        try:
            return json.dumps(fn(**arguments), default=str)
        except (TypeError, sqlite3.Error) as exc:
            return json.dumps({"error": f"{type(exc).__name__}: {exc}"})


def _spec(name: str, description: str, **props: str) -> dict:
    return {"name": name, "description": description,
            "input_schema": {"type": "object", "properties": {k: {"type": "string", "description": v} for k, v in props.items()},
                             "required": list(props), "additionalProperties": False}}


TOOL_SPECS = [
    _spec("list_experiments", "List experiments in the database with run and baseline counts."),
    _spec("list_runs", "List the runs of one experiment (label, defense, seed, status).", experiment="experiment (sweep) name"),
    _spec("get_findings", "Stored findings for an experiment: status vs the literature, mean drop, seeds, caveats.", experiment="experiment name"),
    _spec("get_baseline_comparison", "Attacked-vs-clean comparison for one attacked run.", run_id="run id"),
    _spec("get_run_provenance", "Protocols, git commit, assumed vs actual malicious count and trust settings of one run.", run_id="run id"),
    _spec("get_execution_summary", "Per round: replies ok/failed, designated, executed and failed attackers.", run_id="run id"),
    _spec("get_defense_detection", "Defense decisions vs the designated malicious clients, per round.", run_id="run id"),
    _spec("kb_lookup", "Literature knowledge-base entries for an attack/defense pair.", attack="attack name", defense="defense name"),
    _spec("atlas_for_attack", "Tentative MITRE ATLAS technique links for an attack.", attack="attack name"),
]
TOOL_NAMES = {s["name"] for s in TOOL_SPECS}
