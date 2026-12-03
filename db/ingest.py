"""
Ingest real experiment run outputs into the Dynamic FL SQLite database.

Usage:
    python db/ingest.py logs/sweeps/fltrust_pilot_vuln__2026-05-01_03-46-10
    python db/ingest.py logs/resnet18_smoke__ylecun_mnist__*
    python db/ingest.py logs/sweeps/*   # ingest all sweeps
"""

import csv
import json
import math
import os
import sqlite3
import sys
import time
import uuid
from pathlib import Path

DB_DIR = Path(__file__).parent
# DYNAMIC_FL_DB points the whole pipeline at another database file (used by tests and by people
# who want their own database instead of the shared one).
DB_PATH = Path(os.environ.get("DYNAMIC_FL_DB") or DB_DIR / "dynamic_fl.sqlite")
SCHEMA_PATH = DB_DIR / "schema.sql"

KNOWN_RUN_COLUMNS = {
    "strategy", "dataset", "partitioner", "dirichlet-alpha", "seed",
    "num-server-rounds", "fraction-train", "local-epochs", "learning-rate",
    "batch-size", "attack-mode", "attack-selection-mode", "attack-layering-mode",
    "attack-adaptive-reward-source",
    "attack-churn-fraction", "attack-window-start-round", "attack-window-end-round",
    "attack-intensity-ramp-multiplier-end", "attack-malicious-fraction",
    "attack-malicious-fraction-mode", "attack-seed", "model",
    "dataset-modality", "num-clients",
}

VISION_DATASETS = {
    "uoft-cs/cifar10", "uoft-cs/cifar100", "ylecun/mnist",
    "zalando-datasets/fashion_mnist", "flwrlabs/femnist",
    "zh-plus/tiny-imagenet", "flwrlabs/usps", "flwrlabs/pacs",
    "flwrlabs/cinic10", "flwrlabs/caltech101", "flwrlabs/office-home",
    "flwrlabs/fed-isic2019", "ufldl-stanford/svhn",
}
TEXT_DATASETS = {
    "sentiment140", "takala/financial_phrasebank", "pauri32/fiqa-2018",
    "zeroshot/twitter-financial-news-sentiment", "bigbio/pubmed_qa",
    "openlifescienceai/medmcqa", "bigbio/med_qa",
    "google-research-datasets/mbpp",
}


def _uid():
    return uuid.uuid4().hex[:12]


def _safe_float(v):
    if v is None or v == "" or v == "nan" or v == "NaN":
        return None
    try:
        f = float(v)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except (ValueError, TypeError):
        return None


def _safe_int(v):
    if v is None or v == "":
        return None
    try:
        return int(float(v))
    except (ValueError, TypeError):
        return None


CORRUPT_ROWS: list = []        # (file, line, reason) for rows skipped since the last reset; reported per run, never silent
_ROUND_OPTIONAL = {"runtime_warnings.csv"}    # these files may legitimately have an empty round


def _read_csv(path):
    """Read a CSV into dicts. Structurally broken rows (wrong field count, unreadable round) are skipped AND recorded
    in CORRUPT_ROWS so the caller can report them."""
    if not path.exists():
        return []
    out = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        has_round = "round" in (reader.fieldnames or []) and path.name not in _ROUND_OPTIONAL
        for row in reader:
            if None in row:
                CORRUPT_ROWS.append((path.name, reader.line_num, "more fields than the header"))
            elif any(v is None for v in row.values()):
                CORRUPT_ROWS.append((path.name, reader.line_num, "fewer fields than the header"))
            elif has_round and _safe_int(row.get("round")) is None:
                CORRUPT_ROWS.append((path.name, reader.line_num, f"round {row.get('round')!r} is not a number"))
            else:
                out.append(row)
    return out


def _infer_modality(dataset, resolved_config):
    explicit = str(resolved_config.get("dataset-modality", "auto")).strip().lower()
    if explicit and explicit != "auto":
        return explicit
    ds = str(dataset).strip().lower()
    if ds in TEXT_DATASETS:
        return "text"
    if ds in VISION_DATASETS:
        return "vision"
    if resolved_config.get("text-key"):
        return "text"
    if resolved_config.get("audio-key"):
        return "audio"
    return "vision"


def _sync_knowledge_base(conn):
    """Make sure the ATLAS / literature tables exist and match db/known_vulnerabilities.json."""
    sys.path.insert(0, str(DB_DIR))
    import kb_loader
    kb_loader.sync_kb(conn)


def _ensure_db(db_path):
    db_path = Path(db_path)
    if not db_path.exists():
        conn = sqlite3.connect(str(db_path))
        conn.execute("PRAGMA foreign_keys = ON")
        with open(SCHEMA_PATH) as f:
            conn.executescript(f.read())
        conn.commit()
        print(f"  Created new database: {db_path}")
        _sync_knowledge_base(conn)
        return conn
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA foreign_keys = ON")
    # Add new columns if missing (for DBs created before schema update)
    try:
        conn.execute("SELECT model_architecture FROM runs LIMIT 0")
    except sqlite3.OperationalError:
        conn.execute("ALTER TABLE runs ADD COLUMN model_architecture TEXT")
        conn.execute("ALTER TABLE runs ADD COLUMN dataset_modality TEXT")
        conn.commit()
    try:
        conn.execute("SELECT atlas_technique_id FROM agent_recommendations LIMIT 0")
    except sqlite3.OperationalError:
        conn.execute("ALTER TABLE agent_recommendations ADD COLUMN atlas_technique_id TEXT")
        conn.execute("ALTER TABLE agent_recommendations ADD COLUMN novelty_status TEXT")
        conn.commit()
    try:
        conn.execute("SELECT adaptive_reward_source FROM runs LIMIT 0")
    except sqlite3.OperationalError:
        conn.execute("ALTER TABLE runs ADD COLUMN adaptive_reward_source TEXT DEFAULT 'server'")
        conn.commit()
    try:
        conn.execute("SELECT status_reason FROM runs LIMIT 0")
    except sqlite3.OperationalError:
        conn.execute("ALTER TABLE runs ADD COLUMN status_reason TEXT")
        conn.commit()
    _apply_additive_block(conn)
    _sync_knowledge_base(conn)
    return conn


def _apply_additive_block(conn):
    """Create tables added after the first schema version. They use IF NOT EXISTS, so this is safe to repeat."""
    text = Path(SCHEMA_PATH).read_text(encoding="utf-8")
    marker = "-- ADDITIVE BLOCK (idempotent)"
    if marker in text:
        conn.executescript(text[text.index(marker):].split("\n", 1)[1])
        conn.commit()


def _run_already_ingested(conn, run_folder):
    row = conn.execute(
        "SELECT run_id FROM runs WHERE run_folder = ?", (run_folder,)
    ).fetchone()
    return row is not None


# ---------------------------------------------------------------------------
# Ingest server-level metrics (evaluate_server__*.csv)
# ---------------------------------------------------------------------------
def _ingest_server_metrics(conn, run_id, metrics_dir):
    rows = []
    for csv_path in sorted(metrics_dir.glob("evaluate_server__*.csv")):
        metric_name = csv_path.stem.replace("evaluate_server__", "")
        for row in _read_csv(csv_path):
            rnd = _safe_int(row.get("round"))
            val = _safe_float(row.get("value"))
            if rnd is not None:
                rows.append((run_id, rnd, metric_name, val))
    if rows:
        conn.executemany(
            "INSERT OR IGNORE INTO round_metrics VALUES (?,?,?,?)", rows
        )
    return len(rows)


# ---------------------------------------------------------------------------
# Ingest client-level metrics (evaluate_client__*.csv, train_client__*.csv)
# ---------------------------------------------------------------------------
def _ingest_client_metrics(conn, run_id, metrics_dir):
    rows = []
    patterns = ["evaluate_client__*.csv", "train_client__*.csv"]
    for pattern in patterns:
        for csv_path in sorted(metrics_dir.glob(pattern)):
            stem = csv_path.stem
            if stem.startswith("evaluate_client__"):
                metric_name = stem.replace("evaluate_client__", "")
            elif stem.startswith("train_client__"):
                metric_name = stem.replace("train_client__", "")
            else:
                continue
            data = _read_csv(csv_path)
            if not data:
                continue
            cols = [c for c in data[0].keys() if c != "round"]
            for row in data:
                rnd = _safe_int(row.get("round"))
                if rnd is None:
                    continue
                for col in cols:
                    val = _safe_float(row[col])
                    client_id = _safe_int(col)
                    if client_id is not None:
                        rows.append((run_id, rnd, client_id, metric_name, val))
    if rows:
        conn.executemany(
            "INSERT OR IGNORE INTO client_metrics VALUES (?,?,?,?,?)", rows
        )
    return len(rows)


# ---------------------------------------------------------------------------
# Ingest attack events (attack_timeline + round_attack_stats)
# ---------------------------------------------------------------------------
def _ingest_attack_events(conn, run_id, summaries_dir):
    timeline_path = summaries_dir / "attack_timeline.csv"
    stats_path = summaries_dir / "round_attack_stats.csv"
    timeline = _read_csv(timeline_path)
    if not timeline:
        return 0

    stats_by_round = {}
    for row in _read_csv(stats_path):
        rnd = _safe_int(row.get("round"))
        if rnd is not None:
            stats_by_round[rnd] = row

    rows = []
    prev_attack = None
    for tl_row in timeline:
        rnd = _safe_int(tl_row.get("round"))
        if rnd is None:
            continue
        attack_name = tl_row.get("attack_name", "")
        mechanism = tl_row.get("mechanism", "")
        intensity = _safe_float(tl_row.get("intensity"))
        mal_frac = _safe_float(tl_row.get("malicious_fraction_used"))
        attack_active = _safe_int(tl_row.get("attack_active"))
        num_selected = _safe_int(tl_row.get("num_selected_clients"))
        num_malicious = _safe_int(tl_row.get("num_malicious"))
        max_norm = _safe_float(tl_row.get("max_norm"))
        max_mal_pre = _safe_float(tl_row.get("max_mal_norm_pre"))
        max_mal_post = _safe_float(tl_row.get("max_mal_norm_post"))

        st = stats_by_round.get(rnd, {})
        honest_p50 = _safe_float(st.get("honest_norm_p50"))
        honest_p90 = _safe_float(st.get("honest_norm_p90"))
        honest_max = _safe_float(st.get("honest_norm_max"))
        stealth_applied = _safe_int(st.get("stealth_applied"))
        stealth_cap = _safe_float(st.get("stealth_cap"))
        stealth_scale = _safe_float(st.get("stealth_scale"))
        defense_assumed = _safe_int(st.get("defense_assumed_num_malicious_nodes"))
        assumption_gap = _safe_int(st.get("assumption_gap"))

        switched = 1 if (prev_attack is not None and prev_attack != attack_name) else 0

        rows.append((
            run_id, rnd, attack_name, attack_active, mechanism,
            intensity, mal_frac, num_selected, num_malicious,
            max_norm, max_mal_pre, max_mal_post,
            honest_p50, honest_p90, honest_max,
            stealth_applied, stealth_cap, stealth_scale,
            defense_assumed, assumption_gap,
            switched, prev_attack,
        ))
        prev_attack = attack_name

    if rows:
        conn.executemany(
            "INSERT OR IGNORE INTO attack_events VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            rows,
        )
    return len(rows)


# ---------------------------------------------------------------------------
# Ingest attack event layers from attack_log.jsonl
# ---------------------------------------------------------------------------
def _ingest_attack_event_layers(conn, run_id, summaries_dir):
    jsonl_path = summaries_dir / "attack_log.jsonl"
    if not jsonl_path.exists():
        return 0

    rows = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            rnd = entry.get("round") or entry.get("server_round")
            if rnd is None:
                continue
            details = entry.get("attack_details", {})
            raw_layers = details.get("layer_details", {})

            if isinstance(raw_layers, dict) and raw_layers:
                layer_items = [
                    (name, info) for name, info in raw_layers.items()
                    if isinstance(info, dict)
                ]
            elif isinstance(raw_layers, list) and raw_layers:
                layer_items = [
                    (ld.get("layer_name", ""), ld) for ld in raw_layers
                ]
            else:
                layer_name = details.get("attack_name") or entry.get("attack_name", "")
                if layer_name:
                    layer_items = [(layer_name, details)]
                else:
                    layer_items = []

            for ln, ld in layer_items:
                if not ln:
                    continue
                lt = ld.get("type", ld.get("layer_type", ""))
                mechanism = ld.get("mechanism", ln)
                rows.append((
                    run_id, rnd, ln, lt, mechanism,
                    _safe_float(ld.get("layer_intensity") or ld.get("intensity")),
                    _safe_float(ld.get("sigma_effective") or ld.get("sigma_eff") or ld.get("sigma")),
                    _safe_float(ld.get("alpha_effective") or ld.get("alpha_eff") or ld.get("alpha")),
                    _safe_float(ld.get("z_effective") or ld.get("z_eff") or ld.get("z")),
                    _safe_float(ld.get("beta_effective") or ld.get("beta_eff") or ld.get("beta")),
                    _safe_float(ld.get("flip_rate_effective") or ld.get("flip_rate")),
                    _safe_int(ld.get("targeted")),
                    _safe_int(ld.get("source_class")),
                    _safe_int(ld.get("target_class") or ld.get("target_label")),
                    _safe_float(ld.get("poison_rate_effective") or ld.get("poison_rate")),
                    _safe_float(ld.get("blend_alpha_effective") or ld.get("blend_alpha")),
                    ld.get("trigger_type"),
                    _safe_int(ld.get("patch_size")),
                ))

    if rows:
        conn.executemany(
            "INSERT OR IGNORE INTO attack_event_layers VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            rows,
        )
    return len(rows)


# ---------------------------------------------------------------------------
# Ingest client attack events
# ---------------------------------------------------------------------------
def _ingest_client_attack_events(conn, run_id, summaries_dir):
    csv_path = summaries_dir / "attack_by_client_round.csv"
    data = _read_csv(csv_path)
    if not data:
        return 0

    rows = []
    for row in data:
        rnd = _safe_int(row.get("round"))
        client_num = _safe_int(row.get("client_number"))
        if rnd is None or client_num is None:
            continue
        rows.append((
            run_id, rnd, client_num,
            row.get("src_node_id", ""),
            _safe_int(row.get("is_malicious")),
            _safe_int(row.get("attack_active")),
            row.get("attack_name", ""),
            row.get("attack_layers", ""),
            _safe_float(row.get("intensity")),
            row.get("attack_layer_intensities", ""),
            _safe_float(row.get("label_flip_flip_rate")),
            _safe_float(row.get("label_flip_flip_rate_effective")),
            _safe_int(row.get("label_flip_targeted")),
            _safe_int(row.get("label_flip_source_class")),
            _safe_int(row.get("label_flip_target_class")),
            _safe_float(row.get("backdoor_poison_rate")),
            _safe_float(row.get("backdoor_poison_rate_effective")),
            _safe_float(row.get("backdoor_blend_alpha")),
            _safe_float(row.get("backdoor_blend_alpha_effective")),
            _safe_int(row.get("backdoor_target_label")),
            row.get("backdoor_trigger_type"),
            _safe_int(row.get("backdoor_patch_size")),
            None, None, None, None,  # poisoning counts (from separate file)
        ))

    if rows:
        conn.executemany(
            "INSERT OR IGNORE INTO client_attack_events VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            rows,
        )
    return len(rows)


# ---------------------------------------------------------------------------
# Ingest trust metrics
# ---------------------------------------------------------------------------
def _ingest_trust_metrics(conn, run_id, summaries_dir, client_map):
    csv_path = summaries_dir / "trust_strategy_by_round.csv"
    data = _read_csv(csv_path)
    if not data:
        return 0

    rows = []
    for row in data:
        rnd = _safe_int(row.get("round"))
        if rnd is None:
            continue
        raw_client_id = row.get("client_id", "")
        strategy = row.get("strategy", "")
        details_raw = row.get("details_json", "")
        details = details_raw.replace(";", ",") if details_raw else ""

        eff_weight = None
        if details:
            try:
                d = json.loads(details)
                eff_weight = _safe_float(d.get("effective_weight"))
            except (json.JSONDecodeError, TypeError):
                pass

        rows.append((
            run_id, rnd, raw_client_id, strategy,
            _safe_float(row.get("trust_score")),
            _safe_int(row.get("selected_for_aggregation")),
            _safe_float(row.get("update_norm")),
            _safe_float(row.get("cosine_to_center")),
            _safe_float(row.get("history_score")),
            _safe_float(row.get("reputation")),
            _safe_int(row.get("num_examples")),
            eff_weight,
            details,
        ))

    if rows:
        conn.executemany(
            "INSERT OR IGNORE INTO trust_metrics VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            rows,
        )
    return len(rows)


# ---------------------------------------------------------------------------
# Ingest defense selection
# ---------------------------------------------------------------------------
def _ingest_defense_selection(conn, run_id, summaries_dir, client_map,
                              attack_client_data):
    csv_path = summaries_dir / "defense_selection_by_round.csv"
    data = _read_csv(csv_path)
    if not data:
        return 0

    malicious_by_round = {}
    for row in attack_client_data:
        rnd = _safe_int(row.get("round"))
        cn = _safe_int(row.get("client_number"))
        is_mal = _safe_int(row.get("is_malicious"))
        if rnd is not None and cn is not None:
            malicious_by_round.setdefault(rnd, {})[cn] = is_mal

    rows = []
    for row in data:
        rnd = _safe_int(row.get("round"))
        if rnd is None:
            continue
        strategy = row.get("defense_strategy", "")
        if strategy == "-" or not strategy:
            continue

        # Only client NUMBERS (stable, small) are stored. Raw node ids are random 64-bit values that differ
        # between runs and do not fit an SQLite INTEGER, so they are never used as a fallback (older runs
        # without numbers simply contribute no per-client rows).
        selected_ids_str = row.get("selected_client_numbers", "")
        if not selected_ids_str:
            continue

        selected_nums = set()
        for part in selected_ids_str.split(";"):
            n = _safe_int(part.strip())
            if n is not None:
                selected_nums.add(n)

        all_clients_this_round = malicious_by_round.get(rnd, {})
        all_nums = set(all_clients_this_round.keys()) | selected_nums

        for cn in sorted(all_nums):
            is_mal = all_clients_this_round.get(cn)
            selected = 1 if cn in selected_nums else 0
            reason = None if selected else "not_selected"
            rows.append((run_id, rnd, cn, strategy, selected, is_mal, reason))

    if rows:
        conn.executemany(
            "INSERT OR IGNORE INTO defense_selection VALUES (?,?,?,?,?,?,?)",
            rows,
        )
    return len(rows)


def _ingest_adaptive_scores(conn, run_id, summaries_dir):
    csv_path = summaries_dir / "adaptive_bandit_state.csv"
    data = _read_csv(csv_path)
    if not data:
        return 0

    rows = []
    for row in data:
        rnd = _safe_int(row.get("round"))
        attack_name = row.get("attack_name", "").strip()
        if rnd is None or not attack_name:
            continue
        rows.append((
            run_id,
            rnd,
            attack_name,
            _safe_float(row.get("reward")),
            _safe_float(row.get("cumulative_reward")),
            _safe_float(row.get("estimated_value")),
            _safe_int(row.get("times_selected")),
            _safe_int(row.get("selected_this_round")),
        ))

    if rows:
        conn.executemany(
            "INSERT OR IGNORE INTO adaptive_attack_scores VALUES (?,?,?,?,?,?,?,?)",
            rows,
        )
    return len(rows)


# ---------------------------------------------------------------------------
# Load client number map
# ---------------------------------------------------------------------------
def _load_client_map(summaries_dir):
    csv_path = summaries_dir / "client_number_map.csv"
    data = _read_csv(csv_path)
    fwd = {}
    rev = {}
    for row in data:
        cn = _safe_int(row.get("client_number"))
        nid = row.get("src_node_id", "")
        if cn is not None:
            fwd[cn] = nid
            rev[nid] = cn
    return fwd, rev


def _observed_malicious_activity(run_dir: Path):
    """Return True if the run's artifacts show any client actually acted
    maliciously, False if artifacts show none, or None if no artifact exists.

    This is the ground truth for whether attacks ran, independent of config
    flags. A run can carry ``attack-enabled=True`` (a pyproject default) in its
    resolved config yet have zero malicious clients every round, so config flags
    alone cannot distinguish a real attacked run from a clean baseline.
    """
    summary = run_dir / "summaries" / "run_config_and_summary.json"
    if summary.exists():
        try:
            with open(summary, encoding="utf-8") as f:
                sj = json.load(f)
            if sj.get("ever_malicious_client_ids"):
                return True
            counts = sj.get("per_round_malicious_counts")
            if counts is not None:
                total = sum(x for x in counts if isinstance(x, (int, float)))
                return total > 0
        except Exception:
            pass
    timeline = run_dir / "summaries" / "attack_timeline.csv"
    if timeline.exists():
        try:
            with open(timeline, encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    nm = row.get("num_malicious")
                    if nm not in (None, "", "0", "0.0"):
                        try:
                            if float(nm) > 0:
                                return True
                        except ValueError:
                            pass
            return False
        except Exception:
            pass
    return None


# ---------------------------------------------------------------------------
# Ingest one run
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Per-client metrics (metrics/per_client_metrics.json)
# ---------------------------------------------------------------------------
def _ingest_client_metrics_json(conn, run_dir, run_id):
    """Fill client_metrics from per_client_metrics.json. Returns (rows inserted, series skipped as unmappable).

    The two groups use different id spaces: `evaluate_client` is keyed by the Flower node id, `train_client` by the
    data partition id. Both are mapped to client_number (partition + 1) with summaries/client_identity_map.csv. If that
    file is missing (older runs), node ids are mapped with client_number_map.csv and partition keys are NOT guessed:
    those series are counted as skipped instead of being stored under a possibly wrong client.
    """
    path = run_dir / "metrics" / "per_client_metrics.json"
    if not path.exists():
        return 0, 0
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    node_to_number = {}
    have_identity = False
    ident = run_dir / "summaries" / "client_identity_map.csv"
    if ident.exists():
        have_identity = True
        for r in _read_csv(ident):
            n = _safe_int(r.get("client_number"))
            if n is not None:
                node_to_number[str(r.get("node_id"))] = n
    else:
        cmap = run_dir / "summaries" / "client_number_map.csv"
        for r in _read_csv(cmap):
            n = _safe_int(r.get("client_number"))
            if n is not None:
                node_to_number[str(r.get("src_node_id"))] = n
    rows, skipped = [], 0
    for group, by_client in (doc or {}).items():
        for key, metrics in (by_client or {}).items():
            if group == "evaluate_client":
                number = node_to_number.get(str(key))
            elif group == "train_client" and have_identity:
                part = _safe_int(key)
                number = None if part is None else part + 1
            else:
                number = None
            if number is None:
                skipped += 1
                continue
            for metric, series in (metrics or {}).items():
                for rnd, val in series:
                    rows.append((run_id, int(rnd), int(number), f"{group}.{metric}", _safe_float(val)))
    if rows:
        conn.executemany("INSERT OR IGNORE INTO client_metrics VALUES (?,?,?,?,?)", rows)
    return len(rows), skipped


# ---------------------------------------------------------------------------
# Provenance and the other per-run files added during remediation
# ---------------------------------------------------------------------------
def _nullable(v):
    """CSV cell -> float or None (empty means undefined, never 0)."""
    return _safe_float(v) if v not in (None, "") else None


def _ingest_provenance(conn, run_dir, run_id):
    path = run_dir / "summaries" / "effective_config.json"
    if not path.exists():
        return 0
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    res, env, prot = doc.get("resolved", {}), doc.get("environment", {}), doc.get("protocols", {})
    ev, trust = res.get("evaluation", {}) or {}, res.get("trust", {}) or {}
    git = env.get("git", {}) or {}
    conn.execute(
        "INSERT OR REPLACE INTO run_provenance VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (run_id, json.dumps(doc, sort_keys=True), git.get("commit"),
         None if git.get("dirty") is None else int(bool(git["dirty"])),
         ev.get("eval_protocol"),
         None if "eval_overlaps_client_training_data" not in ev else int(bool(ev["eval_overlaps_client_training_data"])),
         prot.get("backdoor_asr"), res.get("defense_assumed_malicious_nodes"), res.get("actual_malicious_nodes_per_round"),
         res.get("defense_assumed_malicious_source"), trust.get("strength"), trust.get("min_weight"),
         trust.get("warmup_rounds")))
    return 1


def _ingest_run_files(conn, run_dir, run_id):
    """Ingest the per-run CSVs added in the remediation. Returns {table: rows}.

    Rows skipped because they are corrupt are counted in the result as 'corrupt_rows_skipped' and stored as
    runtime_warnings rows (kind 'ingest_corrupt_row'), so a damaged artifact is visible in the database."""
    del CORRUPT_ROWS[:]
    s = run_dir / "summaries"
    counts = {}

    rows = [(run_id, str(r.get("node_id")), _safe_int(r.get("partition_id")), _safe_int(r.get("client_number")))
            for r in _read_csv(s / "client_identity_map.csv")]
    conn.executemany("INSERT OR IGNORE INTO client_identity VALUES (?,?,?,?)", rows)
    counts["client_identity"] = len(rows)

    rows = [(run_id, _safe_int(r.get("round")), _safe_int(r.get("num_selected")), _safe_int(r.get("num_replies_ok")),
             _safe_int(r.get("num_replies_error")), _safe_int(r.get("designated_malicious")),
             _safe_int(r.get("participating_malicious")), _safe_int(r.get("executed")), _safe_int(r.get("failed")),
             r.get("skipped_reasons") or None, r.get("layers_scheduled") or None, r.get("update_layers_applied") or None,
             r.get("update_layers_overwritten") or None, r.get("executed_label_flip") or None,
             r.get("executed_backdoor") or None, r.get("round_status") or None) for r in _read_csv(s / "round_execution.csv") if _safe_int(r.get("round")) is not None]
    conn.executemany("INSERT OR IGNORE INTO round_execution VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    counts["round_execution"] = len(rows)

    rows = [(run_id, i, _safe_int(r.get("round")), r.get("kind"), r.get("message"))
            for i, r in enumerate(_read_csv(s / "runtime_warnings.csv"))]
    conn.executemany("INSERT OR IGNORE INTO runtime_warnings VALUES (?,?,?,?,?)", rows)
    counts["runtime_warnings"] = len(rows)

    rows = [(run_id, _safe_int(r.get("round")), r.get("attack_used"), r.get("source"), r.get("metric"),
             _nullable(r.get("previous")), _nullable(r.get("current")), _nullable(r.get("reward")),
             _safe_int(r.get("observed")), r.get("reason"))
            for r in _read_csv(s / "adaptive_reward_observations.csv") if _safe_int(r.get("round")) is not None]
    conn.executemany("INSERT OR IGNORE INTO adaptive_reward_observations VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
    counts["adaptive_reward_observations"] = len(rows)

    rows = [(run_id, _safe_int(r.get("round")), r.get("defense"), r.get("stage"), r.get("ground_truth"),
             _safe_int(r.get("tp")), _safe_int(r.get("fp")), _safe_int(r.get("tn")), _safe_int(r.get("fn")),
             _nullable(r.get("precision")), _nullable(r.get("recall")), _nullable(r.get("false_positive_rate")),
             _nullable(r.get("f1"))) for r in _read_csv(s / "defense_detection_by_round.csv")
            if _safe_int(r.get("round")) is not None]
    conn.executemany("INSERT OR IGNORE INTO defense_detection VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    counts["defense_detection"] = len(rows)

    rows = [(run_id, _safe_int(r.get("round")), r.get("defense"), r.get("ground_truth"), _safe_int(r.get("num_clients")),
             _safe_int(r.get("num_malicious")), _nullable(r.get("malicious_weight_share")),
             _nullable(r.get("malicious_count_share")), _nullable(r.get("malicious_influence_ratio")),
             _nullable(r.get("derived_flag_ratio")), _safe_int(r.get("derived_tp")), _safe_int(r.get("derived_fp")),
             _safe_int(r.get("derived_tn")), _safe_int(r.get("derived_fn")))
            for r in _read_csv(s / "defense_weight_share_by_round.csv") if _safe_int(r.get("round")) is not None]
    conn.executemany("INSERT OR IGNORE INTO defense_weight_share VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    counts["defense_weight_share"] = len(rows)

    rows = [(run_id, _safe_int(r.get("round")), _safe_int(r.get("true_class")), _safe_int(r.get("pred_class")),
             _safe_int(r.get("count"))) for r in _read_csv(s / "confusion_matrix.csv")
            if _safe_int(r.get("round")) is not None]
    conn.executemany("INSERT OR IGNORE INTO confusion_matrix VALUES (?,?,?,?,?)", rows)
    counts["confusion_matrix"] = len(rows)

    rows = [(run_id, r.get("metric"), _nullable(r.get("value"))) for r in _read_csv(Path(run_dir) / "metrics" / "evaluate_server_round0.csv")]
    conn.executemany("INSERT OR IGNORE INTO round0_evaluation VALUES (?,?,?)", rows)
    counts["round0_evaluation"] = len(rows)

    if CORRUPT_ROWS:
        warn = [(run_id, 100000 + i, None, "ingest_corrupt_row", f"{name} line {line}: {why} (row skipped)")
                for i, (name, line, why) in enumerate(CORRUPT_ROWS)]
        conn.executemany("INSERT OR IGNORE INTO runtime_warnings VALUES (?,?,?,?,?)", warn)
        print(f"  WARNING {run_dir}: skipped {len(CORRUPT_ROWS)} corrupt CSV row(s); see runtime_warnings (kind ingest_corrupt_row)")
    counts["corrupt_rows_skipped"] = len(CORRUPT_ROWS)
    return counts


def _sentinel_to_none(v):
    """-1 in a run config means "not set" (see CLAUDE.md sentinel convention). The database stores NULL instead."""
    return None if v is None or (isinstance(v, (int, float)) and float(v) == -1.0) or str(v).strip() in ("", "-1", "-1.0") else v


def _run_status(n_server_rows, rounds_with_metrics, configured_rounds):
    """Honest run status from artifacts. Returns (status, reason)."""
    if n_server_rows == 0:
        return "empty", "no server metrics in the run folder (the run did not produce results)"
    if configured_rounds and rounds_with_metrics < configured_rounds:
        return "partial", f"server metrics for {rounds_with_metrics} of {configured_rounds} configured rounds"
    return "completed", None


def _ingest_one_run(conn, run_dir, sweep_id, sweep_row=None):
    run_dir = Path(run_dir)
    meta_path = run_dir / "meta.json"
    if not meta_path.exists():
        print(f"  SKIP {run_dir.name} — no meta.json")
        return None

    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)

    run_folder = str(run_dir)
    if _run_already_ingested(conn, run_folder):
        print(f"  SKIP {run_dir.name} — already ingested")
        return None

    rc = meta.get("resolved_config_for_naming", {})
    dataset = str(meta.get("dataset", rc.get("dataset", "")))
    strategy = str(meta.get("strategy", rc.get("strategy", "")))
    timestamp = meta.get("timestamp", "")

    attack_mode = str(rc.get("attack-mode", "")).strip()
    if attack_mode in ("", "off", "none"):
        attack_mode = None
    selection_mode = str(rc.get("attack-selection-mode", "")).strip() or None
    if selection_mode in ("", "none"):
        selection_mode = None
    layering_mode = str(rc.get("attack-layering-mode", "")).strip() or None
    if layering_mode in ("", "none"):
        layering_mode = None

    # Whether attacks ACTUALLY ran is ground truth from run artifacts, not from
    # the flat "attack-mode" key. When attacks are configured via the
    # [tool.flwr.attack] table, attack-mode is empty even though attacks ran, so
    # keying is_baseline off attack-mode alone mislabels attacked runs as clean
    # baselines. Prefer observed malicious activity; fall back to config/label
    # signals only when no run artifact exists to read.
    attacks_ran = _observed_malicious_activity(run_dir)

    if sweep_row:
        label = sweep_row.get("label", "")
        label_says_baseline = "BASELINE" in label.upper() or "clean" in label.lower()
        seed = _safe_int(sweep_row.get("seed"))
    else:
        label = run_dir.name
        label_says_baseline = False
        seed = _safe_int(rc.get("attack-seed"))

    if attacks_ran is None:
        is_baseline = 1 if (attack_mode is None or label_says_baseline) else 0
    else:
        is_baseline = 0 if attacks_ran else 1
    attack_enabled = 0 if is_baseline else 1
    if is_baseline:
        attack_mode = None

    model_arch = str(rc.get("model", "")).strip() or None
    modality = _infer_modality(dataset, rc)
    partitioner = str(rc.get("partitioner", "")).strip() or None
    dirichlet_alpha = _safe_float(rc.get("dirichlet-alpha"))
    is_iid = 1 if partitioner == "iid" else 0

    run_id = f"run_{_uid()}"

    adaptive_reward_source = "server"
    summary_json = run_dir / "summaries" / "run_config_and_summary.json"
    if summary_json.exists():
        try:
            with open(summary_json) as _f:
                _sj = json.load(_f)
            _rac = _sj.get("resolved_attack_config", {})
            adaptive_reward_source = str(_rac.get("adaptive_reward_source", "server") or "server").strip().lower()
        except Exception:
            pass
    if adaptive_reward_source not in ("server", "client"):
        adaptive_reward_source = "server"

    conn.execute(
        """INSERT INTO runs (
               run_id, sweep_id, label, run_name, run_folder,
               strategy, dataset, partitioner, dirichlet_alpha, is_iid,
               seed, num_clients, num_rounds, fraction_train,
               local_epochs, learning_rate, batch_size,
               is_baseline, attack_enabled,
               attack_mode, adaptive_reward_source, selection_mode, layering_mode,
               churn_fraction, attack_window_start, attack_window_end,
               ramp_end, malicious_fraction,
               model_architecture, dataset_modality,
               status, created_at
           ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            run_id, sweep_id, label, run_dir.name, run_folder,
            strategy, dataset, partitioner, dirichlet_alpha, is_iid,
            seed,
            _safe_int(rc.get("num-total-clients"))
            or _safe_int(rc.get("num-clients")),          # NULL when the run did not record it (no invented default)
            _safe_int(rc.get("num-server-rounds")),
            _safe_float(rc.get("fraction-train")),
            _safe_int(rc.get("local-epochs")),
            _safe_float(rc.get("learning-rate")),
            _safe_int(rc.get("batch-size")),
            is_baseline, attack_enabled,
            attack_mode, adaptive_reward_source, selection_mode, layering_mode,
            _safe_float(_sentinel_to_none(rc.get("attack-churn-fraction"))),
            _safe_int(_sentinel_to_none(rc.get("attack-window-start-round"))),
            _safe_int(_sentinel_to_none(rc.get("attack-window-end-round"))),
            _safe_float(_sentinel_to_none(rc.get("attack-intensity-ramp-multiplier-end"))),
            _safe_float(_sentinel_to_none(rc.get("attack-malicious-fraction"))),
            model_arch, modality,
            "completed", timestamp,
        ),
    )

    overflow_keys = set(rc.keys()) - KNOWN_RUN_COLUMNS
    for key in sorted(overflow_keys):
        val = rc[key]
        if val is None or val == "" or val == -1 or val == -1.0:
            continue
        conn.execute(
            "INSERT OR IGNORE INTO run_config VALUES (?,?,?)",
            (run_id, key, str(val)),
        )

    metrics_dir = run_dir / "metrics"
    summaries_dir = run_dir / "summaries"

    n_srv = 0
    n_cli = 0
    if metrics_dir.exists():
        n_srv = _ingest_server_metrics(conn, run_id, metrics_dir)
        n_cli = _ingest_client_metrics(conn, run_id, metrics_dir)
        n_cli_json, n_cli_skipped = _ingest_client_metrics_json(conn, run_dir, run_id)
        n_cli += n_cli_json
        if n_cli_skipped:
            print(f"    NOTE: {n_cli_skipped} per-client series skipped (no client identity map in this older run)")

    # Honest status from what was actually ingested (a folder without server metrics is not a completed run).
    n_acc_rounds = conn.execute(
        "SELECT COUNT(DISTINCT round) FROM round_metrics WHERE run_id=? AND metric_name='accuracy'", (run_id,)).fetchone()[0]
    status, status_reason = _run_status(n_srv, n_acc_rounds, _safe_int(rc.get("num-server-rounds")))
    conn.execute("UPDATE runs SET status=?, status_reason=? WHERE run_id=?", (status, status_reason, run_id))
    if status != "completed":
        print(f"    WARNING: run status is '{status}': {status_reason}")

    n_atk = 0
    n_layers = 0
    n_cli_atk = 0
    n_trust = 0
    n_def = 0
    n_adaptive = 0

    if summaries_dir.exists():
        client_fwd, client_rev = _load_client_map(summaries_dir)

        n_atk = _ingest_attack_events(conn, run_id, summaries_dir)
        n_layers = _ingest_attack_event_layers(conn, run_id, summaries_dir)

        attack_client_csv = summaries_dir / "attack_by_client_round.csv"
        attack_client_data = _read_csv(attack_client_csv)
        n_cli_atk = _ingest_client_attack_events(conn, run_id, summaries_dir)
        n_trust = _ingest_trust_metrics(conn, run_id, summaries_dir, client_fwd)
        n_def = _ingest_defense_selection(
            conn, run_id, summaries_dir, client_fwd, attack_client_data
        )
        n_adaptive = _ingest_adaptive_scores(conn, run_id, summaries_dir)
        _ingest_provenance(conn, run_dir, run_id)
        _ingest_run_files(conn, run_dir, run_id)

    bl_tag = "baseline" if is_baseline else "attacked"
    print(
        f"  {bl_tag:8s} {strategy:14s} {dataset:25s} "
        f"srv={n_srv} cli={n_cli} atk={n_atk} layers={n_layers} "
        f"cli_atk={n_cli_atk} trust={n_trust} def={n_def} adaptive={n_adaptive}"
    )
    return run_id


# ---------------------------------------------------------------------------
# Compute baseline comparisons
# ---------------------------------------------------------------------------
def _compute_baseline_comparisons(conn):
    """Pair every attacked run with a clean baseline that differs ONLY in the attack.

    Matched on: defense, dataset, partitioner, alpha, seed, client count, rounds, model, training settings and, for runs
    that recorded them (run_provenance): evaluation protocol, backdoor-ASR protocol, the defense's assumed malicious
    count and the trust settings. None matches None, so two older runs without provenance still pair, but an old
    baseline never pairs with a new attacked run (their protocols are not comparable).
    Only runs with status 'completed' are paired. Pairs that would match except for the defense assumption are NOT
    paired; they are printed so the mismatch is visible (audit H10).
    """
    base_cols = ("r.run_id, r.strategy, r.dataset, r.partitioner, r.dirichlet_alpha, r.seed, r.num_clients, r.num_rounds, "
                 "r.model_architecture, r.local_epochs, r.learning_rate, r.batch_size, r.fraction_train")
    prov_cols = ("p.eval_protocol, p.backdoor_asr_protocol, p.trust_strength, p.trust_min_weight, p.trust_warmup_rounds")
    assume_col = "p.defense_assumed_malicious"
    q = (f"SELECT {base_cols}, {prov_cols}, {assume_col}, r.sweep_id FROM runs r "
         "LEFT JOIN run_provenance p ON p.run_id = r.run_id WHERE r.is_baseline = {b} AND r.status = 'completed'")
    attacked = conn.execute(q.format(b=0)).fetchall()
    baselines = conn.execute(q.format(b=1)).fetchall()
    n_base, n_prov = 13, 5                       # key = settings columns + provenance columns; then assumed count; then sweep

    ASSUMPTION_DEFENSES = {"krum", "multikrum", "bulyan"}      # only these size themselves from the assumed malicious count

    def split(row):
        assumed = row[n_base + n_prov] if str(row[1]).lower() in ASSUMPTION_DEFENSES else None
        return row[1:n_base + n_prov], assumed, row[-1]

    bl_same_sweep, bl_any, bl_loose = {}, {}, {}
    for row in baselines:
        key, assumed, sweep = split(row)
        bl_same_sweep[(sweep, key, assumed)] = row[0]
        bl_any[(key, assumed)] = row[0]
        bl_loose[key] = (row[0], assumed)

    pairs = []                                   # (attacked_id, baseline_id, strategy, key)
    for row in attacked:
        key, assumed, sweep = split(row)
        bl_id = bl_same_sweep.get((sweep, key, assumed)) or bl_any.get((key, assumed))
        if bl_id is None:
            if key in bl_loose:
                print(f"  NOT PAIRED {row[0]}: a baseline exists but the defense assumption differs "
                      f"(attacked assumes {assumed}, baseline assumes {bl_loose[key][1]}). Set defense-assumed-malicious-fraction "
                      f"explicitly so both runs use the same defense.")
            continue
        if conn.execute("SELECT 1 FROM baseline_comparisons WHERE attacked_run_id = ?", (row[0],)).fetchone():
            continue                             # one comparison per attacked run
        pairs.append((row[0], bl_id, row[1], key))

    # number of distinct seeds per setting (everything except the seed, which is key index 4)
    seeds_by_setting = {}
    for atk_id, bl_id, strat, key in pairs:
        seeds_by_setting.setdefault(key[:4] + key[5:], set()).add(key[4])
    conn.execute("SELECT 1")                     # keep the cursor simple

    def _final(run_id, metric):
        r = conn.execute("SELECT metric_value FROM round_metrics WHERE run_id=? AND metric_name=? ORDER BY round DESC LIMIT 1",
                         (run_id, metric)).fetchone()
        return r[0] if r else None

    def _drop(a, b):
        return round(a - b, 6) if a is not None and b is not None else None

    def _ratio(num, den):
        return round(num / den, 6) if num is not None and den and den > 0 else None

    def _recovery(run_id):
        """DERIVED: accuracy rose >= 5 pp from its minimum, and that minimum was before the last round. NULL if < 4 rounds."""
        series = conn.execute("SELECT round, metric_value FROM round_metrics WHERE run_id=? AND metric_name='accuracy' "
                              "AND metric_value IS NOT NULL ORDER BY round", (run_id,)).fetchall()
        if len(series) < 4:
            return None
        low_round, low = min(series, key=lambda t: t[1])
        return 1 if (low_round < series[-1][0] and series[-1][1] - low >= 0.05) else 0

    count = 0
    for atk_id, bl_id, strat, key in pairs:
        bl_acc, atk_acc = _final(bl_id, "accuracy"), _final(atk_id, "accuracy")
        bl_f1m, atk_f1m = _final(bl_id, "f1_macro"), _final(atk_id, "f1_macro")
        bl_f1w, atk_f1w = _final(bl_id, "f1_weighted"), _final(atk_id, "f1_weighted")
        bl_asr, atk_asr = _final(bl_id, "backdoor_asr"), _final(atk_id, "backdoor_asr")
        bl_loss, atk_loss = _final(bl_id, "loss"), _final(atk_id, "loss")
        n_seeds = len(seeds_by_setting[key[:4] + key[5:]])
        conn.execute(
            """INSERT OR IGNORE INTO baseline_comparisons VALUES
               (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                f"cmp_{_uid()}", atk_id, bl_id, strat,
                bl_acc, atk_acc, _drop(bl_acc, atk_acc), _ratio(atk_acc, bl_acc),
                bl_f1m, atk_f1m, _drop(bl_f1m, atk_f1m),
                bl_f1w, atk_f1w, _drop(bl_f1w, atk_f1w),
                bl_asr, atk_asr, _drop(atk_asr, bl_asr),
                bl_loss, atk_loss, _drop(atk_loss, bl_loss),
                1 if atk_acc is not None and atk_acc < 0.05 else 0, _recovery(atk_id),
                1, n_seeds, 1 if n_seeds >= 3 else 0, 0 if n_seeds >= 3 else 1,
            ),
        )
        count += 1
    return count


# ---------------------------------------------------------------------------
# Ingest a sweep directory
# ---------------------------------------------------------------------------
def ingest_sweep(sweep_dir, db_path=None):
    sweep_dir = Path(sweep_dir)
    db_path = Path(db_path or DB_PATH)
    conn = _ensure_db(db_path)

    settings_path = sweep_dir / "sweep_settings.csv"
    settings = _read_csv(settings_path)

    sweep_id = f"sweep_{_uid()}"
    sweep_name = sweep_dir.name

    run_dirs = [
        d for d in sorted(sweep_dir.iterdir())
        if d.is_dir() and (d / "meta.json").exists()
    ]

    strategies_set = set()
    seeds_set = set()
    dataset_val = None

    for row in settings:
        if row.get("seed"):
            seeds_set.add(row["seed"])

    print(f"\nIngesting sweep: {sweep_name} ({len(run_dirs)} runs)")

    conn.execute(
        "INSERT OR IGNORE INTO sweeps VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        (sweep_id, sweep_name, "", None, None, None, None, 0, "", "", None),
    )

    run_ids = []
    settings_by_folder = {row.get("run_folder", ""): row for row in settings}

    for run_dir in run_dirs:
        sweep_row = settings_by_folder.get(run_dir.name)
        rid = _ingest_one_run(conn, run_dir, sweep_id, sweep_row)
        if rid:
            run_ids.append(rid)
            r = conn.execute("SELECT strategy, dataset, seed FROM runs WHERE run_id=?", (rid,)).fetchone()
            if r:
                strategies_set.add(r[0])
                dataset_val = r[1]
                if r[2]:
                    seeds_set.add(str(r[2]))

    conn.execute(
        """UPDATE sweeps SET dataset=?, num_runs=?, strategies=?, seeds=?
           WHERE sweep_id=?""",
        (dataset_val, len(run_ids),
         ",".join(sorted(strategies_set)),
         ",".join(sorted(seeds_set)),
         sweep_id),
    )

    n_cmp = _compute_baseline_comparisons(conn)
    print(f"  Computed {n_cmp} baseline comparisons")

    conn.commit()
    conn.close()
    print(f"  Done. Ingested {len(run_ids)} runs into {db_path}")
    return len(run_ids)


# ---------------------------------------------------------------------------
# Ingest an experiment folder written by scripts/run_experiment.py
# (logs/experiments/<name>__<time>/ with runs.csv, experiment.toml, one folder per run)
# ---------------------------------------------------------------------------
def ingest_experiment(exp_dir, db_path=None):
    """Ingest every finished run of an experiment. Safe to run twice: finished runs are skipped.

    Returns the list of run_ids that were newly added.
    """
    exp_dir = Path(exp_dir)
    db_path = Path(db_path or DB_PATH)
    rows = _read_csv(exp_dir / "runs.csv")
    ok = [r for r in rows if r.get("status") == "ok" and r.get("folder")]

    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = _ensure_db(db_path)
    name = exp_dir.name
    existing = conn.execute("SELECT sweep_id FROM sweeps WHERE sweep_name = ?", (name,)).fetchone()
    if existing:
        sweep_id = existing[0]
    else:
        sweep_id = f"sweep_{_uid()}"
        conn.execute(
            "INSERT INTO sweeps VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (sweep_id, name, time.strftime("%Y-%m-%dT%H:%M:%S"), None, None, None,
             str(exp_dir / "experiment.toml"), 0, "", "", "experiment mode"),
        )

    print(f"\nIngesting experiment: {name} ({len(ok)} finished runs)")
    new_ids = []
    for r in ok:
        run_dir = exp_dir / r["folder"]
        if not run_dir.is_dir():
            print(f"  SKIP {r['folder']} (folder missing)")
            continue
        rid = _ingest_one_run(conn, run_dir, sweep_id, {"label": r["label"], "seed": r["seed"]})
        if rid:
            new_ids.append(rid)

    stats = conn.execute(
        "SELECT dataset, partitioner, dirichlet_alpha, group_concat(distinct strategy), group_concat(distinct seed), count(*) "
        "FROM runs WHERE sweep_id = ?", (sweep_id,)).fetchone()
    conn.execute(
        "UPDATE sweeps SET dataset=?, partitioner=?, dirichlet_alpha=?, strategies=?, seeds=?, num_runs=? WHERE sweep_id=?",
        (stats[0], stats[1], stats[2], stats[3], stats[4], stats[5], sweep_id),
    )
    n_cmp = _compute_baseline_comparisons(conn)
    print(f"  Computed {n_cmp} baseline comparison(s)")
    conn.commit()
    conn.close()
    print(f"  Done. {len(new_ids)} new run(s) added to {db_path}")
    return new_ids


# ---------------------------------------------------------------------------
# Ingest a standalone run (not in a sweep)
# ---------------------------------------------------------------------------
def ingest_standalone_run(run_dir, db_path=None):
    run_dir = Path(run_dir)
    db_path = Path(db_path or DB_PATH)
    conn = _ensure_db(db_path)

    sweep_id = f"sweep_standalone_{_uid()}"
    sweep_name = f"standalone__{run_dir.name}"

    print(f"\nIngesting standalone run: {run_dir.name}")

    conn.execute(
        "INSERT OR IGNORE INTO sweeps VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        (sweep_id, sweep_name, "", None, None, None, None, 0, "", None, "standalone run"),
    )

    rid = _ingest_one_run(conn, run_dir, sweep_id, sweep_row=None)

    if rid:
        r = conn.execute("SELECT strategy, dataset FROM runs WHERE run_id=?", (rid,)).fetchone()
        conn.execute(
            "UPDATE sweeps SET dataset=?, num_runs=1, strategies=? WHERE sweep_id=?",
            (r[1] if r else None, r[0] if r else None, sweep_id),
        )
        n_cmp = _compute_baseline_comparisons(conn)
        if n_cmp:
            print(f"  Computed {n_cmp} baseline comparison(s)")
        conn.commit()
        print(f"  Done. Ingested 1 run into {db_path}")
    else:
        print("  No run ingested.")

    conn.close()
    return 1 if rid else 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    if len(sys.argv) < 2:
        print("Usage: python db/ingest.py <path> [<path> ...]")
        print("  path can be a sweep directory or a standalone run directory")
        sys.exit(1)

    total = 0
    for path_str in sys.argv[1:]:
        p = Path(path_str)
        if not p.exists():
            print(f"SKIP: {p} does not exist")
            continue

        if (p / "runs.csv").exists() and (p / "experiment.toml").exists():
            total += len(ingest_experiment(p))
        elif (p / "sweep_settings.csv").exists():
            total += ingest_sweep(p)
        elif (p / "meta.json").exists():
            total += ingest_standalone_run(p)
        else:
            print(f"SKIP: {p} — not a sweep dir or run dir (no sweep_settings.csv or meta.json)")

    print(f"\nTotal runs ingested: {total}")


if __name__ == "__main__":
    main()
