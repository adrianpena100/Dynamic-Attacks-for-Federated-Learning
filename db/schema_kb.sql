-- =============================================================================
-- Dynamic FL database, part 2: MITRE ATLAS, literature knowledge base, findings.
--
-- schema.sql holds the run data (13 tables). This file adds 8 tables that connect those runs to
-- MITRE ATLAS and to the literature knowledge base, so questions like "which of my results touch
-- AML.T0147.002" or "what does the literature say about ALIE against FedMedian" are plain SQL joins.
-- Every statement is IF NOT EXISTS, so it can be applied to a new database or an existing one.
--
-- Source of truth for the kb_* and atlas_* tables is NOT the database:
--   db/known_vulnerabilities.json   (papers, attacks, defenses, known vulnerabilities, novel dimensions)
--   db/atlas_mapping.py             (ATLAS techniques and attack-to-technique links)
-- db/kb_loader.py copies them in (safe to repeat). Edit those two files, not these tables.
-- `findings` is different: it is written per experiment by db/compare.py and is never overwritten by the loader.
-- =============================================================================

-- Where the knowledge-base copy came from (version, date, size), shown in reports for provenance.
CREATE TABLE IF NOT EXISTS kb_meta (
    key    TEXT PRIMARY KEY,
    value  TEXT
);

-- MITRE ATLAS techniques used by this project. Names are as recorded in db/atlas_mapping.py
-- (ATLAS v5.x per its header); check atlas.mitre.org before citing a technique name.
CREATE TABLE IF NOT EXISTS atlas_techniques (
    technique_id  TEXT PRIMARY KEY,   -- e.g. "AML.T0147.002"
    name          TEXT NOT NULL,
    tactic        TEXT,
    description   TEXT,
    url           TEXT,
    category      TEXT                -- project grouping, e.g. "model_poisoning"
);

-- Which ATLAS techniques each of OUR attacks (or attack mechanisms) relates to.
-- FL-specific attacks have no exact ATLAS equivalent, so every link is 'tentative' unless a
-- reviewer upgrades it. attack_name is a primitive (sign_flip, alie, ...) or a mechanism
-- (adaptive_mab, stealth_norm_capping, ...).
CREATE TABLE IF NOT EXISTS attack_atlas_map (
    attack_name   TEXT NOT NULL,
    technique_id  TEXT NOT NULL REFERENCES atlas_techniques(technique_id),
    confidence    TEXT NOT NULL DEFAULT 'tentative',   -- 'tentative' | 'direct'
    note          TEXT,
    PRIMARY KEY (attack_name, technique_id)
);

-- Names and aliases for attacks and defenses in the knowledge base, so "multikrum" finds "krum".
CREATE TABLE IF NOT EXISTS kb_terms (
    kind         TEXT NOT NULL,       -- 'attack' | 'defense'
    canonical    TEXT NOT NULL,       -- name used in kb_known_vulnerabilities
    alias        TEXT NOT NULL,       -- lower-case alias (the canonical name is also stored as an alias)
    category     TEXT,
    description  TEXT,
    assumptions  TEXT,                -- defenses only: JSON list of assumptions the defense relies on
    PRIMARY KEY (kind, alias)
);

CREATE TABLE IF NOT EXISTS kb_papers (
    paper_key            TEXT PRIMARY KEY,   -- e.g. "blanchard2017"
    title                TEXT,
    year                 INTEGER,
    venue                TEXT,
    authors              TEXT,
    url                  TEXT,
    scope                TEXT,               -- 'in_scope' | 'out_of_scope' (relevance to this project)
    attacks_tested       TEXT,               -- JSON list
    defenses_tested      TEXT,               -- JSON list
    adaptive             INTEGER,
    non_iid              INTEGER,
    composite            INTEGER,
    scheduling           INTEGER,
    defense_breaking     INTEGER,
    experimental_results TEXT,
    limitations          TEXT
);

-- Known attack-versus-defense results from the literature.
CREATE TABLE IF NOT EXISTS kb_known_vulnerabilities (
    kv_id               TEXT PRIMARY KEY,    -- e.g. "KV-001"
    attack              TEXT NOT NULL,
    defense             TEXT NOT NULL,
    effective           INTEGER NOT NULL,    -- 1 = the attack is reported to beat the defense, 0 = reported robust
    first_demonstrated  TEXT,                -- paper_key
    confirmed_by        TEXT,                -- JSON list of paper_keys
    mechanism           TEXT,
    atlas_ids           TEXT                 -- JSON list
);
CREATE INDEX IF NOT EXISTS idx_kbkv_pair ON kb_known_vulnerabilities(attack, defense);

-- Attack-design dimensions this project tests (adaptive bandit, churn, delayed onset, ...) and how many
-- of the searched papers were found to test the same dimension.
CREATE TABLE IF NOT EXISTS kb_novel_dimensions (
    nd_id            TEXT PRIMARY KEY,       -- e.g. "ND-001"
    dimension        TEXT,
    config_keys      TEXT,                   -- JSON list, e.g. ["attack-mode=adaptive"]
    description      TEXT,
    papers_searched  INTEGER,
    papers_found     INTEGER
);

-- One row per defense x attack scenario of an experiment: what happened, what the literature says,
-- which ATLAS techniques apply, and a conservative status. Written by db/compare.py.
-- status values (never "confirmed novel"):
--   known_weakness_reproduced  literature reports the attack beats this defense, and damage was observed
--   unexpected_robust          literature reports a weakness, but little damage was observed here
--   known_robust_confirmed     literature reports robustness, and little damage was observed
--   unexpected_weakness        candidate: literature reports robustness, but damage was observed
--   untested_pair_damaging     candidate: the knowledge base covers both sides but not this pair, and damage was observed
--   no_effect_observed         no literature entry for the pair, and little damage was observed
--   no_kb_coverage             the defense or attack is not in the knowledge base, so no comparison is possible
--   no_baseline                no matched clean baseline, so damage cannot be measured
CREATE TABLE IF NOT EXISTS findings (
    finding_id             TEXT PRIMARY KEY,
    sweep_id               TEXT REFERENCES sweeps(sweep_id),
    created_at             TEXT NOT NULL,
    strategy               TEXT NOT NULL,
    scenario               TEXT NOT NULL,     -- attack preset or sweep label, e.g. "mab-churn"
    attack_primitives      TEXT,              -- JSON {primitive: rounds used} as actually run
    n_seeds                INTEGER,
    mean_drop_pp           REAL,              -- clean minus attacked final accuracy, percentage points
    sd_drop_pp             REAL,              -- sample SD across seeds (NULL with one seed)
    mean_clean_accuracy    REAL,
    mean_attacked_accuracy REAL,
    status                 TEXT NOT NULL,
    status_reason          TEXT,
    atlas_ids              TEXT,              -- JSON list, tentative mappings
    kb_vuln_ids            TEXT,              -- JSON list of matching kb_known_vulnerabilities
    kb_paper_keys          TEXT,              -- JSON list of related papers
    novel_dimensions       TEXT,              -- JSON list of kb_novel_dimensions ids this scenario exercises
    prior_runs             INTEGER,           -- comparable results already stored from other experiments
    prior_mean_drop_pp     REAL,
    caveats                TEXT,              -- JSON list, e.g. ["single seed", "no IID control"]
    evidence_json          TEXT
);
CREATE INDEX IF NOT EXISTS idx_findings_sweep ON findings(sweep_id);
CREATE INDEX IF NOT EXISTS idx_findings_status ON findings(status);
