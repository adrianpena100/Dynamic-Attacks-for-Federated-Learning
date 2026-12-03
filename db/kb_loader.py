"""Copy the literature knowledge base and the ATLAS mapping into the database (see db/schema_kb.sql).

Source of truth stays in two files you can edit and review:
  db/known_vulnerabilities.json   papers, attacks, defenses, known vulnerabilities, novel dimensions
  db/atlas_mapping.py             ATLAS techniques and attack-to-technique links

Usage:
  python db/kb_loader.py                 # sync into db/dynamic_fl.sqlite (or $DYNAMIC_FL_DB)
Called automatically by db/ingest.py and db/compare.py. Repeating it is safe: the kb_* and atlas_*
tables are rebuilt from the files, and the `findings` table is never touched.
"""

from __future__ import annotations

import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Optional

DB_DIR = Path(__file__).parent
KB_PATH = DB_DIR / "known_vulnerabilities.json"
SCHEMA_KB_PATH = DB_DIR / "schema_kb.sql"

sys.path.insert(0, str(DB_DIR))
import atlas_mapping  # noqa: E402


def apply_schema(conn: sqlite3.Connection) -> None:
    """Create the ATLAS / knowledge-base / findings tables if they do not exist yet."""
    conn.executescript(SCHEMA_KB_PATH.read_text(encoding="utf-8"))


def _j(v) -> str:
    return json.dumps(v if v is not None else [], ensure_ascii=False)


def _b(v) -> Optional[int]:
    return None if v is None else int(bool(v))


def sync_kb(conn: sqlite3.Connection, kb_path: Optional[Path] = None) -> dict:
    """Rebuild the kb_* and atlas_* tables from the source files. Returns row counts."""
    apply_schema(conn)
    kb = json.loads(Path(kb_path or KB_PATH).read_text(encoding="utf-8"))

    with conn:
        # children first (foreign keys), and never the findings table
        for t in ("attack_atlas_map", "atlas_techniques", "kb_terms", "kb_papers",
                  "kb_known_vulnerabilities", "kb_novel_dimensions", "kb_meta"):
            conn.execute(f"DELETE FROM {t}")

        for tid, t in atlas_mapping.ATLAS_TECHNIQUES.items():
            conn.execute("INSERT INTO atlas_techniques VALUES (?,?,?,?,?,?)",
                         (tid, t.get("name"), t.get("tactic"), t.get("description"), t.get("url"), t.get("category")))

        note = ("FL-specific attacks have no exact ATLAS equivalent. Mapping is approximate "
                "(see db/atlas_mapping.py), so every link is tentative.")
        for attack, ids in atlas_mapping.ATTACK_TO_TECHNIQUES.items():
            for tid in ids:
                conn.execute("INSERT OR IGNORE INTO attack_atlas_map VALUES (?,?,?,?)", (attack, tid, "tentative", note))
        for mech, ids in atlas_mapping.MECHANISM_TO_TECHNIQUES.items():
            for tid in ids:
                conn.execute("INSERT OR IGNORE INTO attack_atlas_map VALUES (?,?,?,?)", (mech, tid, "tentative", note))

        for kind, table in (("attack", kb.get("attacks", {})), ("defense", kb.get("defenses", {}))):
            for canonical, info in table.items():
                aliases = {canonical.lower()} | {a.lower() for a in info.get("aliases", [])}
                for alias in sorted(aliases):
                    conn.execute("INSERT OR IGNORE INTO kb_terms VALUES (?,?,?,?,?,?)",
                                 (kind, canonical, alias, info.get("category"), info.get("description"),
                                  _j(info.get("assumptions")) if kind == "defense" else None))

        for p in kb.get("papers", []):
            conn.execute("INSERT OR REPLACE INTO kb_papers VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                         (p.get("key"), p.get("title"), p.get("year"), p.get("venue"), p.get("authors"),
                          p.get("url") or p.get("link"), p.get("scope"), _j(p.get("attacks_tested")),
                          _j(p.get("defenses_tested")), _b(p.get("adaptive")), _b(p.get("non_iid")),
                          _b(p.get("composite")), _b(p.get("scheduling")), _b(p.get("defense_breaking")),
                          p.get("experimental_results"), p.get("limitations")))

        for v in kb.get("known_vulnerabilities", []):
            conn.execute("INSERT OR REPLACE INTO kb_known_vulnerabilities VALUES (?,?,?,?,?,?,?,?)",
                         (v["id"], v["attack"], v["defense"], int(bool(v.get("effective"))),
                          v.get("first_demonstrated"), _j(v.get("confirmed_by")), v.get("mechanism"),
                          _j(v.get("atlas_ids"))))

        for nd in kb.get("novel_dimensions", []):
            conn.execute("INSERT OR REPLACE INTO kb_novel_dimensions VALUES (?,?,?,?,?,?)",
                         (nd["id"], nd.get("dimension"), _j(nd.get("config_keys")), nd.get("description"),
                          nd.get("papers_searched"), nd.get("papers_found")))

        for k, v in (("version", kb.get("version")), ("last_updated", kb.get("last_updated")),
                     ("sources_count", kb.get("sources_count")), ("description", kb.get("description")),
                     ("loaded_at", time.strftime("%Y-%m-%dT%H:%M:%S")),
                     ("atlas_version", str(atlas_mapping.ATLAS_VERSION)),
                     ("atlas_verified_on", str(atlas_mapping.ATLAS_VERIFIED_ON)),
                     ("atlas_names_note", f"Technique names and tactics were checked against the official ATLAS data "
                                          f"v{atlas_mapping.ATLAS_VERSION} on {atlas_mapping.ATLAS_VERIFIED_ON}. Which of our attacks "
                                          "map to which technique is a tentative judgement.")):
            conn.execute("INSERT INTO kb_meta VALUES (?,?)", (k, None if v is None else str(v)))

    counts = {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
              for t in ("atlas_techniques", "attack_atlas_map", "kb_terms", "kb_papers",
                        "kb_known_vulnerabilities", "kb_novel_dimensions")}
    return counts


def main() -> int:
    import os
    db_path = Path(os.environ.get("DYNAMIC_FL_DB") or DB_DIR / "dynamic_fl.sqlite")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA foreign_keys = ON")
    counts = sync_kb(conn)
    print(f"Knowledge base synced into {db_path}")
    for k, v in counts.items():
        print(f"  {k:28s} {v}")
    conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
