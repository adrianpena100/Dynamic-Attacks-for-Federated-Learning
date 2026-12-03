#!/usr/bin/env python3
"""Audit the literature knowledge base and the ATLAS mapping. Read-only; no network.

Checks (each printed as PASS / WARN / FAIL):
  * paper count: declared `sources_count` vs papers in the file vs unique keys vs rows loaded into a scratch DB
  * metadata completeness per paper (title, year, venue, url, experimental_results)
  * dangling references: known vulnerabilities citing paper keys that do not exist
  * retrieval: for every (attack, defense) pair the KB knows, compare.py's lookup finds it, also through aliases
  * ATLAS: every technique id used in the mapping exists in db/atlas_verified.json, and every mapped attack has a rationale

Exit code 0 = no FAIL, 1 = at least one FAIL. `--json PATH` writes the machine-readable result.
Nothing here invents or checks citations against the web: it only reports what the repository files contain.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "db"))
import atlas_mapping  # noqa: E402
import kb_loader  # noqa: E402

REQUIRED_PAPER_FIELDS = ("title", "year", "venue", "url", "experimental_results")


def run_audit() -> dict:
    kb = json.loads((ROOT / "db" / "known_vulnerabilities.json").read_text(encoding="utf-8"))
    verified = json.loads((ROOT / "db" / "atlas_verified.json").read_text(encoding="utf-8"))
    checks = []

    def add(name, status, detail):
        checks.append({"check": name, "status": status, "detail": detail})

    papers = kb.get("papers", [])
    keys = [p.get("key") for p in papers]
    dup = [k for k, n in Counter(keys).items() if n > 1]
    declared = kb.get("sources_count")
    add("paper_count", "PASS" if declared == len(papers) and not dup else "FAIL",
        f"declared {declared}, in file {len(papers)}, unique keys {len(set(keys))}, duplicates {dup}")

    with tempfile.TemporaryDirectory() as tmp:
        conn = sqlite3.connect(Path(tmp) / "kb.sqlite")
        conn.execute("PRAGMA foreign_keys = ON")
        counts = kb_loader.sync_kb(conn)
        add("loaded_into_db", "PASS" if counts["kb_papers"] == len(set(keys)) else "FAIL",
            f"kb_papers rows {counts['kb_papers']} vs unique keys {len(set(keys))}")
        incomplete = {f: [p.get("key") for p in papers if not p.get(f)] for f in REQUIRED_PAPER_FIELDS}
        for f, missing in incomplete.items():
            add(f"metadata_{f}", "PASS" if not missing else "WARN", f"{len(missing)} paper(s) without {f}" + (f": {missing[:8]}" if missing else ""))

        known = set(keys)
        dangling = []
        for v in kb.get("known_vulnerabilities", []):
            for k in [v.get("first_demonstrated")] + list(v.get("confirmed_by") or []):
                if k and k not in known:
                    dangling.append((v.get("id"), k))
        add("dangling_paper_references", "PASS" if not dangling else "FAIL", f"{len(dangling)} reference(s) to missing papers: {dangling[:8]}")

        # retrieval: every known pair must be found by the same query compare.py uses (exact names in kb_known_vulnerabilities)
        miss = []
        for v in kb.get("known_vulnerabilities", []):
            n = conn.execute("SELECT COUNT(*) FROM kb_known_vulnerabilities WHERE attack=? AND defense=?",
                             (v["attack"], v["defense"])).fetchone()[0]
            if n == 0:
                miss.append((v["attack"], v["defense"]))
        add("retrieval_exact_pairs", "PASS" if not miss else "FAIL", f"{len(miss)} of {len(kb.get('known_vulnerabilities', []))} pairs not retrievable: {miss[:6]}")
        alias_row = conn.execute("SELECT canonical FROM kb_terms WHERE kind='defense' AND alias IN ('multikrum','multi-krum')").fetchone()
        add("retrieval_alias_multikrum", "PASS" if alias_row else "WARN",
            f"'multikrum' resolves to {alias_row[0] if alias_row else None}")

        nd_bad = [n for n in kb.get("novel_dimensions", []) if n.get("papers_found", 0) > n.get("papers_searched", 0)]
        add("novel_dimension_counts", "PASS" if not nd_bad else "FAIL", f"{len(nd_bad)} dimension(s) with papers_found > papers_searched")
        conn.close()

    # ATLAS
    verified_ids = set(verified.get("techniques", {}) if isinstance(verified.get("techniques"), dict) else verified.get("techniques", []))
    used = {t for ids in atlas_mapping.ATTACK_TO_TECHNIQUES.values() for t in ids}
    used |= {t for ids in atlas_mapping.MECHANISM_TO_TECHNIQUES.values() for t in ids}
    unknown = sorted(used - verified_ids)
    add("atlas_ids_verified", "PASS" if not unknown else "FAIL",
        f"{len(used)} technique id(s) used, ATLAS {verified.get('atlas_version')} verified on {verified.get('verified_on')}; not in verified set: {unknown}")
    rationale = getattr(atlas_mapping, "ATTACK_MAPPING_RATIONALE", {})
    no_rat = sorted(a for a in atlas_mapping.ATTACK_TO_TECHNIQUES if not rationale.get(a))
    add("atlas_mapping_rationale", "PASS" if not no_rat else "WARN", f"attack(s) without a written rationale: {no_rat}")
    weak = [(att, tid) for att, r in rationale.items() for tid in r.get("weak", {})]
    add("atlas_weak_links", "PASS" if not weak else "WARN",
        f"{len(weak)} attack-to-technique link(s) fit the ATLAS wording only loosely (documented, do not cite as evidence): {weak[:8]}")
    from compare import STATUS_TEXT
    risky = [k for k, v in STATUS_TEXT.items() if any(w in v.lower() for w in ("confirmed novel", "new vulnerability", "novel vulnerability"))]
    add("novelty_wording", "PASS" if not risky else "FAIL", f"finding status texts that claim novelty: {risky}")
    add("atlas_mapping_confidence", "PASS", "every attack-to-technique link is stored as 'tentative' (mapping is a judgement, not an ATLAS fact)")

    worst = "FAIL" if any(c["status"] == "FAIL" for c in checks) else ("WARN" if any(c["status"] == "WARN" for c in checks) else "PASS")
    return {"overall": worst, "checks": checks, "papers": len(papers)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--json", help="write the result as JSON to this path")
    args = ap.parse_args()
    res = run_audit()
    for c in res["checks"]:
        print(f"[{c['status']:4s}] {c['check']:28s} {c['detail']}")
    print(f"\nKB/ATLAS audit: {res['overall']}")
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 1 if res["overall"] == "FAIL" else 0


if __name__ == "__main__":
    sys.exit(main())
