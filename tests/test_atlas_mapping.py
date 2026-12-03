"""Checks that the ATLAS names, tactics and IDs used by the project match the pinned official snapshot
(db/atlas_verified.json, taken from ATLAS v2026.11), and that no retired ID has crept back in."""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "db"))

import atlas_mapping as am  # noqa: E402

SNAP = json.loads((ROOT / "db" / "atlas_verified.json").read_text(encoding="utf-8"))
OFFICIAL = SNAP["techniques"]


def test_every_technique_matches_official_name_and_tactics():
    assert set(am.ATLAS_TECHNIQUES) <= set(OFFICIAL), set(am.ATLAS_TECHNIQUES) - set(OFFICIAL)
    for tid, t in am.ATLAS_TECHNIQUES.items():
        assert t["name"] == OFFICIAL[tid]["name"], (tid, t["name"], OFFICIAL[tid]["name"])
        assert t["tactic"] == "; ".join(OFFICIAL[tid]["tactics"]), tid


def test_every_id_used_in_mappings_exists_in_the_official_snapshot():
    used = {i for ids in am.ATTACK_TO_TECHNIQUES.values() for i in ids}
    used |= {i for ids in am.MECHANISM_TO_TECHNIQUES.values() for i in ids}
    used |= set(am.ATLAS_SUB_CATEGORIES)
    kb = (ROOT / "db" / "known_vulnerabilities.json").read_text(encoding="utf-8")
    used |= set(re.findall(r"AML\.T\d{4}(?:\.\d{3})?", kb))
    assert used <= set(OFFICIAL), f"IDs not in the official snapshot: {sorted(used - set(OFFICIAL))}"


def test_retired_ids_are_gone():
    """AML.T0018.000 used to mean 'Poison ML Model'; in ATLAS v2026.11 it means 'Modify AI Model Weights'."""
    kb = (ROOT / "db" / "known_vulnerabilities.json").read_text(encoding="utf-8")
    assert "AML.T0018" not in kb
    assert not any("AML.T0018" in i for ids in am.ATTACK_TO_TECHNIQUES.values() for i in ids)


def test_model_update_attacks_map_to_model_update_poisoning():
    for a in ("gaussian_noise", "sign_flip", "alie", "mean_shift"):
        assert "AML.T0147.002" in am.ATTACK_TO_TECHNIQUES[a], a


def test_kb_loader_records_version_and_verification_date(tmp_path):
    import kb_loader
    import sqlite3
    conn = sqlite3.connect(str(tmp_path / "k.sqlite"))
    kb_loader.sync_kb(conn)
    meta = dict(conn.execute("select key, value from kb_meta").fetchall())
    assert meta["atlas_version"] == SNAP["atlas_version"] == am.ATLAS_VERSION
    assert meta["atlas_verified_on"] == SNAP["verified_on"]
