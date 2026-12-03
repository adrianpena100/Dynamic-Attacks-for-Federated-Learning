"""Write index.html for a finished experiment: one page that summarizes every run.

Self-contained (stdlib only, no JS, no network). Reads the rows that run_experiment.py collected plus each
run's evaluate_server__accuracy.csv. Damage is always measured against the matched clean baseline
(same data, model, defense, seed). Mean and sample standard deviation across seeds are shown when a
cell has 2+ seeds. Nothing here is a significance test.
"""

from __future__ import annotations

import csv
import html
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
import asr_common  # noqa: E402
import experiment_analysis  # noqa: E402


def final_accuracy(run_dir: Path) -> Optional[float]:
    f = run_dir / "metrics" / "evaluate_server__accuracy.csv"
    if not f.exists():
        return None
    last = None
    with f.open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            try:
                last = float(r["value"])
            except (KeyError, ValueError):
                pass
    return last


def peak_asr(run_dir: Path) -> Optional[float]:
    """Peak triggered target rate over rounds 1..N (legacy value, kept for the matrix). See asr_common for the full definition."""
    s = asr_common.asr_summary(run_dir)
    return s.get("triggered_peak") if s["status"] == "ok" else None


def _mean_sd(v: List[float]):
    n = len(v)
    m = sum(v) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / (n - 1)) if n >= 2 else None
    return m, sd, n


_STATUS_LABEL = {
    "known_weakness_reproduced": ("Known weakness reproduced", "#c0392b"),
    "unexpected_robust": ("More robust than literature suggests", "#008a17"),
    "known_robust_confirmed": ("Robust, as literature suggests", "#008a17"),
    "unexpected_weakness": ("Candidate weakness (literature says robust)", "#f47230"),
    "untested_pair_damaging": ("Candidate weakness (pair not in literature base)", "#f47230"),
    "no_effect_observed": ("No effect observed", "#666"),
    "no_kb_coverage": ("Not in knowledge base", "#666"),
    "no_baseline": ("No clean baseline, damage unknown", "#666"),
}


def _findings_section(root: Path) -> str:
    f = root / "findings.json"
    if not f.exists():
        return ""
    try:
        data = json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "<p class='bad'>findings.json could not be read.</p>"
    items = data.get("findings", [])
    if not items:
        return ""
    kb = data.get("knowledge_base", {})
    e = html.escape
    cards = []
    for x in items:
        label, color = _STATUS_LABEL.get(x["status"], (x["status"], "#666"))
        drop = x.get("mean_drop_pp")
        drop_s = "n/a" if drop is None else f"{drop:.1f} pp" + (f" &plusmn; {x['sd_drop_pp']:.1f}" if x.get("sd_drop_pp") is not None else "")
        atlas = ", ".join(f"{e(a['id'])} {e(a['name'])}" for a in x.get("atlas", [])) or "none"
        vulns = "".join(
            f"<li>{e(v['id'])}: {e(v['attack'])} vs {e(v['defense'])} "
            f"({'reported effective' if v.get('effective') else 'reported robust'}"
            f"{', first shown in ' + e(str(v['first_demonstrated'])) if v.get('first_demonstrated') else ''})</li>"
            for v in x.get("kb_vulns", [])) or "<li>no matching entry</li>"
        papers = "; ".join(f"{e(str(p.get('title', p.get('key'))))} ({e(str(p.get('year', '')))})" for p in x.get("papers", [])[:4]) or "none"
        nd = ", ".join(f"{e(n['id'])} {e(str(n['dimension']))} (found in {n['papers_found']} of {n['papers_searched']} papers)"
                       for n in x.get("novel_dimensions", [])) or "none"
        prim = ", ".join(f"{e(k)} x{v}" for k, v in (x.get("attack_primitives") or {}).items()) or "none logged"
        if x.get("prior_runs"):
            prior = (f"{x['prior_runs']} comparable earlier result(s) in your database, mean drop "
                     f"{x['prior_mean_drop_pp']:.1f} pp (this run: {drop_s}).")
        else:
            prior = "No comparable earlier result in your database."
        rel = x.get("related_other_settings") or []
        if rel:
            prior += " Other settings: " + "; ".join(
                f"{e(str(r.get('experiment')))} {r.get('drop_pp', 0):.1f} pp" for r in rel[:3] if r.get("drop_pp") is not None) + "."
        cav = "".join(f"<li>{e(c)}</li>" for c in x.get("caveats", []))
        f1 = x.get("mean_f1_macro_drop_pp")
        cards.append(
            f"<div class='card' style='border-left:4px solid {color}'>"
            f"<b>{e(x['strategy'])} &middot; {e(x['scenario'])}</b> "
            f"<span class='tag' style='color:{color}'>{e(label)}</span>"
            f"<div>Accuracy drop {drop_s}{'' if f1 is None else f' &middot; macro-F1 drop {f1:.1f} pp'} "
            f"&middot; {x.get('n_seeds', 0)} seed(s)</div>"
            f"<div class='muted'>{e(x.get('status_text', ''))} {e(x.get('status_reason', ''))}</div>"
            f"<details><summary>Evidence and context</summary>"
            f"<p><b>Attacks actually used:</b> {prim}</p>"
            f"<p><b>ATLAS techniques (tentative mapping):</b> {atlas}</p>"
            f"<p><b>Literature entries:</b></p><ul>{vulns}</ul>"
            f"<p><b>Related papers:</b> {papers}</p>"
            f"<p><b>Attack-design dimensions exercised:</b> {nd}</p>"
            f"<p><b>Your database:</b> {prior}</p>"
            f"<p><b>Caveats:</b></p><ul>{cav}</ul></details></div>")
    prov = (f"Knowledge base v{e(str(kb.get('version', '?')))} (updated {e(str(kb.get('last_updated', '?')))}, "
            f"{e(str(kb.get('sources_count', '?')))} sources). ATLAS technique names and tactics were checked against "
            f"the official ATLAS v{e(str(kb.get('atlas_version', '?')))} data on {e(str(kb.get('atlas_verified_on', '?')))}. "
            "Which technique an attack maps to is a tentative judgement, not an official classification.")
    return ("<h2>What is vulnerable, and how it compares with the literature</h2>" + "".join(cards) +
            f"<p class='muted'>{prov} Statuses describe this experiment only. Nothing here is a confirmed new "
            "vulnerability: that needs 3+ seeds, an IID control, longer runs, and a literature check.</p>")


def build_index(name: str, root: Path, rows: List[Dict[str, Any]], planned: int) -> str:
    base_acc: Dict[str, float] = {}
    for r in rows:
        if r["kind"] == "baseline" and r["status"] == "ok":
            a = final_accuracy(root / r["folder"])
            if a is not None:
                base_acc[r["combo_key"]] = a

    for r in rows:
        r["acc"] = final_accuracy(root / r["folder"]) if r["status"] == "ok" else None
        r["asr"] = peak_asr(root / r["folder"]) if r["status"] == "ok" else None
        r["asr_info"] = asr_common.asr_summary(root / r["folder"]) if r["status"] == "ok" else None
        r["base"] = base_acc.get(r["combo_key"]) if r["kind"] == "attacked" else None
        r["drop_pp"] = (r["base"] - r["acc"]) * 100 if r["base"] is not None and r["acc"] is not None else None

    # defense x attack matrix of paired damage (percentage points)
    cells: Dict[tuple, List[float]] = {}
    for r in rows:
        if r["kind"] == "attacked" and r["drop_pp"] is not None:
            cells.setdefault((r["strategy"], r["attack"]), []).append(r["drop_pp"])
    strategies = sorted({k[0] for k in cells})
    attacks = sorted({k[1] for k in cells})
    peak = max((abs(_mean_sd(v)[0]) for v in cells.values()), default=1.0) or 1.0

    def cell(s: str, a: str) -> str:
        v = cells.get((s, a))
        if not v:
            return "<td class='na'>-</td>"
        m, sd, n = _mean_sd(v)
        shade = min(1.0, max(0.0, m / peak))
        txt = "#fff" if shade > 0.55 else "var(--fg)"
        label = f"{m:.1f}" + (f" &plusmn; {sd:.1f}" if sd is not None else "")
        tip = f"{n} seed(s): " + ", ".join(f"{x:.1f}" for x in v)
        return (f"<td style='background:rgba(37,125,224,{0.12 + 0.78 * shade:.2f});color:{txt}' "
                f"title='{html.escape(tip)}'>{label}<div class='n'>n={n}</div></td>")

    matrix = ""
    if cells:
        head = "".join(f"<th>{html.escape(a)}</th>" for a in attacks)
        body = "".join(f"<tr><th>{html.escape(s)}</th>{''.join(cell(s, a) for a in attacks)}</tr>" for s in strategies)
        matrix = ("<h2>Accuracy lost to each attack (percentage points)</h2>"
                  f"<table class='matrix'><tr><th>defense</th>{head}</tr>{body}</table>"
                  "<p class='muted'>Each value is clean-baseline accuracy minus attacked accuracy at the final round, "
                  "paired by seed. Larger = more damage. &plusmn; is the sample standard deviation across seeds "
                  "(shown only with 2+ seeds). Candidate weaknesses only: confirming one needs 3+ seeds, "
                  "an IID control, and comparison with the literature.</p>")

    trs = []
    for r in rows:
        link = (f"<a href='{html.escape(r['folder'])}/report.html'>report</a>"
                if r["status"] == "ok" and (root / r["folder"] / "report.html").exists() else "")
        acc = f"{r['acc']*100:.1f}%" if r["acc"] is not None else "-"
        base = f"{r['base']*100:.1f}%" if r["base"] is not None else "-"
        drop = f"{r['drop_pp']:.1f}" if r["drop_pp"] is not None else "-"
        _ai = r.get("asr_info")
        asr = (f"<span title='{html.escape(asr_common.asr_label(_ai))}'>{r['asr']*100:.0f}%"
               + ("" if _ai["no_trigger_final"] is not None else " (v1)") + "</span>") if (r["asr"] and _ai) else ""
        st = r["status"] if r["status"] == "ok" else f"<b class='bad'>{html.escape(r['status'])}</b>"
        trs.append(f"<tr><td>{html.escape(r['strategy'])}</td><td>{html.escape(r['attack'])}</td><td>{r['seed']}</td>"
                   f"<td>{acc}</td><td>{base}</td><td>{drop}</td><td>{asr}</td><td>{st}</td><td>{link}</td></tr>")

    failed = [r for r in rows if r["status"] != "ok"]
    warn = (f"<p class='bad'>{len(failed)} run(s) failed or are missing. Totals below only include finished runs.</p>"
            if failed or len(rows) < planned else "")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Experiment: {html.escape(name)}</title><style>
:root{{color-scheme:light dark;--bg:#fff;--fg:#191919;--mut:#666;--grid:#e3e3e3}}
@media (prefers-color-scheme:dark){{:root{{--bg:#191919;--fg:#efefef;--mut:#9c9c9c;--grid:#333}}}}
body{{font:15px/1.5 system-ui,sans-serif;background:var(--bg);color:var(--fg);max-width:980px;margin:2rem auto;padding:0 1rem}}
h1{{font-size:1.4rem}}h2{{font-size:1.1rem;margin-top:2rem}}.muted{{color:var(--mut);font-size:.9rem}}.bad{{color:#c0392b}}
table{{border-collapse:collapse;font-size:.85rem;margin:.5rem 0}}td,th{{padding:4px 10px;border-bottom:1px solid var(--grid);text-align:left}}
.card{{padding:.6rem .9rem;margin:.6rem 0;background:rgba(127,127,127,.08);border-radius:4px}}.tag{{font-weight:600;margin-left:.5rem}}details{{margin-top:.4rem}}summary{{cursor:pointer;color:var(--mut)}}.matrix td{{text-align:center;min-width:90px}}.na{{color:var(--mut)}}.n{{font-size:.7rem;opacity:.8}}a{{color:#257de0}}
</style></head><body>
<h1>Experiment: {html.escape(name)}</h1>
<div class="muted">{len(rows)} of {planned} planned runs recorded &middot; folder: <code>{html.escape(root.name)}</code></div>
{warn}{_findings_section(root)}{matrix}
<h2>All runs</h2>
<table><tr><th>defense</th><th>attack</th><th>seed</th><th>final accuracy</th><th>clean baseline</th><th>drop (pp)</th><th>peak triggered target rate</th><th>status</th><th></th></tr>
{''.join(trs)}</table>
<p class="muted">Peak backdoor = share of triggered test inputs classified as the attacker's target class. Clean runs show the natural
rate (about 1 in the number of classes), so compare an attacked run against that, not against zero.</p>
{experiment_analysis.analysis_section(root, rows)}
<p class="muted">Settings used are saved next to this page as <code>experiment.toml</code>, and each run folder keeps its own config snapshot.</p>
</body></html>"""
