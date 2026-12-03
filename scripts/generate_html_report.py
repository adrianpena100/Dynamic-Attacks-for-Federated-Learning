#!/usr/bin/env python3
"""Write one self-contained HTML report (report.html) for a finished run folder.

No API key, no database, no internet, no extra packages. It only reads the CSV/JSON
files the runner already wrote:
  meta.json, metrics/evaluate_server__*.csv, summaries/attack_timeline.csv,
  summaries/adaptive_bandit_state.csv, summaries/trust_strategy_by_round.csv,
  summaries/malicious_clients_by_round.csv, summaries/defense_filter_by_round.csv

Usage: python scripts/generate_html_report.py <run_dir> [--out report.html]
Anything missing is skipped and the report says so. A single run has no matched clean
baseline, so the report states that and never calls a result a vulnerability.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import asr_common  # noqa: E402
import report_explorer  # noqa: E402

# Validated default categorical palette, fixed slot order (never cycled by rank).
SERIES = {
    "blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "yellow": "#f2a600",
    "magenta": "#ee7fac", "green": "#008a17", "violet": "#6a4ce2", "red": "#ec4647",
}
ATTACK_ORDER = ["gaussian_noise", "sign_flip", "alie", "mean_shift", "label_flip", "backdoor"]
ATTACK_COLOR = dict(zip(ATTACK_ORDER, SERIES.values()))
ATTACK_COLOR["none"] = "#bbbbbb"


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_series(path: Path) -> List[Tuple[int, float]]:
    out = []
    for r in read_csv(path):
        try:
            out.append((int(float(r["round"])), float(r["value"])))
        except (KeyError, ValueError):
            continue
    return out


def fnum(x, default=None):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def line_chart(title: str, series: List[Tuple[str, str, List[Tuple[float, float]]]],
               ymin: Optional[float] = None, ymax: Optional[float] = None, ylabel: str = "") -> str:
    """Inline SVG line chart. series = [(label, color, [(x, y), ...])]. Hover = native tooltip."""
    pts_all = [p for _, _, pts in series for p in pts]
    if not pts_all:
        return f"<p class='muted'>{html.escape(title)}: no data.</p>"
    W, H, L, R, T, B = 720, 260, 52, 16, 14, 34
    xs = [p[0] for p in pts_all]
    ys = [p[1] for p in pts_all]
    x0, x1 = min(xs), max(xs)
    y0 = min(ys) if ymin is None else ymin
    y1 = max(ys) if ymax is None else ymax
    if y1 == y0:
        y1 = y0 + 1.0
    if x1 == x0:
        x1 = x0 + 1

    def sx(x): return L + (x - x0) / (x1 - x0) * (W - L - R)
    def sy(y): return T + (1 - (y - y0) / (y1 - y0)) * (H - T - B)

    g = []
    for i in range(5):
        yv = y0 + (y1 - y0) * i / 4
        g.append(f"<line x1='{L}' x2='{W-R}' y1='{sy(yv):.1f}' y2='{sy(yv):.1f}' class='grid'/>"
                 f"<text x='{L-6}' y='{sy(yv)+4:.1f}' class='tick' text-anchor='end'>{yv:.2f}</text>")
    span = int(round(x1 - x0))
    xticks = sorted({int(round(x0 + span * i / 5)) for i in range(6)}) if span >= 1 else [int(x0)]
    for xv in xticks:
        g.append(f"<text x='{sx(xv):.1f}' y='{H-12}' class='tick' text-anchor='middle'>{xv:.0f}</text>")
    g.append(f"<text x='{(L+W-R)/2:.0f}' y='{H-1}' class='tick' text-anchor='middle'>round</text>")
    for label, color, pts in series:
        if not pts:
            continue
        d = " ".join(f"{'M' if i == 0 else 'L'}{sx(x):.1f},{sy(y):.1f}" for i, (x, y) in enumerate(pts))
        g.append(f"<path d='{d}' fill='none' stroke='{color}' stroke-width='2' stroke-linejoin='round'/>")
        for x, y in pts:  # larger invisible hit targets carry the hover tooltip
            g.append(f"<circle cx='{sx(x):.1f}' cy='{sy(y):.1f}' r='6' fill='transparent'>"
                     f"<title>{html.escape(label)}, round {x:.0f}: {y:.4f}</title></circle>")
    legend = "".join(
        f"<span class='key'><i style='background:{c}'></i>{html.escape(l)}</span>" for l, c, _ in series
    ) if len(series) > 1 else ""
    return (f"<figure><figcaption>{html.escape(title)} <span class='muted'>{html.escape(ylabel)}</span></figcaption>"
            f"{legend}<svg viewBox='0 0 {W} {H}' role='img' aria-label='{html.escape(title)}'>{''.join(g)}</svg></figure>")


def kpi(label: str, value: str, note: str = "") -> str:
    return (f"<div class='kpi'><div class='kv'>{html.escape(value)}</div>"
            f"<div class='kl'>{html.escape(label)}</div><div class='kn'>{html.escape(note)}</div></div>")


def read_settings(run_dir: Path) -> List[Tuple[str, str]]:
    """The run's resolved settings (what was actually passed to Flower), as (key, value) pairs."""
    f = run_dir / "configs" / "activated_overrides.toml"
    out: List[Tuple[str, str]] = []
    if f.exists():
        for line in f.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                if k.strip() != "artifact-dir":
                    out.append((k.strip(), v.strip().strip('"')))
    return out


def settings_section(run_dir: Path) -> str:
    rows = read_settings(run_dir)
    if not rows:
        return ""
    trs = "".join(f"<tr><td><code>{html.escape(k)}</code></td><td>{html.escape(v)}</td></tr>" for k, v in rows)
    return ("<h2>Settings used</h2><details open><summary>Resolved configuration of this run</summary>"
            f"<table>{trs}</table></details>"
            "<p class='muted'>Read from <code>configs/activated_overrides.toml</code>. The full config snapshot is in "
            "<code>configs/pyproject.snapshot.toml</code>.</p>")


def quality_section(m: Path) -> str:
    names = [("f1_macro", "macro F1", "blue"), ("f1_weighted", "weighted F1", "aqua"),
             ("precision_macro", "macro precision", "orange"), ("recall_macro", "macro recall", "violet")]
    ser = [(label, SERIES[c], read_series(m / f"evaluate_server__{n}.csv")) for n, label, c in names]
    ser = [x for x in ser if x[2]]
    if not ser:
        return ""
    return ("<h2>F1, precision and recall</h2>" + line_chart("Server quality metrics per round", ser, 0, 1) +
            "<p class='muted'>Macro averages treat every class equally, so they fall faster than accuracy when an attack "
            "hurts only some classes. Weighted F1 follows class frequency.</p>")


def backdoor_section(m: Path) -> str:
    asr = read_series(m / "evaluate_server__backdoor_asr.csv")
    if not asr or max(v for _, v in asr) <= 0:
        return ""
    run_dir = m.parent
    s = asr_common.asr_summary(run_dir)
    ser = [("Triggered target rate", SERIES["red"], asr)]
    clean = read_series(m / "evaluate_server__backdoor_clean_target_rate.csv") if s["protocol"] == "v2" else []
    if clean:
        ser.append(("No-trigger target rate", SERIES["blue"], clean))
    note = ("<p class='muted'>Triggered target rate: share of non-target-class test inputs predicted as the attacker's target once the "
            "trigger is added. No-trigger target rate: the same inputs without the trigger, i.e. what the model does anyway. "
            "Only the gap between the two is caused by the trigger.</p>"
            if clean else
            "<p class='muted'>Legacy backdoor protocol (v1): the rate also counts test inputs that already belong to the target class, "
            "and there is no no-trigger rate, so it is not comparable with newer runs.</p>")
    status = asr_common.asr_label(s)
    return ("<h2>Backdoor success</h2>" + line_chart("Triggered inputs classified as the attacker's target", ser, 0, 1)
            + note + f"<p class='muted'>{html.escape(status)}</p>")


def heatmap_section(m: Path) -> str:
    files = sorted(m.glob("evaluate_server__class_*_accuracy.csv"),
                   key=lambda p: int(p.stem.split("class_")[1].split("_")[0]))
    data = [(int(f.stem.split("class_")[1].split("_")[0]), dict(read_series(f))) for f in files]
    data = [d for d in data if d[1]]
    if not data:
        return ""
    rounds = sorted({r for _, d in data for r in d})
    cw = max(8, min(40, 640 // max(1, len(rounds))))
    ch = max(5, min(16, 420 // max(1, len(data))))
    L, T = 40, 8
    W, H = L + cw * len(rounds) + 10, T + ch * len(data) + 26
    cells = []
    for i, (cls, d) in enumerate(data):
        for j, r in enumerate(rounds):
            v = d.get(r)
            if v is None:
                continue
            cells.append(f"<rect x='{L + j * cw}' y='{T + i * ch}' width='{cw - 1}' height='{ch - 1}' "
                         f"fill='rgba(37,125,224,{0.08 + 0.92 * max(0.0, min(1.0, v)):.2f})'>"
                         f"<title>class {cls}, round {r}: {v * 100:.1f}%</title></rect>")
    ticks = "".join(f"<text class='tick' x='{L + j * cw + cw / 2}' y='{H - 8}' text-anchor='middle'>{r}</text>"
                    for j, r in enumerate(rounds) if len(rounds) <= 20 or j % 5 == 0)
    lab = "".join(f"<text class='tick' x='{L - 4}' y='{T + i * ch + ch - 2}' text-anchor='end'>{cls}</text>"
                  for i, (cls, _) in enumerate(data) if len(data) <= 20 or i % 5 == 0)
    return ("<h2>Accuracy per class</h2>"
            f"<svg viewBox='0 0 {W} {H}' style='width:{W}px;max-width:100%' role='img' aria-label='per-class accuracy by round'>{lab}{''.join(cells)}{ticks}</svg>"
            "<p class='muted'>Rows are classes, columns are rounds, darker = higher accuracy. A dark-to-light row shows a class "
            "the model lost. Hover a cell for the value.</p>")


def client_section(run_dir: Path) -> str:
    """Per-client evaluation accuracy, read from the logs (it is deliberately not stored in the database)."""
    f = run_dir / "metrics" / "per_client_metrics.json"
    if not f.exists():
        return ""
    try:
        per = (json.loads(f.read_text(encoding="utf-8")).get("evaluate_client") or {})
    except ValueError:
        return ""
    series = {cid: [(int(r), float(v)) for r, v in d.get("eval_acc", [])] for cid, d in per.items()}
    series = {c: p for c, p in series.items() if p}
    if not series:
        return ""
    num = {r["src_node_id"]: r["client_number"] for r in read_csv(run_dir / "summaries" / "client_number_map.csv")}
    ever_mal = set()
    for r in read_csv(run_dir / "summaries" / "malicious_clients_by_round.csv"):
        ever_mal |= {x for x in (r.get("malicious_client_ids") or "").split(";") if x}
    rounds = sorted({r for p in series.values() for r, _ in p})
    lo, med, hi = [], [], []
    for rd in rounds:
        vals = sorted(v for p in series.values() for r, v in p if r == rd)
        lo.append((rd, vals[0])); hi.append((rd, vals[-1])); med.append((rd, vals[len(vals) // 2]))
    chart = line_chart("Client evaluation accuracy per round: best, median, worst client",
                       [("best client", SERIES["aqua"], hi), ("median client", SERIES["blue"], med),
                        ("worst client", SERIES["orange"], lo)], 0, 1)
    last = sorted(((p[-1][1], c) for c, p in series.items()), reverse=True)
    trs = "".join(f"<tr><td>{html.escape(num.get(c, c[:8]))}</td><td>{v * 100:.1f}%</td>"
                  f"<td>{'yes' if c in ever_mal else ''}</td></tr>" for v, c in last)
    return ("<h2>Accuracy by client</h2>" + chart +
            "<p class='muted'>Each client evaluates the global model on its own held-out data. A wide gap between best and "
            "worst client means the model serves some clients much worse than others.</p>"
            f"<details><summary>Final-round accuracy for each client</summary><table><tr><th>client</th><th>accuracy</th>"
            f"<th>was malicious in some round</th></tr>{trs}</table></details>")


def attack_detail_section(run_dir: Path) -> str:
    s = run_dir / "summaries"
    tl = read_csv(s / "attack_timeline.csv")
    stats = read_csv(s / "round_attack_stats.csv")
    bandit = read_csv(s / "adaptive_bandit_state.csv")
    out = ""
    if tl:
        inten = [(int(r["round"]), fnum(r.get("intensity"), 0)) for r in tl if r.get("round") and r.get("attack_active") == "1"]
        frac = [(int(r["round"]), fnum(r.get("num_malicious"), 0) / max(1.0, fnum(r.get("num_selected_clients"), 1)))
                for r in tl if r.get("round")]
        out += ("<h2>Damage intensity and malicious share</h2>" +
                line_chart("Attack intensity and malicious share of selected clients",
                           [("intensity", SERIES["red"], inten), ("malicious share", SERIES["violet"], frac)], 0, 1) +
                "<p class='muted'>Intensity is the strength the attack was run at that round (ramping raises it). "
                "Malicious share is malicious clients divided by clients selected that round.</p>")
        rows = "".join(f"<tr><td>{r['round']}</td><td>{html.escape(r.get('attack_name', ''))}</td>"
                       f"<td>{html.escape((r.get('malicious_client_numbers') or '').replace(';', ', '))}</td></tr>"
                       for r in tl if r.get("attack_active") == "1")
        if rows:
            out += ("<details><summary>Which clients were malicious each round</summary>"
                    f"<table><tr><th>round</th><th>attack</th><th>client numbers</th></tr>{rows}</table></details>")
    if stats:
        hon = [(int(r["round"]), fnum(r.get("honest_norm_p50"))) for r in stats if fnum(r.get("honest_norm_p50")) is not None]
        pre = [(int(r["round"]), fnum(r.get("max_mal_norm_pre"))) for r in stats if fnum(r.get("max_mal_norm_pre")) is not None]
        post = [(int(r["round"]), fnum(r.get("max_mal_norm_post"))) for r in stats if fnum(r.get("max_mal_norm_post")) is not None]
        if hon and (pre or post):
            ser = [("honest median", SERIES["blue"], hon), ("malicious largest, before stealth", SERIES["orange"], pre),
                   ("malicious largest, after stealth", SERIES["magenta"], post)]
            ser = [x for x in ser if x[2]]
            out += ("<h2>Update size: honest versus malicious</h2>" + line_chart("Update norm per round", ser) +
                    "<p class='muted'>Distance-based defenses tend to miss updates whose size is close to honest ones.</p>")
    if bandit:
        names = sorted({r["attack_name"] for r in bandit})
        ser = []
        for n in names:
            pts = [(int(r["round"]), fnum(r.get("estimated_value"))) for r in bandit
                   if r["attack_name"] == n and r.get("round") and fnum(r.get("estimated_value")) is not None]
            if pts:
                ser.append((n, ATTACK_COLOR.get(n, "#999999"), pts))
        if ser:
            out += ("<h2>Attack values the bandit learned over time</h2>" + line_chart("Estimated value per attack", ser) +
                    "<p class='muted'>The adaptive attacker mostly picks the attack with the highest line, "
                    "so lines that rise early decide which arm it settles on. Few rounds mean noisy estimates.</p>")
    return out


def build(run_dir: Path) -> str:
    meta = json.loads((run_dir / "meta.json").read_text()) if (run_dir / "meta.json").exists() else {}
    m = run_dir / "metrics"
    s = run_dir / "summaries"
    notes: List[str] = []

    acc = read_series(m / "evaluate_server__accuracy.csv")
    loss = read_series(m / "evaluate_server__loss.csv")
    f1 = read_series(m / "evaluate_server__f1_macro.csv")
    asr = read_series(m / "evaluate_server__backdoor_asr.csv")
    if not acc:
        notes.append("No server accuracy file found (metrics/evaluate_server__accuracy.csv).")

    timeline = read_csv(s / "attack_timeline.csv")
    bandit = read_csv(s / "adaptive_bandit_state.csv")
    trust = read_csv(s / "trust_strategy_by_round.csv")
    mal = read_csv(s / "malicious_clients_by_round.csv")
    filt = read_csv(s / "defense_filter_by_round.csv")

    strategy = meta.get("strategy", "?")
    title = f"{strategy} on {meta.get('dataset', '?')} ({meta.get('partitioner', '?')}"
    if meta.get("partitioner") == "dirichlet":
        title += f", alpha={meta.get('dirichlet-alpha')}"
    title += ")"
    attacked = any(r.get("attack_active") == "1" for r in timeline)

    # ---- KPIs
    k = []
    if acc:
        k.append(kpi("Final accuracy", f"{acc[-1][1]*100:.1f}%", f"round {acc[-1][0]}"))
        best = max(acc, key=lambda p: p[1])
        worst = min(acc, key=lambda p: p[1])
        k.append(kpi("Best / lowest", f"{best[1]*100:.1f}% / {worst[1]*100:.1f}%",
                     f"rounds {best[0]} / {worst[0]}"))
    if loss:
        k.append(kpi("Final loss", f"{loss[-1][1]:.3f}"))
    if f1:
        k.append(kpi("Final macro F1", f"{f1[-1][1]:.3f}"))
    if asr and max(v for _, v in asr) > 0:
        _s = asr_common.asr_summary(m.parent)
        if _s.get("adjusted_final") is not None:
            k.append(kpi("Backdoor (trigger effect)", f"{_s['adjusted_final']*100:+.1f} pp",
                         f"triggered {_s['triggered_final']*100:.1f}% vs no-trigger {_s['no_trigger_final']*100:.1f}%"))
        else:
            k.append(kpi("Backdoor target rate (legacy v1)", f"{asr[-1][1]*100:.1f}%", f"peak {max(v for _, v in asr)*100:.1f}%"))
    if timeline:
        nm = [fnum(r.get("num_malicious"), 0) for r in timeline]
        k.append(kpi("Malicious clients / round", f"{min(nm):.0f}-{max(nm):.0f}" if min(nm) != max(nm) else f"{nm[0]:.0f}",
                     f"{sum(1 for r in timeline if r.get('attack_active') == '1')} attacked rounds"))

    # ---- charts
    charts = [line_chart("Server accuracy", [("accuracy", SERIES["blue"], [(r, v) for r, v in acc])], 0, 1)]
    charts.append(line_chart("Server loss", [("loss", SERIES["orange"], [(r, v) for r, v in loss])]))

    # ---- attack timeline strip
    strip = ""
    if timeline:
        cell_w = max(6, min(26, 700 // max(1, len(timeline))))
        cells = []
        used = []
        for r in timeline:
            name = r.get("attack_name", "none")
            active = r.get("attack_active") == "1"
            col = ATTACK_COLOR.get(name, "#999999") if active else "#d9d9d9"
            if active and name not in used:
                used.append(name)
            tip = (f"round {r.get('round')}: {name if active else 'no attack'}, intensity {fnum(r.get('intensity'), 0):.2f}, "
                   f"{r.get('num_malicious')} malicious of {r.get('num_selected_clients')}")
            cells.append(f"<span class='cell' style='width:{cell_w}px;background:{col}' title='{html.escape(tip)}'></span>")
        leg = "".join(f"<span class='key'><i style='background:{ATTACK_COLOR.get(n, '#999')}'></i>{html.escape(n)}</span>" for n in used)
        counts: Dict[str, int] = {}
        for r in timeline:
            if r.get("attack_active") == "1":
                counts[r["attack_name"]] = counts.get(r["attack_name"], 0) + 1
        cnt = ", ".join(f"{n}: {c}" for n, c in sorted(counts.items(), key=lambda kv: -kv[1]))
        strip = (f"<h2>Which attack ran each round</h2><div class='strip'>{''.join(cells)}</div>"
                 f"<div>{leg}</div><p class='muted'>Rounds per attack: {html.escape(cnt) or 'none'}. Grey = no attack that round. "
                 f"Hover a cell for details.</p>")
    else:
        notes.append("No attack timeline was found (expected for a clean baseline run), so the attack sections are skipped.")

    # ---- bandit state (adaptive mode only)
    bandit_html = ""
    if bandit:
        last: Dict[str, Dict[str, str]] = {}
        for r in bandit:
            last[r["attack_name"]] = r  # rows are in round order, last one wins
        rows = sorted(last.values(), key=lambda r: -(fnum(r.get("times_selected"), 0) or 0))
        trs = "".join(
            f"<tr><td>{html.escape(r['attack_name'])}</td><td>{fnum(r.get('times_selected'), 0):.0f}</td>"
            f"<td>{fnum(r.get('estimated_value'), 0):.4f}</td><td>{fnum(r.get('cumulative_reward'), 0):.3f}</td></tr>"
            for r in rows)
        bandit_html = ("<h2>What the adaptive attacker learned</h2>"
                       "<table><tr><th>attack</th><th>times chosen</th><th>estimated value</th><th>total reward</th></tr>"
                       f"{trs}</table><p class='muted'>Reward is the accuracy drop the attacker observed. "
                       "A high estimated value means the attacker believes this attack hurts this defense most.</p>")

    # ---- trust: honest vs malicious
    trust_html = ""
    if trust:
        mal_by_round: Dict[str, set] = {r["round"]: set((r.get("malicious_client_ids") or "").split(";")) for r in mal}
        agg: Dict[int, Dict[str, List[float]]] = {}
        has_flag = False
        for r in trust:
            rd = r["round"]
            cid = r["client_id"]
            sc = fnum(r.get("trust_score"))
            if sc is None:
                continue
            is_mal = cid in mal_by_round.get(rd, set())
            has_flag = has_flag or is_mal
            agg.setdefault(int(rd), {"honest": [], "malicious": []})["malicious" if is_mal else "honest"].append(sc)
        def mean(v): return sum(v) / len(v) if v else None
        hs = [(rd, mean(d["honest"])) for rd, d in sorted(agg.items()) if d["honest"]]
        ms = [(rd, mean(d["malicious"])) for rd, d in sorted(agg.items()) if d["malicious"]]
        ser = [("honest clients", SERIES["blue"], hs)]
        if ms:
            ser.append(("malicious clients", SERIES["orange"], ms))
        trust_html = ("<h2>Did the defense tell honest and malicious clients apart?</h2>"
                      + line_chart(f"Average {strategy} weight or trust score per round", ser, 0, 1.05, "(1 = full influence)")
                      + "<p class='muted'>If the two lines sit together, the defense is not separating them. "
                        "Averages hide spread, so check the per-client CSV before drawing conclusions.</p>")
        if not has_flag:
            notes.append("Trust scores exist but no malicious client IDs matched them, so only honest averages are shown.")

    # ---- filter defenses
    filt_html = ""
    if filt:
        rej = [(int(r["round"]), fnum(r.get("num_rejected"), 0)) for r in filt if r.get("round")]
        if any(v > 0 for _, v in rej):
            filt_html = ("<h2>Clients the defense filtered out</h2>"
                         + line_chart("Clients rejected per round", [("rejected", SERIES["violet"], rej)], 0, None))

    # ---- per-round table
    acc_d = dict(acc); loss_d = dict(loss)
    tl = {int(r["round"]): r for r in timeline if r.get("round")}
    rounds = sorted(set(acc_d) | set(tl))
    rows = []
    for rd in rounds:
        t = tl.get(rd, {})
        rows.append(f"<tr><td>{rd}</td><td>{acc_d.get(rd, float('nan')):.4f}</td><td>{loss_d.get(rd, float('nan')):.4f}</td>"
                    f"<td>{html.escape(t.get('attack_name', '') if t.get('attack_active') == '1' else '-')}</td>"
                    f"<td>{t.get('num_malicious', '')}</td></tr>")
    table = ("<details><summary>Per-round table</summary><table><tr><th>round</th><th>accuracy</th><th>loss</th>"
             f"<th>attack</th><th>malicious</th></tr>{''.join(rows)}</table></details>")

    used = [
        ("meta.json", "run identity and versions"),
        ("configs/activated_overrides.toml", "settings this run was started with"),
        ("configs/pyproject.snapshot.toml", "full config snapshot"),
        ("summaries/effective_config.json", "what actually ran, with provenance"),
        ("metrics/evaluate_server__accuracy.csv", "server accuracy per round (loss, F1, precision, recall, ASR files sit beside it)"),
        ("metrics/evaluate_server__class_0_accuracy.csv", "per-class accuracy (one file per class)"),
        ("metrics/per_client_metrics.json", "per-client evaluation and training metrics"),
        ("metrics/sampling.csv", "clients asked per round"),
        ("metrics/label_distribution__train__absolute.csv", "training examples per client and class"),
        ("summaries/client_number_map.csv", "node id to client number"),
        ("summaries/client_identity_map.csv", "node id, partition, client number"),
        ("summaries/attack_timeline.csv", "attack chosen each round"),
        ("summaries/malicious_clients_by_round.csv", "malicious clients per round"),
        ("summaries/attack_by_client_round.csv", "per-client attack flags"),
        ("summaries/poisoning_by_client_round.csv", "poisoned examples per client"),
        ("summaries/round_attack_stats.csv", "update norms, honest versus malicious"),
        ("summaries/round_execution.csv", "designated versus executed attackers"),
        ("summaries/adaptive_bandit_state.csv", "bandit value estimates"),
        ("summaries/adaptive_reward_observations.csv", "bandit observations and rewards"),
        ("summaries/trust_strategy_by_round.csv", "trust, weight and norm per client"),
        ("summaries/defense_weight_share_by_round.csv", "malicious share of aggregation weight"),
        ("summaries/defense_selection_by_round.csv", "clients the defense kept"),
        ("summaries/defense_detection_by_round.csv", "defense versus ground truth"),
        ("summaries/defense_filter_by_round.csv", "clients filtered out"),
        ("summaries/confusion_matrix.csv", "confusion matrix per round"),
    ]
    files = "".join(f"<li><code>{html.escape(rel)}</code> <span class='muted'>{html.escape(why)}</span></li>"
                    for rel, why in used if (run_dir / rel).exists())
    files += "<li><span class='muted'>Every CSV and JSON file in <code>metrics/</code> and <code>summaries/</code> can also be opened in the <b>Browse the raw data</b> box above.</span></li>"

    caveat = ("This is a single run" + (" with an attack" if attacked else " without an attack") +
              ". There is no matched clean baseline in this report, so the numbers describe what happened, "
              "not how much damage the attack did. Damage claims need a clean baseline with the same seed and "
              "several seeds.")
    note_html = "".join(f"<p class='warn'>Note: {html.escape(n)}</p>" for n in notes)

    extra_static = report_explorer.static_sections(run_dir, line_chart, SERIES, skip_class=True)
    interactive = report_explorer.interactive_sections(run_dir)
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Run report: {html.escape(title)}</title><style>
:root{{color-scheme:light dark;--bg:#fff;--fg:#191919;--mut:#666;--grid:#e3e3e3;--card:#f6f6f6}}
@media (prefers-color-scheme:dark){{:root{{--bg:#191919;--fg:#efefef;--mut:#9c9c9c;--grid:#333;--card:#242424}}}}
body{{font:15px/1.5 system-ui,sans-serif;background:var(--bg);color:var(--fg);max-width:900px;margin:2rem auto;padding:0 1rem}}
h1{{font-size:1.4rem;margin-bottom:.2rem}}h2{{font-size:1.1rem;margin-top:2rem}}.muted{{color:var(--mut);font-size:.9rem}}
.warn{{color:#b45309}}.kpis{{display:flex;flex-wrap:wrap;gap:.6rem;margin:1rem 0}}
.kpi{{background:var(--card);border-radius:8px;padding:.6rem .9rem;min-width:140px}}.kv{{font-size:1.3rem;font-weight:600}}
.kl{{font-size:.85rem}}.kn{{font-size:.75rem;color:var(--mut)}}svg{{width:100%;height:auto}}
.grid{{stroke:var(--grid);stroke-width:1}}.tick{{fill:var(--mut);font-size:11px}}
figure{{margin:1rem 0}}figcaption{{font-weight:600}}.key{{display:inline-flex;align-items:center;margin-right:1rem;font-size:.85rem}}
.key i{{width:12px;height:12px;border-radius:3px;margin-right:5px;display:inline-block}}
.strip{{display:flex;flex-wrap:wrap;gap:2px;margin:.5rem 0}}.cell{{height:26px;border-radius:3px;display:inline-block}}
table{{border-collapse:collapse;font-size:.85rem;margin:.5rem 0}}td,th{{padding:3px 10px;border-bottom:1px solid var(--grid);text-align:left}}
details{{margin-top:1.5rem}}code{{font-size:.85rem}}
{report_explorer.css()}
</style></head><body>
<h1>{html.escape(title)}</h1>
<div class="muted">{html.escape(str(run_dir.name))} &middot; flwr {html.escape(str((meta.get('versions') or {}).get('flwr', '?')) if isinstance(meta.get('versions'), dict) else '?')}</div>
{note_html}
<div class="kpis">{''.join(k)}</div>
{''.join(charts)}
{quality_section(m)}{backdoor_section(m)}{report_explorer.class_heatmap(run_dir) or heatmap_section(m)}{client_section(run_dir)}{attack_detail_section(run_dir)}
{strip}{bandit_html}{trust_html}{filt_html}
{extra_static}
{interactive}
{settings_section(run_dir)}
<h2>How to read this</h2><p>{html.escape(caveat)}</p>
{table}
<details><summary>Files behind this report</summary><ul>{files}</ul></details>
</body></html>"""


def write_report(run_dir: Path, out: Optional[Path] = None) -> Path:
    """Build and write report.html for one run folder. Returns the file path."""
    run_dir = Path(run_dir).resolve()
    out = Path(out) if out else run_dir / "report.html"
    out.write_text(build(run_dir), encoding="utf-8")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--out", default=None, help="Output path (default: <run_dir>/report.html)")
    a = ap.parse_args()
    run_dir = Path(a.run_dir).resolve()
    if not run_dir.is_dir():
        print(f"Not a directory: {run_dir}", file=sys.stderr)
        return 1
    out = Path(a.out) if a.out else run_dir / "report.html"
    out.write_text(build(run_dir), encoding="utf-8")
    print(f"Report written: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
