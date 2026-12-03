#!/usr/bin/env python3
"""Extra report.html sections: value heatmaps, per-client explorer, class/confusion explorer, data browser.

Used by generate_html_report.py. Reads only files already written in the run folder, needs no network
and no extra packages. The interactive parts use a little inline JavaScript (no libraries). Anything
missing is skipped, never invented.
"""

from __future__ import annotations

import csv
import html
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

MAX_ROWS_PER_TABLE = 1500         # rows embedded per CSV in the data browser
MAX_CELL_CHARS = 300
BROWSER_BUDGET = 1_200_000        # characters of embedded table data per report
MAX_JSON_CHARS = 300_000
MAX_TEXT_CHARS = 60_000


def _csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    try:
        with path.open(newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    except (OSError, csv.Error):
        return []


def _f(x) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if v == v else None


def _series(path: Path) -> Dict[int, float]:
    out = {}
    for r in _csv(path):
        rd, v = _f(r.get("round")), _f(r.get("value"))
        if rd is not None and v is not None:
            out[int(rd)] = v
    return out


def _numeric_sort(keys):
    return sorted(keys, key=lambda k: (0, int(k)) if str(k).isdigit() else (1, str(k)))


# ---------------------------------------------------------------- generic value heatmap (static SVG)
def value_heatmap(title: str, matrix: Dict[str, Dict[int, float]], *, vmin: float = 0.0, vmax: float = 1.0,
                  fmt: str = "{:.2f}", marked: Optional[set] = None, row_prefix: str = "", note: str = "",
                  color: str = "37,125,224", col_label: str = "round") -> str:
    """Rows x rounds grid. Cells show the number when there is room; otherwise the full table is offered.
    `marked` = {(row, round)} cells outlined in red (malicious that round)."""
    rows = [r for r in matrix if matrix[r]]
    if not rows:
        return ""
    rows = _numeric_sort(rows)
    cols = sorted({c for r in rows for c in matrix[r]})
    # Cells are always big enough to print the number. Large grids (many clients or classes) scroll instead of shrinking.
    cw = max(36, min(64, 660 // max(1, len(cols))))
    ch = max(18, min(28, 460 // max(1, len(rows))))
    show = True
    L, T = 56, 22
    W, H = L + cw * len(cols) + 10, T + ch * len(rows) + 26
    span = (vmax - vmin) or 1.0
    cells = []
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            v = matrix[r].get(c)
            if v is None:
                continue
            t = max(0.0, min(1.0, (v - vmin) / span))
            stroke = " stroke='#ec4647' stroke-width='2'" if marked and (r, c) in marked else ""
            tip = f"{row_prefix}{r}, {col_label} {c}: {fmt.format(v)}" + (" (malicious this round)" if stroke else "")
            cells.append(f"<rect x='{L + j * cw}' y='{T + i * ch}' width='{cw - 1}' height='{ch - 1}' "
                         f"fill='rgba({color},{0.08 + 0.92 * t:.2f})'{stroke}><title>{html.escape(tip)}</title></rect>")
            if show:
                fill = "#fff" if t > 0.55 else "var(--fg)"
                cells.append(f"<text x='{L + j * cw + (cw - 1) / 2:.1f}' y='{T + i * ch + (ch - 1) / 2 + 4:.1f}' "
                             f"text-anchor='middle' style='font-size:{10 if cw < 44 else 11}px;fill:{fill};pointer-events:none'>"
                             f"{html.escape(fmt.format(v))}</text>")
    xt = "".join(f"<text class='tick' x='{L + j * cw + cw / 2}' y='{H - 8}' text-anchor='middle'>{c}</text>"
                 f"<text class='tick' x='{L + j * cw + cw / 2}' y='14' text-anchor='middle'>{c}</text>"
                 for j, c in enumerate(cols) if len(cols) <= 30 or j % 5 == 0)
    yt = "".join(f"<text class='tick' x='{L - 4}' y='{T + i * ch + ch - 3}' text-anchor='end'>{html.escape(row_prefix + r)}</text>"
                 for i, r in enumerate(rows))
    scroll = len(rows) > 24 or W > 760
    out = (f"<h2>{html.escape(title)}</h2>"
           + ("<div class='hscroll'>" if scroll else "")
           + f"<svg viewBox='0 0 {W} {H}' style='width:{W}px;{'' if scroll else 'max-width:100%'}' role='img' "
             f"aria-label='{html.escape(title)}'>{yt}{''.join(cells)}{xt}</svg>"
           + ("</div><p class='muted'>Scroll inside the box to see every row" + (" and column" if W > 760 else "") + ".</p>" if scroll else ""))
    if note:
        out += f"<p class='muted'>{note}</p>"
    if len(cols) > 40:
        head = "".join(f"<th>{c}</th>" for c in cols)
        body = "".join(f"<tr><td>{html.escape(row_prefix + r)}</td>" +
                       "".join(f"<td>{fmt.format(matrix[r][c]) if c in matrix[r] else ''}</td>" for c in cols) + "</tr>"
                       for r in rows)
        out += (f"<details><summary>Same grid as a table with every value</summary><div class='scroll'><table>"
                f"<tr><th></th>{head}</tr>{body}</table></div></details>")
    return out


def _maps(run_dir: Path):
    s = run_dir / "summaries"
    node_to_num = {r["src_node_id"]: r["client_number"] for r in _csv(s / "client_number_map.csv") if r.get("src_node_id")}
    part_to_num = {}
    for r in _csv(s / "client_identity_map.csv"):
        if r.get("node_id") and r.get("client_number"):
            node_to_num.setdefault(r["node_id"], r["client_number"])
            part_to_num[str(r.get("partition_id"))] = r["client_number"]
    return node_to_num, part_to_num


def _malicious_rounds(run_dir: Path) -> Dict[str, set]:
    """client number -> rounds in which it was designated malicious and the attack was active."""
    s = run_dir / "summaries"
    out: Dict[str, set] = {}
    rows = _csv(s / "attack_by_client_round.csv")
    for r in rows:
        if r.get("is_malicious") == "1" and r.get("attack_active", "1") == "1" and _f(r.get("round")) is not None:
            out.setdefault(r["client_number"], set()).add(int(float(r["round"])))
    if not rows:
        for r in _csv(s / "malicious_clients_by_round.csv"):
            for n in (r.get("malicious_client_numbers") or "").split(";"):
                if n and _f(r.get("round")) is not None:
                    out.setdefault(n, set()).add(int(float(r["round"])))
    return out


# ---------------------------------------------------------------- static sections
def class_heatmap(run_dir: Path) -> str:
    m = run_dir / "metrics"
    files = sorted(m.glob("evaluate_server__class_*_accuracy.csv"), key=lambda p: int(p.stem.split("class_")[1].split("_")[0]))
    mat = {str(int(f.stem.split("class_")[1].split("_")[0])): _series(f) for f in files}
    return value_heatmap("Accuracy per class", mat, fmt="{:.0%}", row_prefix="class ",
                         note="Rows are classes, columns are rounds, darker = higher accuracy, the number is the accuracy. "
                              "A dark-to-light row is a class the model lost. Hover a cell for the value.")


def client_accuracy_heatmap(run_dir: Path) -> str:
    node_to_num, _ = _maps(run_dir)
    f = run_dir / "metrics" / "per_client_metrics.json"
    if not f.exists():
        return ""
    try:
        per = json.loads(f.read_text(encoding="utf-8")).get("evaluate_client") or {}
    except ValueError:
        return ""
    mat: Dict[str, Dict[int, float]] = {}
    for node, d in per.items():
        num = node_to_num.get(node)
        if num is None:
            continue
        mat[num] = {int(r): float(v) for r, v in d.get("eval_acc", [])}
    mal = _malicious_rounds(run_dir)
    marked = {(c, r) for c, rs in mal.items() for r in rs}
    return value_heatmap("Accuracy of every client, every round", mat, fmt="{:.0%}", row_prefix="client ", marked=marked,
                         note="Each client tests the global model on its own held-out data. Red outline = that client was "
                              "malicious that round. With skewed (non-IID) data some clients stay low even without any attack.")


def label_distribution_heatmap(run_dir: Path) -> str:
    rows = _csv(run_dir / "metrics" / "label_distribution__train__absolute.csv")
    if not rows:
        return ""
    _, part_to_num = _maps(run_dir)
    labels = [k for k in rows[0] if k.startswith("label_")]
    # Numeric class ids (MNIST, CIFAR) sort numerically; character classes (FEMNIST "A", "a") keep the CSV column order.
    if all(k.split("_", 1)[1].isdigit() for k in labels):
        labels.sort(key=lambda k: int(k.split("_", 1)[1]))
    n = len(labels)
    nrows = len(rows)
    cw = max(32, min(60, 640 // max(1, n)))
    ch = max(16, min(26, 460 // max(1, nrows)))
    show = True
    L, T = 56, 22
    W, H = L + cw * n + 10, T + ch * nrows + 26
    cells, ylab = [], []
    for i, r in enumerate(rows):
        vals = [_f(r.get(k)) or 0.0 for k in labels]
        tot = sum(vals) or 1.0
        num = part_to_num.get(str(r.get("partition_id")), str(int(_f(r.get("partition_id")) or 0) + 1))
        if True:
            ylab.append(f"<text class='tick' x='{L - 4}' y='{T + i * ch + ch - 3}' text-anchor='end'>client {num}</text>")
        for j, v in enumerate(vals):
            share = v / tot
            cells.append(f"<rect x='{L + j * cw}' y='{T + i * ch}' width='{cw - 1}' height='{ch - 1}' "
                         f"fill='rgba(0,184,148,{0.06 + 0.94 * min(1.0, share * 2.5):.2f})'>"
                         f"<title>client {num}, class {labels[j].split('_', 1)[1]}: {int(v)} examples ({share:.0%} of this client)</title></rect>")
            if show:
                fill = "#fff" if share * 2.5 > 0.6 else "var(--fg)"
                cells.append(f"<text x='{L + j * cw + (cw - 1) / 2:.1f}' y='{T + i * ch + (ch - 1) / 2 + 4:.1f}' text-anchor='middle' "
                             f"style='font-size:10px;fill:{fill};pointer-events:none'>{int(v)}</text>")
    xt = "".join(f"<text class='tick' x='{L + j * cw + cw / 2}' y='{H - 8}' text-anchor='middle'>{labels[j].split('_', 1)[1]}</text>"
                 f"<text class='tick' x='{L + j * cw + cw / 2}' y='14' text-anchor='middle'>{labels[j].split('_', 1)[1]}</text>" for j in range(n))
    big = nrows > 24 or W > 760
    return ("<h2>How the training data is split across clients</h2>" + ("<div class='hscroll'>" if big else "") +
            f"<svg viewBox='0 0 {W} {H}' style='width:{W}px;{'' if big else 'max-width:100%'}' role='img' aria-label='training examples per client and class'>"
            f"{''.join(ylab)}{''.join(cells)}{xt}</svg>" + ("</div><p class='muted'>Scroll inside the box to see every client and class.</p>" if big else "") +
            "<p class='muted'>Rows are clients, columns are classes, the number is how many training examples that client holds "
            "of that class (shade = share of the client's own data). A client with one dark column is heavily skewed; this is "
            "what 'non-IID' looks like and why some clients score lower than others.</p>")


def trust_heatmaps(run_dir: Path) -> str:
    rows = _csv(run_dir / "summaries" / "trust_strategy_by_round.csv")
    if not rows:
        return ""
    node_to_num, _ = _maps(run_dir)
    mal = _malicious_rounds(run_dir)
    marked = {(c, r) for c, rs in mal.items() for r in rs}
    out = ""
    for col, title, note in (
            ("effective_weight", "Weight each client received in aggregation, every round",
             "The share of influence the defense gave each client's update (after all trust rules). Red outline = malicious that round. "
             "If outlined cells look no lighter than the others, the defense is not downweighting the attackers."),
            ("trust_score", "Trust score of every client, every round", "The defense's own score per client; higher = more trusted."),
            ("update_norm", "Update size (norm) of every client, every round", "Large values stand out. Attackers that match honest sizes are hard for norm-based defenses.")):
        mat: Dict[str, Dict[int, float]] = {}
        for r in rows:
            v, rd = _f(r.get(col)), _f(r.get("round"))
            num = node_to_num.get(r.get("client_id", ""), r.get("client_id", "")[:6])
            if v is None or rd is None:
                continue
            mat.setdefault(num, {})[int(rd)] = v
        if not mat:
            continue
        vals = [v for d in mat.values() for v in d.values()]
        hi = max(vals) or 1.0
        out += value_heatmap(title, mat, vmin=0.0, vmax=hi if col == "update_norm" else max(hi, 1e-9),
                             fmt="{:.2f}" if col != "update_norm" else "{:.1f}", marked=marked, row_prefix="client ", note=note,
                             color="106,76,226")
    return out


def participation_html(run_dir: Path, line_chart, series_colors) -> str:
    m, s = run_dir / "metrics", run_dir / "summaries"
    out = ""
    samp = _csv(m / "sampling.csv")
    if samp:
        tr = [(int(float(r["round"])), float(r["train_count"])) for r in samp if _f(r.get("train_count")) is not None]
        ev = [(int(float(r["round"])), float(r["eval_count"])) for r in samp if _f(r.get("eval_count")) is not None]
        out += ("<h2>Which clients took part</h2>" +
                line_chart("Clients asked to train / evaluate per round",
                           [("train", series_colors["blue"], tr), ("evaluate", series_colors["orange"], ev)], 0, None) +
                "<p class='muted'>How many clients the server picked each round (<code>metrics/sampling.csv</code>). When both lines are equal the orange one hides the blue one.</p>")
    ex = _csv(s / "round_execution.csv")
    if ex:
        cols = [("round", "round"), ("num_selected", "asked"), ("num_replies_ok", "replied"), ("num_replies_error", "failed"),
                ("designated_malicious", "malicious designated"), ("executed", "attack executed"), ("failed", "attack failed"),
                ("layers_scheduled", "attacks scheduled"), ("round_status", "status")]
        cols = [(k, h) for k, h in cols if k in ex[0]]
        head = "".join(f"<th>{h}</th>" for _, h in cols)
        body = "".join("<tr>" + "".join(f"<td>{html.escape(r.get(k, ''))}</td>" for k, _ in cols) + "</tr>" for r in ex)
        out += ("<h2>What the attacker actually did each round</h2><div class='scroll'><table><tr>" + head + "</tr>" + body +
                "</table></div><p class='muted'>'Designated' = chosen to be malicious. 'Executed' = the attack really ran on that client. "
                "A gap (or status other than ok) means a client dropped out or the attack was skipped; "
                "<code>summaries/round_execution.csv</code> has the per-layer detail.</p>")
    return out


def defense_html(run_dir: Path, line_chart, sc) -> str:
    s = run_dir / "summaries"
    out = ""
    det = _csv(s / "defense_detection_by_round.csv")
    if det:
        def pts(col):
            return [(int(float(r["round"])), v) for r in det if (v := _f(r.get(col))) is not None and _f(r.get("round")) is not None]
        ser = [(n, sc[c], pts(k)) for k, n, c in (("precision", "precision", "blue"), ("recall", "recall", "aqua"),
                                                  ("false_positive_rate", "false positive rate", "orange"))]
        clean = all((r.get("ground_truth") or "").startswith("none") for r in det)
        if clean:                                    # no malicious clients exist, so precision/recall are meaningless
            ser = [x for x in ser if x[0] == "false positive rate"]
        ser = [x for x in ser if x[2]]
        if ser:
            tbl = "".join(f"<tr><td>{r['round']}</td><td>{r.get('tp')}</td><td>{r.get('fp')}</td><td>{r.get('tn')}</td><td>{r.get('fn')}</td></tr>"
                          for r in det)
            out += ("<h2>" + ("Honest clients the defense dropped (clean run)" if clean else "Defense versus ground truth") + "</h2>" +
                    line_chart("False positive rate per round" if clean else "Detection quality per round", ser, 0, 1) +
                    "<p class='muted'>The defense's selection is compared with which clients were really designated malicious "
                    "(known only to the experiment). Precision = of the clients flagged, how many were malicious; recall = of the malicious "
                    "clients, how many were flagged.</p>"
                    "<details><summary>Counts per round (tp / fp / tn / fn)</summary><table><tr><th>round</th><th>tp</th><th>fp</th>"
                    f"<th>tn</th><th>fn</th></tr>{tbl}</table></details>")
    ws = _csv(s / "defense_weight_share_by_round.csv")
    if ws:
        a = [(int(float(r["round"])), v) for r in ws if (v := _f(r.get("malicious_weight_share"))) is not None]
        b = [(int(float(r["round"])), v) for r in ws if (v := _f(r.get("malicious_count_share"))) is not None]
        if a and b:
            out += ("<h2>Influence of malicious clients</h2>" +
                    line_chart("Malicious share of aggregation weight versus share of clients",
                               [("share of weight", sc["red"], a), ("share of clients", sc["blue"], b)], 0, 1) +
                    "<p class='muted'>If the weight share sits above the client share, the defense gave attackers more than their fair say. "
                    "Below it means the defense is downweighting them.</p>")
    sel = _csv(s / "defense_selection_by_round.csv")
    pts = [(int(float(r["round"])), v) for r in sel if (v := _f(r.get("malicious_selected_fraction"))) is not None]
    if pts:
        out += ("<h2>Malicious share among the clients the defense kept</h2>" +
                line_chart("Malicious fraction of selected updates", [("kept", sc["violet"], pts)], 0, 1))
    return out


def bandit_rewards_html(run_dir: Path, line_chart, sc) -> str:
    rows = _csv(run_dir / "summaries" / "adaptive_reward_observations.csv")
    if not rows or all(r.get("attack_used") in ("none", "", None) and r.get("observed") != "1" for r in rows):
        return ""                                    # clean run: no attacker, nothing was observed
    rew = [(int(float(r["round"])), v) for r in rows if r.get("observed") == "1" and (v := _f(r.get("reward"))) is not None]
    cur = [(int(float(r["round"])), v) for r in rows if (v := _f(r.get("current"))) is not None]
    metric = next((r.get("metric") for r in rows if r.get("metric")), "metric")
    source = next((r.get("source") for r in rows if r.get("source")), "")
    src_txt = {"client": "the average over the attacker's own malicious clients, as each of them evaluates the global model on its own local data",
               "server": "the global model scored on the server's held-out test set (an attacker with that much access)"}.get(source, "the feedback source named in the table below")
    out = "<h2>What the adaptive attacker saw and rewarded</h2>"
    out += ("<p class='muted'>The attacker is a bandit: after every round it looks at one number, decides whether the attack it just used "
            "worked, and uses that to choose the next attack. Both charts below show that loop. In both, the x-axis is the training round.</p>")
    out += line_chart(f"Blue line: the {metric} the attacker observed after each round", [(f"observed {metric}", sc["blue"], cur)], None, None,
                      f"(y-axis = {metric}; 1.0 = 100% for accuracy)")
    out += (f"<p class='muted'>What the line is: the value of <b>{html.escape(metric)}</b> that the attacker could see, taken from {src_txt} "
            f"(<code>adaptive_reward_source = {html.escape(source)}</code>). Each point is one round. The attacker's goal is to push this number down. "
            "Rounds where the line falls are rounds where the attack that ran is working.</p>")
    if rew:
        out += line_chart("Red line: the reward the attacker gave the attack it used that round", [("reward", sc["red"], rew)], None, None,
                          "(y-axis = reward; above 0 is good for the attacker)")
        out += ("<p class='muted'>How it connects to the blue chart: reward = the previous round's observed value minus this round's observed value. "
                "A positive reward means the number dropped, so the attack that ran is credited and is more likely to be chosen again. "
                "A negative reward means the number went up (the model recovered), so that attack is penalised. "
                "Round 1 has no point because there is no earlier value to compare with. "
                "Which attack ran each round is in the table below and in the strip further up the page.</p>")
    cols = ["round", "attack_used", "source", "metric", "previous", "current", "reward", "observed", "reason"]
    cols = [c for c in cols if c in rows[0]]
    body = "".join("<tr>" + "".join(
        f"<td>{html.escape((f'{_f(r.get(c)):.4f}' if c in ('previous', 'current', 'reward') and _f(r.get(c)) is not None else r.get(c, '')))}</td>"
        for c in cols) + "</tr>" for r in rows)
    return out + ("<details open><summary>Every observation and why it did or did not produce a reward</summary><div class='scroll'><table><tr>" +
                  "".join(f"<th>{c}</th>" for c in cols) + f"</tr>{body}</table></div></details>"
                  "<p class='muted'>'Source' says whose feedback the attacker used (client = only its own clients' evaluations, "
                  "server = the global test set). A row with observed = 0 gave no reward, usually because there was no earlier "
                  "observation to compare against.</p>")


# ---------------------------------------------------------------- interactive data
def _client_data(run_dir: Path) -> Tuple[Dict[str, dict], Dict[str, set]]:
    m, s = run_dir / "metrics", run_dir / "summaries"
    node_to_num, part_to_num = _maps(run_dir)
    clients: Dict[str, dict] = {}

    def slot(n):
        return clients.setdefault(str(n), {})

    f = m / "per_client_metrics.json"
    if f.exists():
        try:
            per = json.loads(f.read_text(encoding="utf-8"))
        except ValueError:
            per = {}
        for node, d in (per.get("evaluate_client") or {}).items():
            n = node_to_num.get(node)
            if n is None:
                continue
            for key in ("eval_acc", "eval_loss"):
                if d.get(key):
                    slot(n)[key] = [[int(r), v] for r, v in d[key]]
        for part, d in (per.get("train_client") or {}).items():
            n = part_to_num.get(str(part)) or (str(int(part) + 1) if str(part).isdigit() else None)
            if n and d.get("train_loss"):
                slot(n)["train_loss"] = [[int(r), v] for r, v in d["train_loss"]]
    for r in _csv(s / "poisoning_by_client_round.csv"):
        n, rd = r.get("client_number"), _f(r.get("round"))
        seen, pois = _f(r.get("examples_seen")), _f(r.get("poisoned_examples"))
        if n and rd is not None and seen:
            slot(n).setdefault("poison_share", []).append([int(rd), (pois or 0.0) / seen])
    for r in _csv(s / "trust_strategy_by_round.csv"):
        n = node_to_num.get(r.get("client_id", ""))
        rd = _f(r.get("round"))
        if n is None or rd is None:
            continue
        for src, dst in (("effective_weight", "weight"), ("trust_score", "trust"), ("update_norm", "norm"), ("cosine_to_center", "cosine")):
            v = _f(r.get(src))
            if v is not None:
                slot(n).setdefault(dst, []).append([int(rd), v])
    for r in _csv(s / "defense_selection_by_round.csv"):
        rd = _f(r.get("round"))
        if rd is None:
            continue
        for n in (r.get("selected_client_numbers") or "").split(";"):
            if n:
                slot(n).setdefault("kept", []).append(int(rd))
    lab = _csv(m / "label_distribution__train__absolute.csv")
    for r in lab:
        n = part_to_num.get(str(r.get("partition_id")), str(int(_f(r.get("partition_id")) or 0) + 1))
        keys = [k for k in r if k.startswith("label_")]  # CSV column order is class order (numeric or character classes)
        if all(k.split("_", 1)[1].isdigit() for k in keys):
            keys.sort(key=lambda k: int(k.split("_", 1)[1]))
        slot(n)["labels"] = [int(_f(r[k]) or 0) for k in keys]
    mal = _malicious_rounds(run_dir)
    for n, rs in mal.items():
        slot(n)["malicious"] = sorted(rs)
    return clients, mal


def _confusion(run_dir: Path):
    rows = _csv(run_dir / "summaries" / "confusion_matrix.csv")
    out = []
    for r in rows:
        a, b, c, d = _f(r.get("round")), _f(r.get("true_class")), _f(r.get("pred_class")), _f(r.get("count"))
        if None not in (a, b, c, d):
            out.append([int(a), int(b), int(c), int(d)])
    return out


def _browser_data(run_dir: Path):
    tables: Dict[str, dict] = {}
    budget = BROWSER_BUDGET
    skip = ("evaluate_server__class_",)
    # One flat table of every client's accuracy and loss each round (built from per_client_metrics.json) so it can be filtered by
    # client number, round or malicious flag like any other table.
    clients, mal = _client_data(run_dir)
    flat: Dict[tuple, dict] = {}
    for n, d in clients.items():
        for key in ("eval_acc", "eval_loss"):
            for rd, v in d.get(key, []):
                flat.setdefault((int(rd), int(n)), {})[key] = v
    if flat:
        cols = ["round", "client_number", "eval_acc", "eval_loss", "malicious_that_round"]
        shown = [[str(rd), str(n), f"{x.get('eval_acc', ''):.4f}" if "eval_acc" in x else "",
                  f"{x.get('eval_loss', ''):.4f}" if "eval_loss" in x else "",
                  "1" if rd in mal.get(str(n), set()) else "0"] for (rd, n), x in sorted(flat.items())]
        tables["derived/client_accuracy_by_round (from metrics/per_client_metrics.json)"] = {
            "cols": cols, "rows": shown[:MAX_ROWS_PER_TABLE], "total": len(shown)}
    paths = sorted((run_dir / "summaries").glob("*.csv")) + sorted((run_dir / "metrics").glob("*.csv"))
    for p in paths:
        if p.name.startswith(skip) or p.name.startswith("label_distribution__train__percent"):
            continue
        rows = _csv(p)
        if not rows:
            continue
        cols = list(rows[0].keys())
        shown = [[(r.get(c) or "")[:MAX_CELL_CHARS] for c in cols] for r in rows[:MAX_ROWS_PER_TABLE]]
        size = sum(len(x) for row in shown for x in row)
        if size > budget:
            tables[f"{p.parent.name}/{p.name}"] = {"cols": cols, "rows": [], "total": len(rows), "skipped": True}
            continue
        budget -= size
        tables[f"{p.parent.name}/{p.name}"] = {"cols": cols, "rows": shown, "total": len(rows)}
    jsons: Dict[str, object] = {}
    for rel in ("meta.json", "summaries/effective_config.json", "summaries/run_config_and_summary.json", "metrics/rounds.json",
                "metrics/metrics.json", "metrics/per_client_metrics.json"):
        p = run_dir / rel
        if p.exists() and p.stat().st_size <= MAX_JSON_CHARS:
            try:
                jsons[rel] = json.loads(p.read_text(encoding="utf-8"))
            except ValueError:
                pass
    texts: Dict[str, str] = {}
    for rel in ("configs/activated_overrides.toml", "configs/pyproject.snapshot.toml", "summaries/attack_summary.md"):
        p = run_dir / rel
        if p.exists():
            t = p.read_text(encoding="utf-8", errors="replace")
            texts[rel] = t[:MAX_TEXT_CHARS] + ("\n... (truncated)" if len(t) > MAX_TEXT_CHARS else "")
    return tables, jsons, texts


_JS = r"""
(function(){
var D=JSON.parse(document.getElementById('xdata').textContent);
var COL={blue:'#257de0',orange:'#f47230',aqua:'#00b894',violet:'#6a4ce2',red:'#ec4647',mag:'#ee7fac'};
function esc(s){return String(s).replace(/[&<>"]/g,function(c){return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c];});}
function fmt(v){var a=Math.abs(v);if(a>=100)return v.toFixed(0);if(a>=1)return v.toFixed(2);return v.toFixed(3);}
function chart(title,series,o){
  o=o||{};var pts=[];series.forEach(function(s){pts=pts.concat(s.pts);});
  if(!pts.length)return '<p class="muted">'+esc(title)+': not recorded for this client.</p>';
  var W=560,H=200,L=46,R=12,T=10,B=30;
  var xs=pts.map(function(p){return p[0];});var x0=Math.min.apply(null,xs),x1=Math.max.apply(null,xs);if(x1===x0)x1=x0+1;
  var ys=pts.map(function(p){return p[1];});
  var y0=o.ymin!=null?o.ymin:Math.min.apply(null,ys),y1=o.ymax!=null?o.ymax:Math.max.apply(null,ys);if(y1===y0)y1=y0+1;
  function sx(x){return L+(x-x0)/(x1-x0)*(W-L-R);} function sy(y){return T+(1-(y-y0)/(y1-y0))*(H-T-B);}
  var g='',step=(W-L-R)/(x1-x0);
  (o.bands||[]).forEach(function(r){if(r>=x0&&r<=x1)g+='<rect x="'+(sx(r)-step/2)+'" y="'+T+'" width="'+step+'" height="'+(H-T-B)+'" fill="#ec4647" opacity="0.14"><title>round '+r+': this client was malicious</title></rect>';});
  for(var i=0;i<5;i++){var yv=y0+(y1-y0)*i/4;g+='<line x1="'+L+'" x2="'+(W-R)+'" y1="'+sy(yv)+'" y2="'+sy(yv)+'" class="grid"/><text x="'+(L-6)+'" y="'+(sy(yv)+4)+'" class="tick" text-anchor="end">'+fmt(yv)+'</text>';}
  var n=x1-x0+1,every=Math.max(1,Math.ceil(n/10));
  for(var x=x0;x<=x1;x+=every)g+='<text x="'+sx(x)+'" y="'+(H-12)+'" class="tick" text-anchor="middle">'+x+'</text>';
  g+='<text x="'+((L+W-R)/2)+'" y="'+(H-1)+'" class="tick" text-anchor="middle">round</text>';
  series.forEach(function(s){if(!s.pts.length)return;
    var d=s.pts.map(function(p,i){return (i?'L':'M')+sx(p[0]).toFixed(1)+','+sy(p[1]).toFixed(1);}).join(' ');
    g+='<path d="'+d+'" fill="none" stroke="'+s.color+'" stroke-width="2" stroke-linejoin="round"/>';
    s.pts.forEach(function(p){g+='<circle cx="'+sx(p[0]).toFixed(1)+'" cy="'+sy(p[1]).toFixed(1)+'" r="4" fill="'+s.color+'"><title>'+esc(s.label)+', round '+p[0]+': '+p[1].toFixed(4)+'</title></circle>';});});
  var leg=series.length>1?series.map(function(s){return '<span class="key"><i style="background:'+s.color+'"></i>'+esc(s.label)+'</span>';}).join(''):'';
  return '<figure><figcaption>'+esc(title)+'</figcaption>'+leg+'<svg viewBox="0 0 '+W+' '+H+'">'+g+'</svg></figure>';
}
function bars(title,items,o){
  o=o||{};if(!items.length)return '<p class="muted">'+esc(title)+': no data.</p>';
  var W=560,H=200,L=46,R=12,T=10,B=30,mx=o.max!=null?o.max:Math.max.apply(null,items.map(function(i){return i.v;}))||1;
  var bw=(W-L-R)/items.length,g='';
  for(var i=0;i<5;i++){var yv=mx*i/4,y=T+(1-i/4)*(H-T-B);g+='<line x1="'+L+'" x2="'+(W-R)+'" y1="'+y+'" y2="'+y+'" class="grid"/><text x="'+(L-6)+'" y="'+(y+4)+'" class="tick" text-anchor="end">'+(o.pct?Math.round(yv*100)+'%':fmt(yv))+'</text>';}
  items.forEach(function(it,k){var h=(H-T-B)*Math.min(1,it.v/mx);
    g+='<rect x="'+(L+k*bw+1)+'" y="'+(T+(H-T-B)-h)+'" width="'+Math.max(1,bw-2)+'" height="'+h+'" fill="'+(it.c||COL.blue)+'"><title>'+esc(it.l)+': '+(o.pct?(it.v*100).toFixed(1)+'%':it.v)+'</title></rect>';
    if(items.length<=24||k%5===0)g+='<text x="'+(L+k*bw+bw/2)+'" y="'+(H-12)+'" class="tick" text-anchor="middle">'+esc(it.l)+'</text>';});
  return '<figure><figcaption>'+esc(title)+'</figcaption><svg viewBox="0 0 '+W+' '+H+'">'+g+'</svg></figure>';
}
function lookup(arr,r){for(var i=0;i<(arr||[]).length;i++)if(arr[i][0]===r)return arr[i][1];return null;}
// ---------- client explorer
var cs=document.getElementById('xclient');
if(cs){
  var ids=Object.keys(D.clients);
  cs.innerHTML=ids.map(function(n){var c=D.clients[n],m=(c.malicious||[]).length;return '<option value="'+n+'">client '+n+(m?' (malicious in '+m+' round'+(m>1?'s':'')+')':'')+'</option>';}).join('');
  var out=document.getElementById('xclient-out');
  function allMedian(key,r){var v=[];ids.forEach(function(n){var x=lookup(D.clients[n][key],r);if(x!==null)v.push(x);});v.sort(function(a,b){return a-b;});return v.length?v[Math.floor(v.length/2)]:null;}
  function showClient(){
    var n=cs.value,c=D.clients[n],mal=c.malicious||[],h='';
    var rounds={};['eval_acc','eval_loss','train_loss','poison_share','weight','trust','norm','cosine'].forEach(function(k){(c[k]||[]).forEach(function(p){rounds[p[0]]=1;});});
    var rl=Object.keys(rounds).map(Number).sort(function(a,b){return a-b;});
    var last=c.eval_acc&&c.eval_acc.length?c.eval_acc[c.eval_acc.length-1][1]:null;
    h+='<div class="chips"><span class="chip">client '+n+'</span><span class="chip">'+(mal.length?'malicious in rounds '+mal.join(', '):'never malicious')+'</span>';
    if(last!==null)h+='<span class="chip">final accuracy '+(last*100).toFixed(1)+'%</span>';
    if(c.labels){var tot=c.labels.reduce(function(a,b){return a+b;},0);h+='<span class="chip">'+tot+' training examples</span>';}
    h+='</div><div class="grid2">';
    var med=rl.map(function(r){return [r,allMedian('eval_acc',r)];}).filter(function(p){return p[1]!==null;});
    h+=chart('Evaluation accuracy of this client',[{label:'client '+n,color:COL.blue,pts:c.eval_acc||[]},{label:'median client',color:'#999999',pts:med}],{ymin:0,ymax:1,bands:mal});
    h+=chart('Evaluation loss',[{label:'client '+n,color:COL.orange,pts:c.eval_loss||[]}],{bands:mal});
    h+=chart('Training loss (local training)',[{label:'client '+n,color:COL.violet,pts:c.train_loss||[]}],{bands:mal});
    if(c.poison_share)h+=chart('Share of this client\'s examples that were poisoned',[{label:'poisoned share',color:COL.red,pts:c.poison_share}],{ymin:0,ymax:1,bands:mal});
    if(c.weight)h+=chart('Weight the defense gave this client',[{label:'weight',color:COL.aqua,pts:c.weight},{label:'trust score',color:COL.mag,pts:c.trust||[]}],{bands:mal});
    if(c.norm)h+=chart('Size of this client\'s update (norm)',[{label:'norm',color:COL.blue,pts:c.norm}],{bands:mal});
    if(c.cosine)h+=chart('Direction agreement with the aggregate (cosine)',[{label:'cosine',color:COL.violet,pts:c.cosine}],{bands:mal});
    h+='</div>';
    if(c.labels)h+=bars('This client\'s training data by class (examples)',c.labels.map(function(v,i){return {l:String(i),v:v,c:COL.aqua};}));
    var cols=[['eval_acc','accuracy'],['eval_loss','eval loss'],['train_loss','train loss'],['poison_share','poisoned share'],['weight','weight'],['trust','trust'],['norm','norm'],['cosine','cosine']].filter(function(k){return c[k[0]];});
    h+='<details><summary>Every recorded value for this client, by round</summary><div class="scroll"><table><tr><th>round</th><th>malicious</th>'+(c.kept?'<th>kept by defense</th>':'')+cols.map(function(k){return '<th>'+k[1]+'</th>';}).join('')+'</tr>';
    rl.forEach(function(r){h+='<tr><td>'+r+'</td><td>'+(mal.indexOf(r)>=0?'yes':'')+'</td>'+(c.kept?'<td>'+(c.kept.indexOf(r)>=0?'yes':'no')+'</td>':'')+cols.map(function(k){var v=lookup(c[k[0]],r);return '<td>'+(v===null?'':v.toFixed(4))+'</td>';}).join('')+'</tr>';});
    h+='</table></div></details>';
    out.innerHTML=h;
  }
  cs.onchange=showClient;showClient();
}
// ---------- class / confusion explorer
var rs=document.getElementById('xround');
if(rs){
  var conf=D.confusion,rounds=[];conf.forEach(function(c){if(rounds.indexOf(c[0])<0)rounds.push(c[0]);});rounds.sort(function(a,b){return a-b;});
  rs.innerHTML=rounds.map(function(r){return '<option value="'+r+'">'+(r===0?'round 0 (untrained model)':'round '+r)+'</option>';}).join('');
  rs.value=String(rounds[rounds.length-1]);
  var cout=document.getElementById('xround-out');
  function showRound(){
    var r=parseInt(rs.value,10),cells={},cl={};
    conf.forEach(function(c){if(c[0]!==r)return;cells[c[1]+','+c[2]]=c[3];cl[c[1]]=1;cl[c[2]]=1;});
    var cls=Object.keys(cl).map(Number).sort(function(a,b){return a-b;}),n=cls.length,rowsum={},diag={};
    cls.forEach(function(a){rowsum[a]=0;cls.forEach(function(b){rowsum[a]+=cells[a+','+b]||0;});diag[a]=rowsum[a]?(cells[a+','+a]||0)/rowsum[a]:0;});
    var h=bars('Accuracy per class at '+(r===0?'round 0':'round '+r)+' (from the confusion matrix)',cls.map(function(a){return {l:String(a),v:diag[a],c:diag[a]<0.5?COL.orange:COL.blue};}),{max:1,pct:true});
    var cs2=n<=12?42:26,L=44,T=8,W=L+cs2*n+8,H=T+cs2*n+34,g='',show=true;
    cls.forEach(function(a,i){cls.forEach(function(b,j){var v=cells[a+','+b]||0;if(!v){g+='<rect x="'+(L+j*cs2)+'" y="'+(T+i*cs2)+'" width="'+(cs2-1)+'" height="'+(cs2-1)+'" fill="var(--grid)" opacity="0.35"><title>true '+a+', predicted '+b+': 0 (never happened)</title></rect>';if(show)g+='<text x="'+(L+j*cs2+cs2/2)+'" y="'+(T+i*cs2+cs2/2+4)+'" text-anchor="middle" style="font-size:10px;fill:var(--mut);pointer-events:none">0</text>';return;}var t=rowsum[a]?v/rowsum[a]:0;
      g+='<rect x="'+(L+j*cs2)+'" y="'+(T+i*cs2)+'" width="'+(cs2-1)+'" height="'+(cs2-1)+'" fill="'+(a===b?'rgba(37,125,224,':'rgba(236,70,71,')+(0.1+0.9*t).toFixed(2)+')"><title>true '+a+', predicted '+b+': '+v+' ('+(t*100).toFixed(1)+'% of true '+a+')</title></rect>';
      if(show)g+='<text x="'+(L+j*cs2+cs2/2)+'" y="'+(T+i*cs2+cs2/2+4)+'" text-anchor="middle" style="font-size:10px;fill:'+(t>0.5?'#fff':'var(--fg)')+';pointer-events:none">'+v+'</text>';});});
    cls.forEach(function(a,i){if(true){g+='<text class="tick" x="'+(L-4)+'" y="'+(T+i*cs2+cs2/2+4)+'" text-anchor="end">'+a+'</text><text class="tick" x="'+(L+i*cs2+cs2/2)+'" y="'+(H-18)+'" text-anchor="middle">'+a+'</text>';}});
    g+='<text class="tick" x="'+(L+cs2*n/2)+'" y="'+(H-3)+'" text-anchor="middle">predicted class</text>';
    var big=n>16;h+='<figure><figcaption>Confusion matrix (rows = true class, columns = predicted)</figcaption>'+(big?'<div class="hscroll">':'')+'<svg viewBox="0 0 '+W+' '+H+'" style="width:'+W+'px;'+(big?'':'max-width:100%')+'">'+g+'</svg>'+(big?'</div><p class="muted">Scroll inside the box to see every class.</p>':'')+'</figure>';
    h+='<p class="muted"><b>How to read it:</b> each row is the true class and each column is what the model predicted. The number in a cell is how many test examples landed there. <span style="color:#257de0"><b>Blue</b></span> cells on the diagonal are correct predictions (darker = a larger share of that class). <span style="color:#ec4647"><b>Red</b></span> cells off the diagonal are mistakes (darker = a larger share of that class went to the wrong column). <b>Grey cells showing 0 mean that combination never happened</b>, which is normal: a well-trained model has almost all grey off the diagonal. If a whole row is grey except for red cells, the model has lost that class. Pick another round to watch it change. Hover any cell for details.</p>';
    cout.innerHTML=h;
  }
  rs.onchange=showRound;showRound();
}
// ---------- data browser
var fs=document.getElementById('xfile');
if(fs){
  var names=[];Object.keys(D.tables).forEach(function(k){names.push(['t',k]);});Object.keys(D.json).forEach(function(k){names.push(['j',k]);});Object.keys(D.text).forEach(function(k){names.push(['x',k]);});
  fs.innerHTML=names.map(function(n,i){var t=n[0]==='t'?D.tables[n[1]].total+' rows':(n[0]==='j'?'JSON':'text');return '<option value="'+i+'">'+esc(n[1])+' ('+t+')</option>';}).join('');
  var ft=document.getElementById('xfilter'),fo=document.getElementById('xfile-out'),fcl=document.getElementById('xclear');
  var colF={},sortC=-1,sortD=1,meta=null,curFile=null;   // colF[col]=filter text; meta[col]={kind,opts}
  function tree(v,k,open){
    if(v&&typeof v==='object'){var s=JSON.stringify(v);if(Array.isArray(v)&&s.length<160)return '<div class="leaf"><code>'+esc(k)+'</code>: '+esc(s)+'</div>';
      var keys=Object.keys(v);return '<details'+(open?' open':'')+'><summary>'+esc(k)+' <span class="muted">'+(Array.isArray(v)?'['+keys.length+']':'{'+keys.length+'}')+'</span></summary><div class="tr">'+keys.map(function(x){return tree(v[x],x,false);}).join('')+'</div></details>';}
    return '<div class="leaf"><code>'+esc(k)+'</code>: '+esc(JSON.stringify(v))+'</div>';}
  function isNum(v){return v!==''&&!isNaN(Number(v));}
  function buildMeta(t){
    return t.cols.map(function(c,ci){
      var vals={},tok={},hasSemi=false,allNum=true,n=0;
      t.rows.forEach(function(r){var v=r[ci];vals[v]=1;if(v!==''&&!isNum(v))allNum=false;if(v.indexOf(';')>=0){hasSemi=true;v.split(';').forEach(function(x){if(x)tok[x]=1;});}});
      var dv=Object.keys(vals),tk=Object.keys(tok);
      if(hasSemi&&tk.length<=60)return {kind:'token',opts:tk.sort(function(a,b){return (isNum(a)&&isNum(b))?a-b:(a<b?-1:1);}),num:false};
      if(dv.length<=25)return {kind:'select',opts:dv.sort(function(a,b){return (isNum(a)&&isNum(b))?a-b:(a<b?-1:1);}),num:allNum};
      return {kind:'text',opts:[],num:allNum};});
  }
  // text filter: plain text = contains; numeric columns also take  >0.5  <3  >=2  1-4  =7  !=0
  function match(kind,filter,cell,isnum){
    if(filter==='')return true;
    if(kind==='select')return cell===filter;
    if(kind==='token')return cell.split(';').indexOf(filter)>=0;
    var f=filter.trim(),m;
    if(isnum&&cell!==''&&!isNaN(Number(cell))){var x=Number(cell);
      if((m=f.match(/^(>=|<=|!=|>|<|=)\s*(-?[\d.eE+-]+)$/))){var y=Number(m[2]);return m[1]==='>'?x>y:m[1]==='<'?x<y:m[1]==='>='?x>=y:m[1]==='<='?x<=y:m[1]==='='?x===y:x!==y;}
      if((m=f.match(/^(-?[\d.eE+-]+)\s*(?:-|\.\.|to)\s*(-?[\d.eE+-]+)$/))){return x>=Number(m[1])&&x<=Number(m[2]);}}
    return cell.toLowerCase().indexOf(f.toLowerCase())>=0;
  }
  function showTable(name){
    var t=D.tables[name];
    if(t.skipped){fo.innerHTML='<p class="muted">Too large to embed ('+t.total+' rows). Open the file directly.</p>';return;}
    if(curFile!==name){curFile=name;colF={};sortC=-1;sortD=1;meta=buildMeta(t);}
    var q=(ft.value||'').toLowerCase(),active=0;
    var idx=t.rows.map(function(r,i){return i;}).filter(function(i){var r=t.rows[i];
      if(q&&r.join(' ').toLowerCase().indexOf(q)<0)return false;
      for(var c=0;c<t.cols.length;c++){var f=colF[c];if(f&&!match(meta[c].kind,f,r[c],meta[c].num))return false;}return true;});
    Object.keys(colF).forEach(function(k){if(colF[k])active++;});
    if(sortC>=0){var num=meta[sortC].num;idx.sort(function(a,b){var x=t.rows[a][sortC],y=t.rows[b][sortC];
      if(num&&x!==''&&y!==''){return (Number(x)-Number(y))*sortD;}return (x<y?-1:x>y?1:0)*sortD;});}
    var h='<p class="muted">'+idx.length+' of '+t.rows.length+' row(s) match'+(active||q?' ('+active+' column filter'+(active===1?'':'s')+(q?' + search':'')+')':'')+(t.total>t.rows.length?'. The report embeds the first '+t.rows.length+' of '+t.total+' rows; filters only see those, open the file for the rest':'')+'. Click a column name to sort; click again to reverse.</p>';
    h+='<div class="scroll"><table class="ftable"><tr>'+t.cols.map(function(c,i){var a=sortC===i?(sortD>0?' ▲':' ▼'):'';return '<th class="sortable" data-c="'+i+'" title="Sort by '+esc(c)+'">'+esc(c)+a+'</th>';}).join('')+'</tr><tr class="frow">'+
      t.cols.map(function(c,i){var m=meta[i],f=colF[i]||'';
        if(m.kind==='select'||m.kind==='token')return '<td><select data-f="'+i+'"><option value="">'+(m.kind==='token'?'(any client)':'(all)')+'</option>'+m.opts.map(function(o){return '<option value="'+esc(o)+'"'+(o===f?' selected':'')+'>'+esc(o===''?'(empty)':o)+'</option>';}).join('')+'</select></td>';
        return '<td><input type="text" data-f="'+i+'" value="'+esc(f)+'" placeholder="'+(m.num?'e.g. >0.5 or 1-3':'contains')+'"></td>';}).join('')+'</tr>'+
      idx.map(function(i){return '<tr>'+t.rows[i].map(function(c){return '<td class="cell-t" title="'+esc(c)+'">'+esc(c)+'</td>';}).join('')+'</tr>';}).join('')+'</table></div>';
    var focus=document.activeElement&&document.activeElement.getAttribute?document.activeElement.getAttribute('data-f'):null,pos=document.activeElement&&document.activeElement.selectionStart;
    fo.innerHTML=h;
    fo.querySelectorAll('th.sortable').forEach(function(th){th.onclick=function(){var c=parseInt(th.getAttribute('data-c'),10);if(sortC===c)sortD=-sortD;else{sortC=c;sortD=1;}showTable(name);};});
    fo.querySelectorAll('[data-f]').forEach(function(el){el.addEventListener(el.tagName==='SELECT'?'change':'input',function(){colF[el.getAttribute('data-f')]=el.value;showTable(name);});});
    if(focus!==null){var el=fo.querySelector('[data-f="'+focus+'"]');if(el&&el.tagName==='INPUT'){el.focus();try{el.setSelectionRange(pos,pos);}catch(e){}}}
  }
  function showFile(){
    var n=names[parseInt(fs.value,10)];
    if(n[0]==='t'){showTable(n[1]);}
    else if(n[0]==='j'){fo.innerHTML=tree(D.json[n[1]],n[1],true);}
    else{fo.innerHTML='<pre class="txt">'+esc(D.text[n[1]])+'</pre>';}
  }
  fs.onchange=function(){curFile=null;showFile();};ft.oninput=showFile;
  if(fcl)fcl.onclick=function(){colF={};sortC=-1;ft.value='';showFile();};
  showFile();
}
})();
"""

_CSS = """
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:.4rem 1rem}
.chips{display:flex;flex-wrap:wrap;gap:.4rem;margin:.6rem 0}.chip{background:var(--card);border-radius:999px;padding:2px 10px;font-size:.85rem}
.scroll{overflow-x:auto;max-width:100%}.hscroll{overflow:auto;max-width:100%;max-height:640px;border:1px solid var(--grid);border-radius:6px;padding:2px}.cell-t{max-width:260px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
button{font:inherit;padding:3px 10px;background:var(--card);color:var(--fg);border:1px solid var(--grid);border-radius:6px;cursor:pointer}
th.sortable{cursor:pointer;user-select:none;white-space:nowrap}th.sortable:hover{text-decoration:underline}
.frow td{padding:2px 4px;background:var(--card)}.frow select,.frow input{width:100%;min-width:70px;font-size:.8rem}
select,input[type=text]{font:inherit;padding:3px 6px;background:var(--card);color:var(--fg);border:1px solid var(--grid);border-radius:6px;max-width:100%}
.tr{margin-left:1rem;border-left:1px solid var(--grid);padding-left:.6rem}.leaf{font-size:.85rem;word-break:break-all}
pre.txt{background:var(--card);padding:.6rem;border-radius:6px;overflow:auto;max-height:420px;font-size:.8rem}
.explorer{background:var(--card);border-radius:10px;padding:.2rem 1rem 1rem;margin-top:1.5rem}
"""


def css() -> str:
    return _CSS


def static_sections(run_dir: Path, line_chart, series_colors, skip_class: bool = False) -> str:
    """Sections rendered as plain SVG/HTML (work without JavaScript)."""
    return "".join([
        "" if skip_class else class_heatmap(run_dir), client_accuracy_heatmap(run_dir), label_distribution_heatmap(run_dir),
        participation_html(run_dir, line_chart, series_colors),
        defense_html(run_dir, line_chart, series_colors), trust_heatmaps(run_dir),
        bandit_rewards_html(run_dir, line_chart, series_colors),
    ])


def interactive_sections(run_dir: Path) -> str:
    """Client explorer, round/confusion explorer and data browser (need JavaScript; a note says so otherwise)."""
    clients, _ = _client_data(run_dir)
    clients = {k: v for k, v in clients.items() if v}
    conf = _confusion(run_dir)
    tables, jsons, texts = _browser_data(run_dir)
    data = {"clients": {k: clients[k] for k in _numeric_sort(clients)}, "confusion": conf,
            "tables": tables, "json": jsons, "text": texts}
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    parts = []
    if clients:
        parts.append("<div class='explorer'><h2>Inspect one client</h2><p class='muted'>Pick a client to see everything the run recorded "
                     "about it. Red bands mark rounds in which that client was malicious. Charts that do not apply to this "
                     "defense or attack are simply left out.</p>"
                     "<label>Client: <select id='xclient'></select></label><div id='xclient-out'></div></div>")
    if conf:
        parts.append("<div class='explorer'><h2>Inspect one round: classes and confusion matrix</h2>"
                     "<label>Round: <select id='xround'></select></label><div id='xround-out'></div></div>")
    if tables or jsons or texts:
        parts.append("<div class='explorer'><h2>Browse the raw data</h2><p class='muted'>Every table and JSON file the run wrote under "
                     "<code>metrics/</code>, <code>summaries/</code> and <code>configs/</code>, readable here. Search across all columns, filter each column under its heading (drop-downs for columns with few values, for example round, client number or is_malicious; ranges such as <code>&gt;0.5</code> or <code>1-3</code> for numbers), and click a heading to sort.</p>"
                     "<label>File: <select id='xfile'></select></label> <label>Search all columns: <input type='text' id='xfilter'></label> <button id='xclear' type='button'>Clear filters</button>"
                     "<div id='xfile-out'></div></div>")
    if not parts:
        return ""
    return ("".join(parts) + "<noscript><p class='warn'>The explorers above need JavaScript.</p></noscript>"
            f"<script type='application/json' id='xdata'>{payload}</script><script>{_JS}</script>")
