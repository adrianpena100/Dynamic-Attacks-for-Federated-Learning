#!/usr/bin/env python3
"""Rule-based written analysis for index.html (no model call, stdlib only).

For every finished attacked run it compares the run with its matched clean baseline and writes a few
plain-English observations: how much damage, when it appeared, which attacks ran, what the defense did
with the malicious clients, whether the attacker's feedback tracked the real damage, and what the numbers
do and do not support. Clean baselines are only mentioned when something looks wrong with them.

Everything is computed from files already in the run folders. Wording is deliberately conservative
(candidate observation, one seed is not a result). Nothing here is a significance test.
"""

from __future__ import annotations

import csv
import html
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DAMAGE_PP = 5.0        # same threshold the findings use for "damaging"
SMALL_PP = 1.0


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
    out: Dict[int, float] = {}
    for r in _csv(path):
        rd, v = _f(r.get("round")), _f(r.get("value"))
        if rd is not None and v is not None:
            out[int(rd)] = v
    return out


def _mean(v: List[float]) -> Optional[float]:
    return sum(v) / len(v) if v else None


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def _e(s: str) -> str:
    return html.escape(s)


# ---------------------------------------------------------------- baseline problems (only reported when found)
def baseline_problems(run_dir: Path) -> List[str]:
    acc = _series(run_dir / "metrics" / "evaluate_server__accuracy.csv")
    out: List[str] = []
    if not acc:
        return out
    rounds = sorted(acc)
    final, best = acc[rounds[-1]], max(acc.values())
    if len(rounds) >= 4:
        gain = final - acc[rounds[-4]]
        if gain > 0.01 and final < 0.9:
            out.append(f"it was still improving when the run ended (accuracy rose {gain * 100:.1f} points over the last 3 rounds, "
                       f"final {_pct(final)}), so it had not converged and the damage figures compare against an unfinished model")
    if final < 0.5:
        out.append(f"its final accuracy is low ({_pct(final)}), so attack damage is measured as a drop from a weak starting point")
    if best > 0 and final < 0.5 * best:
        out.append(f"accuracy collapsed from a best of {_pct(best)} to {_pct(final)}, which a clean run should not do")
    ex = _csv(run_dir / "summaries" / "round_execution.csv")
    bad = [r for r in ex if (_f(r.get("num_replies_error")) or 0) > 0 or (r.get("round_status") not in (None, "", "ok"))]
    if bad:
        out.append(f"{len(bad)} round(s) had client failures or a status other than ok")
    warn = _csv(run_dir / "summaries" / "runtime_warnings.csv")
    if warn:
        out.append(f"{len(warn)} runtime warning(s) were recorded (summaries/runtime_warnings.csv)")
    return out


# ---------------------------------------------------------------- one attacked run
def _attack_effects(att: Dict[int, float], base: Dict[int, float], timeline: List[Dict[str, str]]) -> List[Tuple[str, float, int]]:
    """Per attack: mean change in server accuracy in the rounds it ran, minus the clean run's change in the same rounds."""
    per: Dict[str, List[float]] = {}
    for r in timeline:
        rd = _f(r.get("round"))
        if rd is None or r.get("attack_active") != "1":
            continue
        rd = int(rd)
        if rd - 1 in att and rd in att and rd - 1 in base and rd in base:
            per.setdefault(r.get("attack_name", "?"), []).append((att[rd] - att[rd - 1]) - (base[rd] - base[rd - 1]))
    return sorted(((k, _mean(v) * 100, len(v)) for k, v in per.items()), key=lambda x: x[1])


def analyse_attacked(run_dir: Path, base_dir: Optional[Path], strategy: str, label: str, seeds_in_experiment: int) -> str:
    m, s = run_dir / "metrics", run_dir / "summaries"
    att = _series(m / "evaluate_server__accuracy.csv")
    if not att:
        return f"<p class='muted'>No accuracy data for {_e(label)}.</p>"
    base = _series(base_dir / "metrics" / "evaluate_server__accuracy.csv") if base_dir else {}
    rounds = sorted(att)
    last = rounds[-1]
    bullets: List[str] = []
    meaning: List[str] = []

    # 1. outcome
    drop = None
    if base and last in base:
        drop = (base[last] - att[last]) * 100
        ret = att[last] / base[last] * 100 if base[last] > 0 else None
        f1a = _series(m / "evaluate_server__f1_macro.csv").get(last)
        f1b = _series(base_dir / "metrics" / "evaluate_server__f1_macro.csv").get(last) if base_dir else None
        verdict = ("a clear drop against the clean run" if drop >= DAMAGE_PP else
                   "a small difference" if drop >= SMALL_PP else "no meaningful difference from the clean run")
        txt = (f"<b>Outcome.</b> Final accuracy was {_pct(att[last])} against {_pct(base[last])} for the matched clean run, "
               f"a drop of {drop:.1f} percentage points" + (f" (it kept {ret:.0f}% of the clean accuracy)" if ret is not None else "") +
               f". That is {verdict}.")
        if f1a is not None and f1b is not None:
            txt += f" Macro F1 went from {f1b:.3f} to {f1a:.3f}."
        bullets.append(txt)
    else:
        bullets.append(f"<b>Outcome.</b> Final accuracy was {_pct(att[last])}. There is no matched clean run, so the damage cannot be stated.")

    # 2. trajectory
    peak_r = max(att, key=att.get)
    if peak_r < last and att[peak_r] - att[last] > 0.02:
        t = (f"<b>Trajectory.</b> Accuracy peaked at {_pct(att[peak_r])} in round {peak_r} and then fell to {_pct(att[last])} by round {last}")
        if base and last in base and peak_r in base:
            t += f", while the clean run kept moving from {_pct(base[peak_r])} to {_pct(base[last])}"
        bullets.append(t + ". The damage appeared after the attacker had been active for a few rounds, not immediately.")
    elif base:
        gap = [(r, (base[r] - att[r]) * 100) for r in rounds if r in base]
        first = next((r for r, g in gap if g >= 2.0), None)
        if first is not None and first > rounds[0]:
            worst_r, worst_g = max(gap, key=lambda x: x[1])
            t2 = f"<b>Trajectory.</b> The attacked run stayed within 2 points of the clean run until round {first - 1} and fell behind from round {first}"
            if drop is not None and drop < worst_g - 2:
                t2 += f"; the largest gap was {worst_g:.1f} points in round {worst_r}, and by the final round it had narrowed to {drop:.1f}"
            bullets.append(t2 + ".")

    # 3. attacks that ran
    timeline = _csv(s / "attack_timeline.csv")
    counts: Dict[str, int] = {}
    for r in timeline:
        if r.get("attack_active") == "1":
            counts[r.get("attack_name", "?")] = counts.get(r.get("attack_name", "?"), 0) + 1
    adaptive = bool(_csv(s / "adaptive_bandit_state.csv"))
    if counts:
        cs = ", ".join(f"{k} {v}x" for k, v in sorted(counts.items(), key=lambda kv: -kv[1]))
        t = f"<b>Attacks used.</b> {cs}."
        eff = _attack_effects(att, base, timeline) if base else []
        eff = [e for e in eff if e[2] >= 2]
        if eff:
            worst = eff[0]
            t += (f" Compared with the clean run's change in the same rounds, accuracy moved {worst[1]:+.1f} points per round on average in the "
                  f"{worst[2]} rounds where <b>{_e(worst[0])}</b> ran, the lowest of the attacks that ran at least twice. "
                  "This mixes the attack's effect with the effect of earlier rounds, so treat it as a hint, not a ranking.")
        bullets.append(t)

    # 4. what the defense did with the malicious clients
    ws = _csv(s / "defense_weight_share_by_round.csv")
    sel = _csv(s / "defense_selection_by_round.csv")
    share_note = None
    if ws:
        wsv = [v for r in ws if (v := _f(r.get("malicious_weight_share"))) is not None and (_f(r.get("num_malicious")) or 0) > 0]
        cnv = [v for r in ws if (v := _f(r.get("malicious_count_share"))) is not None and (_f(r.get("num_malicious")) or 0) > 0]
        if wsv and cnv and _mean(cnv):
            ratio = _mean(wsv) / _mean(cnv)
            how = ("clearly less than their share, so the defense did downweight them" if ratio < 0.8 else
                   "about their proportional share, so there is no sign that the defense suppressed them" if ratio <= 1.25 else
                   "more than their share of the clients")
            share_note = ratio
            bullets.append(f"<b>Defense behaviour.</b> In attacked rounds the malicious clients received {_mean(wsv) * 100:.0f}% of the aggregation weight on average "
                           f"while making up {_mean(cnv) * 100:.0f}% of the clients: {how}.")
    elif sel:
        kept = [v for r in sel if (v := _f(r.get("malicious_selected_fraction"))) is not None]
        mal = [(_f(r.get("num_malicious_selected_by_defense")) or 0) for r in sel]
        tl = {int(_f(r.get("round"))): r for r in timeline if _f(r.get("round")) is not None}
        shares = []
        for r in sel:
            rd = _f(r.get("round"))
            if rd is not None and int(rd) in tl:
                nm, ns = _f(tl[int(rd)].get("num_malicious")), _f(tl[int(rd)].get("num_selected_clients"))
                if nm is not None and ns:
                    shares.append(nm / ns)
        if kept and shares and _mean(shares):
            ratio = _mean(kept) / _mean(shares)
            how = ("lower than their share of the clients, so the filter removed some of them" if ratio < 0.8 else
                   "about their share of the clients, so the filter did not single them out" if ratio <= 1.25 else
                   "higher than their share of the clients, so the filter kept them preferentially")
            share_note = ratio
            bullets.append(f"<b>Defense behaviour.</b> Malicious clients made up {_mean(kept) * 100:.0f}% of the updates the defense kept, "
                           f"against {_mean(shares) * 100:.0f}% of the clients: {how}.")

    # 5. attacker feedback quality (adaptive, per-round observations)
    obs = _csv(s / "adaptive_reward_observations.csv")
    if adaptive and obs:
        src = next((r.get("source") for r in obs if r.get("source")), "")
        agree = tot = 0
        for r in obs:
            rd, cur, prev = _f(r.get("round")), _f(r.get("current")), _f(r.get("previous"))
            if r.get("observed") == "1" and rd is not None and cur is not None and prev is not None and int(rd) in att and int(rd) - 1 in att:
                d_srv = att[int(rd)] - att[int(rd) - 1]
                if d_srv != 0 and cur != prev:
                    tot += 1
                    agree += (d_srv > 0) == (cur > prev)
        if tot >= 3:
            t = (f"<b>Attacker feedback.</b> The attacker's own signal ({_e(src)} source) moved in the same direction as the server accuracy "
                 f"in {agree} of {tot} rounds")
            if src == "client":
                t += (". With the client source the attacker only sees how its own clients score the global model on their own local data, "
                      "so it can differ from the real damage. That is part of the information limit this setting is meant to model")
            bullets.append(t + ".")
        if len(rounds) < 20:
            meaning.append(f"With only {len(rounds)} rounds the bandit tries each attack a handful of times, so these runs show how it behaves early on, "
                           "not where it would settle.")

    # 6. execution and health
    ex = _csv(s / "round_execution.csv")
    if ex:
        gaps = [r for r in ex if (_f(r.get("executed")) is not None and _f(r.get("designated_malicious")) is not None
                                  and _f(r.get("executed")) < _f(r.get("designated_malicious")))]
        errs = [r for r in ex if (_f(r.get("num_replies_error")) or 0) > 0]
        if gaps or errs:
            bullets.append(f"<b>Execution.</b> The attack did not run on every designated client in {len(gaps)} round(s) and {len(errs)} round(s) had client errors. "
                           "See summaries/round_execution.csv; the damage figure may understate the attack.")

    # what it might mean (hedged)
    if drop is not None:
        if drop >= DAMAGE_PP and share_note is not None and 0.8 <= share_note <= 1.25:
            meaning.append(f"Candidate observation: the attack lowered accuracy by {drop:.1f} points while {_e(strategy)} gave the malicious clients roughly their proportional share. "
                           "A possible reading is that this defense's filtering or weighting did not reduce their influence here. This run alone cannot show why.")
        elif drop >= DAMAGE_PP and share_note is not None and share_note < 0.8:
            meaning.append(f"Candidate observation: the damage happened even though {_e(strategy)} reduced the malicious clients' weight or share, "
                           "so attackers with less influence still hurt the model. Checking the intensity and the data attacks is the next step.")
        elif drop >= DAMAGE_PP and share_note is not None and share_note > 1.25 and any(a in counts for a in ("alie", "mean_shift")):
            meaning.append(f"Candidate observation: {_e(strategy)} gave the malicious clients more than their proportional share while accuracy fell {drop:.1f} points. "
                           "That is consistent with attacks designed to sit close to the honest updates (ALIE and mean shift are), but this run does not test that explanation.")
        elif drop < SMALL_PP:
            extra = (" Note the malicious clients still received more than their proportional share, so the final result alone may understate how exposed the defense was; check the per-round gap."
                     if share_note is not None and share_note > 1.25 else "")
            meaning.append("The defense held up against this attacker by the final round, within the noise of one seed." + extra)
    if adaptive:
        meaning.append("To tell whether adaptive selection added anything, compare against fixed-attack runs of each attack the bandit could choose (the same defense, data and seed).")
    meaning.append(f"Evidence level: {seeds_in_experiment} seed(s), {len(rounds)} rounds. Conclusions about a defense need 3 or more seeds, longer runs, an IID control and a comparison with the literature.")

    items = "".join(f"<li>{b}</li>" for b in bullets)
    mean_items = "".join(f"<li>{x}</li>" for x in meaning)
    return (f"<div class='card'><b>{_e(label)}</b><ul>{items}</ul>"
            f"<div class='muted'><b>What this might mean</b><ul>{mean_items}</ul></div></div>")


# ---------------------------------------------------------------- whole experiment
def analysis_section(root: Path, rows: List[Dict[str, Any]]) -> str:
    ok = [r for r in rows if r.get("status") == "ok"]
    base_by_key = {r["combo_key"]: r for r in ok if r.get("kind") == "baseline"}
    seeds = len({r.get("seed") for r in ok})
    cards: List[str] = []
    for r in ok:
        if r.get("kind") != "attacked":
            continue
        b = base_by_key.get(r.get("combo_key"))
        cards.append(analyse_attacked(root / r["folder"], root / b["folder"] if b else None, r["strategy"],
                                      f"{r['attack']} against {r['strategy']} (seed {r['seed']})", seeds))
    problems = []
    for r in ok:
        if r.get("kind") == "baseline":
            p = baseline_problems(root / r["folder"])
            if p:
                problems.append(f"<li><b>{_e(r['strategy'])} clean baseline (seed {r['seed']}):</b> " + "; ".join(p) + ".</li>")
    if not cards and not problems:
        return ""
    out = ("<h2>Analysis of this experiment</h2><p class='muted'>Written automatically from the run files by fixed rules (no model call). "
           "These are candidate observations from small runs, not confirmed findings.</p>" + "".join(cards))
    if problems:
        out += ("<div class='card'><b>Problems with the clean baselines</b> (these affect how far the attacked numbers can be trusted)"
                f"<ul>{''.join(problems)}</ul></div>")
    return out
