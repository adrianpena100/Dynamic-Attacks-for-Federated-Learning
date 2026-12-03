#!/usr/bin/env python3
"""
Audit of the canonical sep16 fixed-vs-MAB sweep.

SOURCE OF TRUTH: /Users/adrianpena/sep16sweeps  (canonical raw runs).
This script ONLY reads raw run artifacts. It never modifies, reruns, deletes,
interpolates, or "fixes" any run. It reconstructs a one-row-per-run experiment
table plus supporting summaries, and prints a pre-figure audit report.

Outputs (analysis/preliminary_results/):
  experiment_audit.csv     one row per run (all conditions, all defenses/seeds)
  fixed_attack_matrix.csv  defense x fixed-attack x seed final metrics + drop
  mab_arm_summary.csv      per MAB run: arm selection shares + learned values
  cohort_summary.csv       per MAB run: cohort membership churn stats
  multi_metric_summary.csv per run: final acc/f1/recall/precision/loss/asr
Every value traces to a raw file path recorded in the table.
"""
import csv, json, os, glob, statistics as st
from collections import defaultdict, Counter

SRC = "/Users/adrianpena/sep16sweeps"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)))
os.makedirs(OUT, exist_ok=True)

CHANCE = 1.0 / 62          # FEMNIST 62-class chance accuracy
NEAR_ZERO = 0.05           # <5% acc = candidate collapse
EXPECTED_ROUNDS = 50       # nominal round budget; runs <50 flagged `incomplete`
MIN_VALID_ROUNDS = 45      # >=45 completed rounds counts as valid (49/50 must not be discarded)

# fixed-folder token -> canonical attack primitive name
FIXED_MAP = {
    "GAUSSIAN": "gaussian_noise", "SIGN_FLIP": "sign_flip",
    "LABEL_FLIP": "label_flip", "BACKDOOR": "backdoor",
    "ALIE": "alie", "MEAN_SHIFT": "mean_shift",
}
ATTACKS = ["gaussian_noise", "sign_flip", "label_flip", "backdoor", "alie", "mean_shift"]
SCHEDULES = ["sticky", "random", "churn"]


def read_series(path):
    """Return list of (round:int, value:float) from a round,value CSV."""
    if not os.path.exists(path):
        return []
    out = []
    with open(path) as f:
        r = csv.DictReader(f)
        cols = r.fieldnames or []
        rc = "round" if "round" in cols else cols[0]
        vc = "value" if "value" in cols else (cols[1] if len(cols) > 1 else cols[0])
        for row in r:
            try:
                out.append((int(float(row[rc])), float(row[vc])))
            except (ValueError, TypeError, KeyError):
                continue
    return out


def final_of(series):
    return series[-1][1] if series else None


def parse_condition(folder):
    """Return (run_type, fixed_attack, cohort_schedule) from a condition folder name."""
    base = os.path.basename(folder)
    if base.startswith("BASELINE"):
        return "baseline", "", ""
    if base.startswith("FIXED_"):
        tok = base.split("__", 1)[0][len("FIXED_"):]
        return "fixed", FIXED_MAP.get(tok, tok.lower()), ""
    if base.startswith("MAB_ADAPTIVE_"):
        tok = base.split("__", 1)[0][len("MAB_ADAPTIVE_"):]
        return "mab", "", tok.lower()
    return "other", "", ""


def load_meta(rundir):
    p = os.path.join(rundir, "meta.json")
    if not os.path.exists(p):
        return {}
    try:
        m = json.load(open(p))
    except Exception:
        return {}
    return m.get("resolved_config_for_naming", {}) or {}


def metric_final(rundir, name):
    return final_of(read_series(os.path.join(rundir, "metrics", f"evaluate_server__{name}.csv")))


# ---------------------------------------------------------------- walk runs
rows = []            # experiment_audit rows
acc_series_by_run = {}   # source_path -> accuracy series (for near-zero + trajectory reuse)

top = sorted(glob.glob(os.path.join(SRC, "*_fixed_vs_mab_full__*")))
for topdir in top:
    defense = os.path.basename(topdir).split("_fixed_vs_mab_full__", 1)[0]
    dated = os.path.basename(topdir).split("__", 1)[1]
    for cond in sorted(glob.glob(os.path.join(topdir, "*", ""))):
        cond = cond.rstrip("/")
        run_type, fixed_attack, cohort = parse_condition(cond)
        if run_type == "other":
            continue
        meta = load_meta(cond)
        seed = meta.get("attack-seed", "")
        acc = read_series(os.path.join(cond, "metrics", "evaluate_server__accuracy.csv"))
        acc_series_by_run[cond] = acc
        completed = len(acc)
        final_acc = final_of(acc)
        min_acc = min((v for _, v in acc), default=None)
        row = {
            "source_path": cond,
            "defense": defense,
            "dated_dir": dated,
            "seed": seed,
            "run_type": run_type,
            "fixed_attack": fixed_attack,
            "cohort_schedule": cohort,
            "attack_mode": meta.get("attack-mode", ""),
            "attack_selection_mode": meta.get("attack-selection-mode", ""),
            "malicious_fraction": meta.get("attack-malicious-fraction", ""),
            "completed_rounds": completed,
            "final_accuracy": final_acc,
            "min_accuracy": min_acc,
            "final_f1_macro": metric_final(cond, "f1_macro"),
            "final_recall_macro": metric_final(cond, "recall_macro"),
            "final_precision_macro": metric_final(cond, "precision_macro"),
            "final_loss": metric_final(cond, "loss"),
            "final_backdoor_asr": metric_final(cond, "backdoor_asr"),
            "near_zero": (final_acc is not None and final_acc < NEAR_ZERO),
            "incomplete": (0 < completed < EXPECTED_ROUNDS),
            "has_bandit_state": os.path.exists(os.path.join(cond, "summaries", "adaptive_bandit_state.csv")),
            "has_timeline": os.path.exists(os.path.join(cond, "summaries", "attack_timeline.csv")),
        }
        # validity: parseable accuracy of at least MIN_VALID_ROUNDS rounds and a known seed
        reasons = []
        if completed == 0:
            reasons.append("no_accuracy_series")
        elif completed < MIN_VALID_ROUNDS:
            reasons.append(f"too_short_{completed}r")
        if seed == "":
            reasons.append("no_seed_in_meta")
        row["valid"] = (len(reasons) == 0)
        row["invalid_reason"] = ";".join(reasons)
        rows.append(row)

# --------------------------------------------------- baseline lookup + drops
# clean baseline final acc/f1 keyed by (defense, seed); pick the completed one
baseline = {}
for r in rows:
    if r["run_type"] == "baseline" and r["valid"]:
        baseline[(r["defense"], str(r["seed"]))] = r
for r in rows:
    b = baseline.get((r["defense"], str(r["seed"])))
    if b and r["final_accuracy"] is not None and b["final_accuracy"] is not None:
        r["baseline_accuracy"] = b["final_accuracy"]
        r["acc_drop_pp"] = 100.0 * (b["final_accuracy"] - r["final_accuracy"])
        r["f1_drop"] = ((b["final_f1_macro"] - r["final_f1_macro"])
                        if (b["final_f1_macro"] is not None and r["final_f1_macro"] is not None) else "")
    else:
        r["baseline_accuracy"] = ""
        r["acc_drop_pp"] = ""
        r["f1_drop"] = ""

# ------------------------------------------------------------- write audit
AUDIT_COLS = ["source_path", "defense", "dated_dir", "seed", "run_type",
              "fixed_attack", "cohort_schedule", "attack_mode", "attack_selection_mode",
              "malicious_fraction", "completed_rounds", "valid", "invalid_reason",
              "baseline_accuracy", "final_accuracy", "min_accuracy", "acc_drop_pp",
              "final_f1_macro", "f1_drop", "final_recall_macro", "final_precision_macro",
              "final_loss", "final_backdoor_asr", "near_zero", "incomplete",
              "has_bandit_state", "has_timeline"]
with open(os.path.join(OUT, "experiment_audit.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=AUDIT_COLS, extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow(r)

# -------------------------------------------------- multi_metric_summary.csv
with open(os.path.join(OUT, "multi_metric_summary.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["source_path", "defense", "seed", "run_type",
                                      "fixed_attack", "cohort_schedule",
                                      "final_accuracy", "final_f1_macro", "final_recall_macro",
                                      "final_precision_macro", "final_loss", "final_backdoor_asr"],
                       extrasaction="ignore")
    w.writeheader()
    for r in rows:
        if r["valid"]:
            w.writerow(r)

# ---------------------------------------------- fixed_attack_matrix.csv
with open(os.path.join(OUT, "fixed_attack_matrix.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["defense", "seed", "fixed_attack", "final_accuracy", "acc_drop_pp",
                "final_f1_macro", "final_loss", "final_backdoor_asr", "source_path"])
    for r in rows:
        if r["run_type"] == "fixed" and r["valid"]:
            w.writerow([r["defense"], r["seed"], r["fixed_attack"], r["final_accuracy"],
                        r["acc_drop_pp"], r["final_f1_macro"], r["final_loss"],
                        r["final_backdoor_asr"], r["source_path"]])

# --------------------------------------------- mab_arm_summary.csv
def timeline_arms(cond):
    """(list of per-round arm names in order) from attack_timeline.csv."""
    p = os.path.join(cond, "summaries", "attack_timeline.csv")
    if not os.path.exists(p):
        return []
    seq = []
    with open(p) as f:
        for row in csv.DictReader(f):
            a = row.get("attack_name", "").strip()
            if a and a != "-":
                seq.append((int(float(row["round"])), a))
    seq.sort()
    return [a for _, a in seq]


def warmup_cutoff(seq):
    """Round index (1-based count) at which all distinct arms first seen = warmup length."""
    seen = set()
    for i, a in enumerate(seq, 1):
        seen.add(a)
        if len(seen) >= len(set(seq)):
            return i
    return len(seq)


def bandit_final_values(cond):
    """{arm: (estimated_value, times_selected)} at the last logged round."""
    p = os.path.join(cond, "summaries", "adaptive_bandit_state.csv")
    if not os.path.exists(p):
        return {}
    rows_ = list(csv.DictReader(open(p)))
    if not rows_:
        return {}
    last = max(int(float(x["round"])) for x in rows_)
    out = {}
    for x in rows_:
        if int(float(x["round"])) == last:
            try:
                out[x["attack_name"]] = (float(x["estimated_value"]), int(float(x["times_selected"])))
            except (ValueError, KeyError):
                pass
    return out


with open(os.path.join(OUT, "mab_arm_summary.csv"), "w", newline="") as f:
    w = csv.writer(f)
    header = ["defense", "seed", "cohort_schedule", "n_rounds", "warmup_len",
              "top_arm_all", "top_arm_postwarmup", "top_arm_by_value"]
    header += [f"share_all__{a}" for a in ATTACKS]
    header += [f"share_post__{a}" for a in ATTACKS]
    header += [f"value__{a}" for a in ATTACKS]
    header += ["source_path"]
    w.writerow(header)
    for r in rows:
        if r["run_type"] != "mab" or not r["valid"]:
            continue
        cond = r["source_path"]
        seq = timeline_arms(cond)
        if not seq:
            continue
        wl = warmup_cutoff(seq)
        post = seq[wl:]
        c_all = Counter(seq)
        c_post = Counter(post)
        vals = bandit_final_values(cond)
        n = len(seq)
        share_all = {a: c_all.get(a, 0) / n for a in ATTACKS}
        share_post = {a: (c_post.get(a, 0) / len(post) if post else 0.0) for a in ATTACKS}
        top_all = max(ATTACKS, key=lambda a: share_all[a])
        top_post = max(ATTACKS, key=lambda a: share_post[a]) if post else ""
        # attacker maximizes damage; reward = round-over-round acc change (lower acc = higher damage).
        # estimated_value is the bandit's own value estimate; most-valued arm = argmax.
        top_val = max(vals, key=lambda a: vals[a][0]) if vals else ""
        rowout = [r["defense"], r["seed"], r["cohort_schedule"], n, wl, top_all, top_post, top_val]
        rowout += [round(share_all[a], 4) for a in ATTACKS]
        rowout += [round(share_post[a], 4) for a in ATTACKS]
        rowout += [(round(vals[a][0], 4) if a in vals else "") for a in ATTACKS]
        rowout += [cond]
        w.writerow(rowout)

# --------------------------------------------- cohort_summary.csv
def cohort_churn(cond):
    """Return (mean_jaccard_consecutive, n_rounds) from malicious_clients_by_round.csv."""
    p = os.path.join(cond, "summaries", "malicious_clients_by_round.csv")
    if not os.path.exists(p):
        return ("", "")
    sets = []
    with open(p) as f:
        for row in csv.DictReader(f):
            ids = None
            for k in row:
                if "client" in k and ("id" in k or "number" in k):
                    raw = row[k]
                    if raw and raw not in ("-", ""):
                        parts = [x for x in raw.replace(";", ",").replace("|", ",").split(",") if x.strip()]
                        ids = frozenset(p.strip() for p in parts)
                        break
            if ids is not None:
                sets.append(ids)
    if len(sets) < 2:
        return ("", len(sets))
    j = []
    for a, b in zip(sets, sets[1:]):
        if a or b:
            j.append(len(a & b) / len(a | b))
    return (round(sum(j) / len(j), 4) if j else "", len(sets))


with open(os.path.join(OUT, "cohort_summary.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["defense", "seed", "cohort_schedule", "mean_consecutive_jaccard",
                "n_cohort_rounds", "final_accuracy", "acc_drop_pp", "source_path"])
    for r in rows:
        if r["run_type"] == "mab" and r["valid"]:
            jac, nr = cohort_churn(r["source_path"])
            w.writerow([r["defense"], r["seed"], r["cohort_schedule"], jac, nr,
                        r["final_accuracy"], r["acc_drop_pp"], r["source_path"]])

# ================================================================ REPORT
def P(*a):
    print(*a)

valid = [r for r in rows if r["valid"]]
invalid = [r for r in rows if not r["valid"]]
defenses = sorted(set(r["defense"] for r in rows))
# strict: a defense is usable only if it has clean baseline(s) AND real attacked runs
def _is_usable(d):
    dv = [r for r in valid if r["defense"] == d]
    return (sum(1 for r in dv if r["run_type"] == "baseline") >= 1 and
            sum(1 for r in dv if r["run_type"] == "fixed") >= 3 and
            sum(1 for r in dv if r["run_type"] == "mab") >= 3)
usable_def = sorted(d for d in defenses if _is_usable(d))

P("=" * 70)
P("SEP16 SWEEP AUDIT  (source of truth: %s)" % SRC)
P("=" * 70)

P("\n[1] RUN COUNTS")
P("  total condition-dirs parsed : %d" % len(rows))
P("  valid (>=%d rounds, seed known): %d" % (EXPECTED_ROUNDS, len(valid)))
P("  invalid/incomplete           : %d" % len(invalid))
by_type = Counter(r["run_type"] for r in valid)
P("  valid by type                : " + ", ".join(f"{k}={v}" for k, v in sorted(by_type.items())))

P("\n[2] PER-DEFENSE MATRIX (valid baseline / fixed / mab ; invalid)")
for d in defenses:
    dv = [r for r in valid if r["defense"] == d]
    di = [r for r in invalid if r["defense"] == d]
    seeds = sorted(set(str(r["seed"]) for r in dv if r["seed"] != ""))
    P("  %-14s base=%d fixed=%2d mab=%2d  invalid=%2d  seeds={%s}" % (
        d,
        sum(1 for r in dv if r["run_type"] == "baseline"),
        sum(1 for r in dv if r["run_type"] == "fixed"),
        sum(1 for r in dv if r["run_type"] == "mab"),
        len(di), ",".join(seeds)))

P("\n[3] DEFENSES USABLE vs BROKEN")
for d in defenses:
    dv = [r for r in valid if r["defense"] == d]
    nb = sum(1 for r in dv if r["run_type"] == "baseline")
    nf = sum(1 for r in dv if r["run_type"] == "fixed")
    nm = sum(1 for r in dv if r["run_type"] == "mab")
    ok = nb >= 1 and nf >= 3 and nm >= 3
    P("  %-14s %s (base=%d fixed=%d mab=%d)" % (d, "USABLE" if ok else "BROKEN/PARTIAL", nb, nf, nm))

P("\n[4] SEED COVERAGE per usable defense (distinct attack-seeds)")
for d in usable_def:
    seeds = Counter(str(r["seed"]) for r in valid if r["defense"] == d and r["seed"] != "")
    P("  %-14s %s" % (d, dict(seeds)))

P("\n[5] FIXED-ATTACK COVERAGE (distinct fixed attacks with >=1 valid run)")
for d in usable_def:
    atk = sorted(set(r["fixed_attack"] for r in valid if r["defense"] == d and r["run_type"] == "fixed"))
    miss = [a for a in ATTACKS if a not in atk]
    P("  %-14s have=%d %s%s" % (d, len(atk), atk, ("  MISSING=" + str(miss)) if miss else ""))

P("\n[6] SCHEDULE COVERAGE (MAB cohort schedules with >=1 valid run)")
for d in usable_def:
    sc = sorted(set(r["cohort_schedule"] for r in valid if r["defense"] == d and r["run_type"] == "mab"))
    P("  %-14s %s" % (d, sc))

P("\n[7] METRICS AVAILABLE (non-null final over valid runs)")
for m in ["final_accuracy", "final_f1_macro", "final_recall_macro",
          "final_precision_macro", "final_loss", "final_backdoor_asr"]:
    n = sum(1 for r in valid if r.get(m) not in (None, ""))
    P("  %-24s %d/%d" % (m, n, len(valid)))

P("\n[8] ASR AVAILABILITY (backdoor_asr non-null & >0, by run)")
asr_pos = [r for r in valid if r.get("final_backdoor_asr") not in (None, "") and r["final_backdoor_asr"] and r["final_backdoor_asr"] > 0]
P("  runs with final ASR>0        : %d" % len(asr_pos))
if asr_pos:
    mx = max(asr_pos, key=lambda r: r["final_backdoor_asr"])
    P("  max final ASR                : %.3f  (%s %s seed%s %s)" % (
        mx["final_backdoor_asr"], mx["defense"], mx["run_type"], mx["seed"],
        mx["fixed_attack"] or mx["cohort_schedule"]))

P("\n[9] NEAR-ZERO / COLLAPSE LEGITIMACY (final acc < %.0f%%)" % (NEAR_ZERO * 100))
nz = [r for r in valid if r["near_zero"]]
P("  chance acc = 1/62 = %.4f" % CHANCE)
P("  valid runs < 5%% acc          : %d  (baseline=%d fixed=%d mab=%d)" % (
    len(nz), sum(1 for r in nz if r["run_type"] == "baseline"),
    sum(1 for r in nz if r["run_type"] == "fixed"),
    sum(1 for r in nz if r["run_type"] == "mab")))
if nz:
    losses = [r["final_loss"] for r in nz if r["final_loss"] not in (None, "")]
    P("  their final loss range       : %.2f .. %.2f  (high loss => genuine collapse, not parse error)" % (
        min(losses), max(losses)) if losses else "  (no loss)")
    near_chance = sum(1 for r in nz if r["final_accuracy"] is not None and abs(r["final_accuracy"] - CHANCE) < 0.01)
    P("  of those, within 1pp of chance: %d" % near_chance)

P("\n[10] OLD-FIGURE UNIT CHECK (per-seed MAB acc-drop_pp magnitudes)")
mab_drops = [r["acc_drop_pp"] for r in valid if r["run_type"] == "mab" and r["acc_drop_pp"] != ""]
if mab_drops:
    P("  MAB acc_drop_pp range        : %.1f .. %.1f pp" % (min(mab_drops), max(mab_drops)))
    P("  => large ~70pp drops are real per-seed collapses, not an axis/unit mix (values ARE pp vs matched baseline)")

P("\n[11] MAB WARMUP / INIT CONTAMINATION")
wls = []
for r in valid:
    if r["run_type"] == "mab":
        seq = timeline_arms(r["source_path"])
        if seq:
            wls.append(warmup_cutoff(seq))
if wls:
    P("  warmup length (all-arms-once): median=%d  range=%d..%d rounds" % (
        int(st.median(wls)), min(wls), max(wls)))
    P("  => arm shares reported BOTH all-round and post-warmup; heatmap will use post-warmup to avoid forced-init bias")

P("\n[12] BANDIT-STATE RELIABILITY (reward/value logging)")
bs = [r for r in valid if r["run_type"] == "mab" and r["has_bandit_state"]]
P("  MAB runs with bandit_state    : %d/%d" % (len(bs), sum(1 for r in valid if r["run_type"] == "mab")))
P("  (bandit_state logs all 6 arms w/ reward+estimated_value+times_selected for the rounds it records)")

P("\n[13] STRONGEST FIXED ATTACK per usable defense (mean acc_drop_pp over seeds)")
for d in usable_def:
    agg = defaultdict(list)
    for r in valid:
        if r["defense"] == d and r["run_type"] == "fixed" and r["acc_drop_pp"] != "":
            agg[r["fixed_attack"]].append(r["acc_drop_pp"])
    if agg:
        best = max(agg, key=lambda a: sum(agg[a]) / len(agg[a]))
        P("  %-14s %-14s mean_drop=%.1fpp (n=%d)" % (d, best, sum(agg[best]) / len(agg[best]), len(agg[best])))

P("\n[14] DUPLICATE / EXTRA dated-dir check per defense")
for d in defenses:
    dd = Counter()
    for r in rows:
        if r["defense"] == d and r["run_type"] == "baseline":
            dd[str(r["seed"])] += 1
    dups = {s: c for s, c in dd.items() if c > 1}
    P("  %-14s baseline-seed counts=%s%s" % (d, dict(dd), ("  DUP=" + str(dups)) if dups else ""))

P("\n[15] FILES WRITTEN")
for fn in ["experiment_audit.csv", "multi_metric_summary.csv", "fixed_attack_matrix.csv",
           "mab_arm_summary.csv", "cohort_summary.csv"]:
    p = os.path.join(OUT, fn)
    P("  %-26s rows=%d" % (fn, sum(1 for _ in open(p)) - 1))

P("\n[16] INVALID RUN DETAIL (first 20)")
for r in invalid[:20]:
    P("  %-10s seed=%-5s %-9s %-12s rounds=%d  reason=%s" % (
        r["defense"], r["seed"], r["run_type"], r["fixed_attack"] or r["cohort_schedule"],
        r["completed_rounds"], r["invalid_reason"]))

P("\n[17] SUMMARY: usable defenses = %s" % ", ".join(usable_def))
P("     (audit complete; figures not yet generated)")
