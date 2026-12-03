#!/usr/bin/env python3
"""
Build the preliminary-results figure set from the audited sep16 sweep.

SOURCE OF TRUTH: /Users/adrianpena/sep16sweeps (via audit CSVs + raw trajectories).
Reads ONLY the audit CSVs produced by audit_sep16sweeps.py (experiment_audit.csv,
fixed_attack_matrix.csv, mab_arm_summary.csv, multi_metric_summary.csv) plus the
raw per-round trajectories referenced by each run's source_path. No experimental
number is hardcoded; every plotted value is aggregated here from those files.

VALID DEFENSE SET (exactly six). Bulyan and FLTrust are BROKEN and are excluded
everywhere -- not plotted, averaged, tabulated, or shown as zeros:
    Multi-Krum, Trimmed Mean, FedMedian, FLRAM, FoolsGold, MAB-RFL

Design: round-based line graphs, small multiples, heatmaps and comparison
matrices. No jittered/beeswarm seed dots -- seed variability appears as thin
per-seed trajectories under a thicker aggregate.

Outputs:
  figures/preliminary_results/fig_*.pdf  (vector, for the paper)
  figures/preliminary_results/fig_*.png  (raster previews)
  analysis/preliminary_results/figure_data_summary.csv  (values behind each figure)
"""
import csv, os, math
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
FIGDIR = os.path.join(REPO, "figures", "preliminary_results")
os.makedirs(FIGDIR, exist_ok=True)

# ----------------------------------------------------------- valid set / style
DEF_ORDER = ["multikrum", "fedtrimmedavg", "fedmedian", "flram", "foolsgold", "mab-rfl"]
DEF_LABEL = {"multikrum": "Multi-Krum", "fedtrimmedavg": "Trimmed Mean",
             "fedmedian": "FedMedian", "flram": "FLRAM", "foolsgold": "FoolsGold",
             "mab-rfl": "MAB-RFL"}
EXCLUDE = {"bulyan", "fltrust"}          # broken -> excluded everywhere
ATT_ORDER = ["gaussian_noise", "sign_flip", "label_flip", "backdoor", "alie", "mean_shift"]
ATT_LABEL = {"gaussian_noise": "Gaussian", "sign_flip": "Sign-flip", "label_flip": "Label-flip",
             "backdoor": "Backdoor", "alie": "ALIE", "mean_shift": "Mean-shift"}
ATT_SHORT = {"gaussian_noise": "Gau", "sign_flip": "SF", "label_flip": "LF",
             "backdoor": "BD", "alie": "ALIE", "mean_shift": "MS"}
SCHED = ["sticky", "random", "churn"]
SCHED_LABEL = {"sticky": "Sticky", "random": "Random", "churn": "Churn"}
# Okabe-Ito colorblind-safe
OK = {"gray": "#999999", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
      "yellow": "#F0E442", "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7",
      "black": "#000000"}
SCHED_C = {"sticky": OK["blue"], "random": OK["green"], "churn": OK["purple"]}
ARM_C = {"gaussian_noise": OK["gray"], "sign_flip": OK["blue"], "label_flip": OK["green"],
         "backdoor": OK["orange"], "alie": OK["vermillion"], "mean_shift": OK["purple"]}
SEED_C = {"1337": OK["vermillion"], "42": OK["blue"], "2024": OK["green"]}
CLEAN_C, FIXED_C = OK["black"], OK["vermillion"]
CHANCE = 100.0 / 62
COL1, COL2 = 3.5, 7.16   # IEEE single / double column width (inches)

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
    "axes.axisbelow": True, "figure.dpi": 150, "savefig.bbox": "tight",
    "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans",
})

# ------------------------------------------------------------------- load
def load(fn):
    with open(os.path.join(HERE, fn)) as f:
        return list(csv.DictReader(f))

def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None

audit = load("experiment_audit.csv")
valid = [r for r in audit if r["valid"] == "True" and r["defense"] not in EXCLUDE]
USABLE = [d for d in DEF_ORDER if any(v["defense"] == d and v["run_type"] == "fixed" for v in valid)]
assert set(USABLE) == set(DEF_ORDER), f"defense coverage mismatch: {USABLE}"

def rows_for(defense, run_type=None, schedule=None, attack=None):
    out = []
    for r in valid:
        if r["defense"] != defense:
            continue
        if run_type and r["run_type"] != run_type:
            continue
        if schedule is not None and r["cohort_schedule"] != schedule:
            continue
        if attack is not None and r["fixed_attack"] != attack:
            continue
        out.append(r)
    return out

def mean_of(rows, key, scale=1.0):
    vals = [fnum(r[key]) * scale for r in rows if fnum(r[key]) is not None]
    return (sum(vals) / len(vals)) if vals else None

def baseline_acc(defense):
    return mean_of(rows_for(defense, "baseline"), "final_accuracy")

def fixed_drop(defense, attack):
    """mean acc_drop_pp for a fixed attack, over seeds (None if unavailable)."""
    return mean_of(rows_for(defense, "fixed", attack=attack), "acc_drop_pp")

def mab_drop(defense, schedule):
    return mean_of(rows_for(defense, "mab", schedule=schedule), "acc_drop_pp")

def strongest_fixed(defense):
    """attack with largest mean acc_drop_pp (empirically strongest fixed attacker)."""
    best, bv = None, -1e9
    for a in ATT_ORDER:
        d = fixed_drop(defense, a)
        if d is not None and d > bv:
            bv, best = d, a
    return best, bv

def worst_mab_schedule(defense):
    best, bv = None, -1e9
    for s in SCHED:
        d = mab_drop(defense, s)
        if d is not None and d > bv:
            bv, best = d, s
    return best, bv

def read_series(source_path, metric="accuracy"):
    p = os.path.join(source_path, "metrics", f"evaluate_server__{metric}.csv")
    if not os.path.exists(p):
        return [], []
    xs, ys = [], []
    with open(p) as f:
        rr = csv.DictReader(f)
        cols = rr.fieldnames
        rc = "round" if "round" in cols else cols[0]
        vc = "value" if "value" in cols else cols[-1]
        for row in rr:
            try:
                xs.append(int(float(row[rc]))); ys.append(float(row[vc]))
            except (ValueError, KeyError):
                pass
    return xs, ys

def seed_aggregate(rows, metric="accuracy", scale=100.0):
    """Return (per_seed=[(seed,xs,ys)], agg_x, agg_y_mean) aligning seeds by round."""
    per_seed, byround = [], defaultdict(list)
    for r in sorted(rows, key=lambda r: r["seed"]):
        xs, ys = read_series(r["source_path"], metric)
        if not xs:
            continue
        ys = [y * scale for y in ys]
        per_seed.append((r["seed"], xs, ys))
        for x, y in zip(xs, ys):
            byround[x].append(y)
    if not byround:
        return per_seed, [], []
    ax = sorted(byround)
    ay = [sum(byround[x]) / len(byround[x]) for x in ax]
    return per_seed, ax, ay

def timeline_seq(source_path):
    p = os.path.join(source_path, "summaries", "attack_timeline.csv")
    if not os.path.exists(p):
        return []
    seq = []
    with open(p) as f:
        for row in csv.DictReader(f):
            a = row.get("attack_name", "").strip()
            if a and a != "-":
                seq.append((int(float(row["round"])), a))
    seq.sort()
    return seq

def reward_series(source_path):
    """(rounds, selected-arm reward per round) from adaptive_bandit_state.csv."""
    p = os.path.join(source_path, "summaries", "adaptive_bandit_state.csv")
    if not os.path.exists(p):
        return [], []
    xs, ys = [], []
    with open(p) as f:
        for row in csv.DictReader(f):
            try:
                if int(float(row.get("selected_this_round", 0))) == 1:
                    xs.append(int(float(row["round"]))); ys.append(float(row["reward"]))
            except (ValueError, KeyError):
                pass
    order = np.argsort(xs)
    return [xs[i] for i in order], [ys[i] for i in order]

def rolling(xs, ys, w):
    out = []
    for i in range(len(ys)):
        lo = max(0, i - w + 1)
        seg = ys[lo:i + 1]
        out.append(sum(seg) / len(seg))
    return xs, out

def pick_median_seed(rows):
    rs = [r for r in rows if fnum(r["final_accuracy"]) is not None]
    if not rs:
        return None
    rs.sort(key=lambda r: fnum(r["final_accuracy"]))
    return rs[len(rs) // 2]

DATA_SUMMARY = []
def rec(fig, defense, metric, condition, value, n):
    DATA_SUMMARY.append({"figure": fig, "defense": defense, "metric": metric,
                         "condition": condition,
                         "value": ("" if value is None else round(value, 4)), "n": n})

def save(fig, name):
    fig.savefig(os.path.join(FIGDIR, name + ".pdf"))
    fig.savefig(os.path.join(FIGDIR, name + ".png"), dpi=200)
    plt.close(fig)
    print("  wrote", name)

print("Valid defenses:", USABLE)

# =====================================================================
# FIG 1  LANDSCAPE  -- fixed attacks vs MAB schedules, common drop scale
# =====================================================================
def fig_landscape():
    cols = ATT_ORDER + SCHED                    # 6 fixed | 3 MAB
    col_lab = [ATT_LABEL[a] for a in ATT_ORDER] + [SCHED_LABEL[s] for s in SCHED]
    M = np.full((len(USABLE), len(cols)), np.nan)
    for i, d in enumerate(USABLE):
        for j, a in enumerate(ATT_ORDER):
            v = fixed_drop(d, a)
            if v is not None:
                M[i, j] = v; rec("landscape", d, "acc_drop_pp", "fixed:" + a, v,
                                 len(rows_for(d, "fixed", attack=a)))
        for k, s in enumerate(SCHED):
            v = mab_drop(d, s)
            if v is not None:
                M[i, len(ATT_ORDER) + k] = v
                rec("landscape", d, "acc_drop_pp", "mab:" + s, v, len(rows_for(d, "mab", schedule=s)))
    vmax = np.nanmax(np.abs(M))
    fig, ax = plt.subplots(figsize=(COL2, 2.9))
    im = ax.imshow(M, cmap="RdBu_r", aspect="auto", vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(col_lab, rotation=35, ha="right")
    ax.set_yticks(range(len(USABLE))); ax.set_yticklabels([DEF_LABEL[d] for d in USABLE])
    # annotate + outline best fixed and best MAB per row
    for i in range(len(USABLE)):
        for j in range(len(cols)):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=6.5,
                        color="white" if abs(M[i, j]) > vmax * 0.55 else "black")
        fixed_row = M[i, :len(ATT_ORDER)]
        mab_row = M[i, len(ATT_ORDER):]
        if not np.all(np.isnan(fixed_row)):
            jf = int(np.nanargmax(fixed_row))
            ax.add_patch(Rectangle((jf - 0.5, i - 0.5), 1, 1, fill=False,
                                   edgecolor=OK["black"], lw=2.0))
        if not np.all(np.isnan(mab_row)):
            jm = len(ATT_ORDER) + int(np.nanargmax(mab_row))
            ax.add_patch(Rectangle((jm - 0.5, i - 0.5), 1, 1, fill=False,
                                   edgecolor=OK["green"], lw=2.0, linestyle=(0, (2, 1))))
    ax.axvline(len(ATT_ORDER) - 0.5, color="black", lw=1.6)      # fixed | MAB divider
    ax.text((len(ATT_ORDER) - 1) / 2, -0.9, "FIXED ATTACKS", ha="center", fontsize=7.5, fontweight="bold")
    ax.text(len(ATT_ORDER) + 1, -0.9, "ADAPTIVE MAB", ha="center", fontsize=7.5, fontweight="bold")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Accuracy drop vs matched clean baseline (pp)", fontsize=7)
    ax.set_title("")
    save(fig, "fig_landscape")

# =====================================================================
# FIG 2  TEMPORAL  -- 2x3 accuracy over rounds per defense
# =====================================================================
def fig_temporal():
    fig, axes = plt.subplots(2, 3, figsize=(COL2, 4.2), sharex=True, sharey=True)
    for idx, d in enumerate(USABLE):
        ax = axes[idx // 3][idx % 3]
        # clean baseline (aggregate)
        _, bx, by = seed_aggregate(rows_for(d, "baseline"))
        if bx:
            ax.plot(bx, by, color=CLEAN_C, lw=1.8, label="Clean", zorder=6)
        # strongest fixed attack (thin seeds + thick mean)
        sa, _ = strongest_fixed(d)
        ps, fx, fy = seed_aggregate(rows_for(d, "fixed", attack=sa))
        for _, xs, ys in ps:
            ax.plot(xs, ys, color=FIXED_C, lw=0.5, alpha=0.35, zorder=2)
        if fx:
            ax.plot(fx, fy, color=FIXED_C, lw=1.8, label="Strongest Fixed", zorder=5)
            rec("temporal", d, "final_accuracy%", "fixed:" + sa, fy[-1], len(ps))
        # MAB schedules (thin seeds + thick mean)
        for s in SCHED:
            ps, mx, my = seed_aggregate(rows_for(d, "mab", schedule=s))
            for _, xs, ys in ps:
                ax.plot(xs, ys, color=SCHED_C[s], lw=0.5, alpha=0.30, zorder=2)
            if mx:
                ax.plot(mx, my, color=SCHED_C[s], lw=1.5, label=f"MAB {SCHED_LABEL[s]}", zorder=4)
                rec("temporal", d, "final_accuracy%", "mab:" + s, my[-1], len(ps))
        ax.axhline(CHANCE, color="black", ls=":", lw=0.7)
        ax.set_title(DEF_LABEL[d], fontsize=8)
        ax.set_ylim(0, 100)
        if idx % 3 == 0:
            ax.set_ylabel("Accuracy (%)")
        if idx // 3 == 1:
            ax.set_xlabel("Round")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.04),
               frameon=False, columnspacing=1.1, handletextpad=0.4)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    save(fig, "fig_temporal")

# =====================================================================
# FIG 3  ARMS  -- learned post-warmup arm share, 3 aligned schedule panels
# =====================================================================
def arm_matrix(schedule):
    arm = load("mab_arm_summary.csv")
    acc = defaultdict(lambda: defaultdict(list))
    for r in arm:
        if r["defense"] in EXCLUDE or r["cohort_schedule"] != schedule:
            continue
        for a in ATT_ORDER:
            acc[r["defense"]][a].append(fnum(r[f"share_post__{a}"]) or 0.0)
    M = np.full((len(USABLE), len(ATT_ORDER)), np.nan)
    for i, d in enumerate(USABLE):
        for j, a in enumerate(ATT_ORDER):
            if acc[d][a]:
                M[i, j] = sum(acc[d][a]) / len(acc[d][a])
    return M

def fig_arms():
    mats = {s: arm_matrix(s) for s in SCHED}
    vmax = max(np.nanmax(m) for m in mats.values())
    fig, axes = plt.subplots(1, 3, figsize=(COL2, 2.9), sharey=True,
                             gridspec_kw={"wspace": 0.12})
    for k, s in enumerate(SCHED):
        ax = axes[k]; M = mats[s]
        im = ax.imshow(M, cmap="Purples", aspect="auto", vmin=0, vmax=vmax)
        ax.set_xticks(range(len(ATT_ORDER)))
        ax.set_xticklabels([ATT_LABEL[a] for a in ATT_ORDER], rotation=40, ha="right", fontsize=6.5)
        ax.set_title(f"({chr(97+k)}) {SCHED_LABEL[s]}", fontsize=8)
        if k == 0:
            ax.set_yticks(range(len(USABLE))); ax.set_yticklabels([DEF_LABEL[d] for d in USABLE])
        for i, d in enumerate(USABLE):
            sa, _ = strongest_fixed(d)
            ja = ATT_ORDER.index(sa)
            ax.add_patch(Rectangle((ja - 0.5, i - 0.5), 1, 1, fill=False,
                                   edgecolor=OK["vermillion"], lw=1.8))
            for j in range(len(ATT_ORDER)):
                if not np.isnan(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=5.5,
                            color="white" if M[i, j] > vmax * 0.6 else "black")
                    rec("arms", d, "postwarmup_share", f"{s}:{ATT_ORDER[j]}", M[i, j], 1)
    cb = fig.colorbar(im, ax=axes, fraction=0.03, pad=0.02)
    cb.set_label("Post-warmup selection share", fontsize=7)
    fig.text(0.5, 1.0, "red box = empirically strongest fixed attack for that defense",
             ha="center", fontsize=6.2, color=OK["gray"])
    save(fig, "fig_arms")

# =====================================================================
# FIG 4  MULTIMETRIC  -- F1 / recall / loss over rounds (accuracy is in fig_temporal)
# =====================================================================
def fig_multimetric():
    panels = [("f1_macro", "Macro-F1 (%)", 100.0, (0, 100)),
              ("recall_macro", "Macro-recall (%)", 100.0, (0, 100)),
              ("loss", "Test loss (nats)", 1.0, None)]
    fig, axes = plt.subplots(len(USABLE), 3, figsize=(COL2, 6.6), sharex=True)
    for i, d in enumerate(USABLE):
        sa, _ = strongest_fixed(d)
        ws, _ = worst_mab_schedule(d)
        for j, (metric, ylab, scale, ylim) in enumerate(panels):
            ax = axes[i][j]
            _, bx, by = seed_aggregate(rows_for(d, "baseline"), metric, scale)
            if bx:
                ax.plot(bx, by, color=CLEAN_C, lw=1.5, label="Clean")
            _, fx, fy = seed_aggregate(rows_for(d, "fixed", attack=sa), metric, scale)
            if fx:
                ax.plot(fx, fy, color=FIXED_C, lw=1.4, label=f"Fixed {ATT_LABEL[sa]}")
            _, mx, my = seed_aggregate(rows_for(d, "mab", schedule=ws), metric, scale)
            if mx:
                ax.plot(mx, my, color=SCHED_C[ws], lw=1.4, label=f"MAB {SCHED_LABEL[ws]}")
                rec("multimetric", d, metric, "mab:" + ws, my[-1], 1)
            if ylim:
                ax.set_ylim(*ylim)
            if i == 0:
                ax.set_title(ylab, fontsize=8)
            if j == 0:
                ax.set_ylabel(DEF_LABEL[d], fontsize=7.5)
            if i == len(USABLE) - 1:
                ax.set_xlabel("Round")
    handles, labels = [], []
    # build a compact shared legend (clean/fixed generic + 3 schedule colors)
    from matplotlib.lines import Line2D
    leg = [Line2D([0], [0], color=CLEAN_C, lw=1.6, label="Clean baseline"),
           Line2D([0], [0], color=FIXED_C, lw=1.6, label="Strongest fixed attack"),
           Line2D([0], [0], color=SCHED_C["sticky"], lw=1.6, label="MAB sticky"),
           Line2D([0], [0], color=SCHED_C["random"], lw=1.6, label="MAB random"),
           Line2D([0], [0], color=SCHED_C["churn"], lw=1.6, label="MAB churn")]
    fig.legend(handles=leg, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.02),
               frameon=False, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    save(fig, "fig_multimetric")

# =====================================================================
# FIG 5  BACKDOOR ASR  -- ASR over rounds, fixed backdoor vs MAB, per defense
# =====================================================================
def fig_backdoor():
    fig, axes = plt.subplots(2, 3, figsize=(COL2, 4.0), sharex=True, sharey=True)
    for idx, d in enumerate(USABLE):
        ax = axes[idx // 3][idx % 3]
        _, fx, fy = seed_aggregate(rows_for(d, "fixed", attack="backdoor"), "backdoor_asr", 100.0)
        if fx:
            ax.plot(fx, fy, color=FIXED_C, lw=1.7, label="Fixed backdoor")
            rec("backdoor", d, "asr%", "fixed_backdoor", fy[-1], 1)
        for s in SCHED:
            _, mx, my = seed_aggregate(rows_for(d, "mab", schedule=s), "backdoor_asr", 100.0)
            if mx:
                ax.plot(mx, my, color=SCHED_C[s], lw=1.2, label=f"MAB {SCHED_LABEL[s]}")
                rec("backdoor", d, "asr%", "mab:" + s, my[-1], 1)
        ax.set_title(DEF_LABEL[d], fontsize=8)
        ax.set_ylim(0, 50)
        if idx % 3 == 0:
            ax.set_ylabel("Backdoor ASR (%)")
        if idx // 3 == 1:
            ax.set_xlabel("Round")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.04),
               frameon=False, columnspacing=1.1)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    save(fig, "fig_backdoor")

# =====================================================================
# FIG 6  CASE STUDIES  -- feedback loop: arm share / reward / accuracy
# =====================================================================
CASES = [
    ("multikrum", "sticky", "Rediscovery"),      # dominant sign-flip == strongest fixed
    ("foolsgold", "random", "Adaptive gain"),    # dominant mean-shift; strongest schedule, beats best-fixed
    ("mab-rfl",   "churn",  "Learning failure"), # never concentrates on backdoor (strongest fixed)
]
def fig_cases():
    fig, axes = plt.subplots(3, 3, figsize=(COL2, 5.4), sharex=True)
    for c, (d, s, tag) in enumerate(CASES):
        rrows = rows_for(d, "mab", schedule=s)
        r = pick_median_seed(rrows)
        sa, _ = strongest_fixed(d)
        seq = timeline_seq(r["source_path"]) if r else []
        rounds = [rd for rd, _ in seq]
        # (top) rolling arm-selection share, window 8
        axt = axes[0][c]
        w = 8
        for a in ATT_ORDER:
            ind = [1.0 if nm == a else 0.0 for _, nm in seq]
            _, rs = rolling(rounds, ind, w)
            axt.plot(rounds, rs, color=ARM_C[a], lw=1.3 if a == sa else 0.9,
                     label=ATT_LABEL[a], alpha=0.95 if a == sa else 0.7)
        axt.set_ylim(0, 1)
        axt.set_title(f"{DEF_LABEL[d]} · {SCHED_LABEL[s]}\n{tag}", fontsize=7.5)
        if c == 0:
            axt.set_ylabel("Arm share\n(8-round roll)", fontsize=7)
        # (mid) selected-arm reward, raw + rolling mean
        axm = axes[1][c]
        rx, ry = reward_series(r["source_path"])
        if rx:
            axm.plot(rx, ry, color=OK["gray"], lw=0.6, alpha=0.7)
            _, rr = rolling(rx, ry, w)
            axm.plot(rx, rr, color=OK["black"], lw=1.4)
        axm.axhline(0, color="black", lw=0.6, ls=":")
        if c == 0:
            axm.set_ylabel("Selected-arm\nreward", fontsize=7)
        # (bottom) accuracy trajectory vs clean baseline
        axb = axes[2][c]
        xs, ys = read_series(r["source_path"])
        axb.plot(xs, [y * 100 for y in ys], color=SCHED_C[s], lw=1.5, label="MAB run")
        bm = baseline_acc(d)
        if bm is not None:
            axb.axhline(bm * 100, color=CLEAN_C, ls="--", lw=1.0, label="Clean")
        axb.axhline(CHANCE, color="black", ls=":", lw=0.7)
        axb.set_ylim(0, 100)
        axb.set_xlabel("Round")
        if c == 0:
            axb.set_ylabel("Accuracy (%)", fontsize=7)
        rec("cases", d, "final_accuracy%", f"{s}:seed{r['seed']}", ys[-1] * 100 if ys else None, 1)
    # arm legend (shared, top row)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=6, loc="upper center", bbox_to_anchor=(0.5, 1.03),
               frameon=False, columnspacing=0.9, handletextpad=0.3, fontsize=6.5)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, "fig_cases")

for fn in (fig_landscape, fig_temporal, fig_arms, fig_multimetric, fig_backdoor, fig_cases):
    fn()

with open(os.path.join(HERE, "figure_data_summary.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["figure", "defense", "metric", "condition", "value", "n"])
    w.writeheader()
    for r in DATA_SUMMARY:
        w.writerow(r)
print("wrote figure_data_summary.csv rows=", len(DATA_SUMMARY))
