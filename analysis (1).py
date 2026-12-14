#!/usr/bin/env python3
"""
Anxiety, baseline activity and susceptibility to activity-based anorexia.

Reproduces every statistic, figure and table reported in the manuscript.

Inputs (place in the same folder as this script):
    Anxiety_data.xlsx   EthoVision EPM export, sheet "Analysis"
    ABA_data.xlsx       sheets "Revolutions ABA day 1-3" and "BW ABA"

Outputs (written to ./output):
    merged_dataset.csv
    fig1B..fig3F, figS1..figS5   (.svg)
    tablesS1-S3_statistics.xlsx

Run:  python analysis.py
"""

import math
import pathlib

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy import stats

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)

SESOI = 0.30                 # smallest correlation of interest, for equivalence tests
ZB = np.arctanh(SESOI)
GREY, DARK = "#8f8f8f", "#1a1a1a"
CMAP = mpl.cm.viridis

# Rats that received leptin on day -7; all others received saline.
# Keyed by batch as recorded in the source files.
LEPTIN = {
    22: [1, 4, 8, 11, 12],
    23: [1, 4, 6, 8, 9, 12],
    24: [2, 4, 5, 7, 9, 12, 13, 14, 15, 18, 22, 24],
    25: [1, 2, 4, 5, 12],
    26: [3, 4, 5, 8, 10, 13, 14, 17, 19, 21, 22],
    27: [4, 5, 6, 9, 11, 16, 17, 18, 22, 23, 24],
    28: [1, 4, 8, 10, 11, 12, 14, 19, 20, 21, 22, 24],
}
# Cannula target per batch in the parent infusion study.
TARGET = {22: "DMH", 23: "VTA", 24: "SN", 25: "SN", 26: "VTA", 27: "LH", 28: "DMH"}


# ----------------------------------------------------------------------------
# 1. Load and merge
# ----------------------------------------------------------------------------

def _num(s):
    return pd.to_numeric(s, errors="coerce")


def load_data():
    """Read both workbooks and return one row per rat."""
    a = pd.read_excel(HERE / "Anxiety_data.xlsx", sheet_name="Analysis", header=None)
    epm = pd.DataFrame({
        "animal": _num(a.iloc[4:, 2]).astype("Int64"),
        "batch": _num(a.iloc[4:, 3]).astype("Int64"),
        "dist": _num(a.iloc[4:, 4]),            # total distance moved
        "oa1_fr": _num(a.iloc[4:, 10]),         # open arm 1: frequency
        "oa1_lat": _num(a.iloc[4:, 12]),        #              latency to first
        "oa1_pct": _num(a.iloc[4:, 13]),        #              duration (%)
        "oa2_fr": _num(a.iloc[4:, 14]),         # open arm 2
        "oa2_lat": _num(a.iloc[4:, 16]),
        "oa2_pct": _num(a.iloc[4:, 17]),
        "ca1_fr": _num(a.iloc[4:, 18]),         # closed arm 1: frequency
        "ca2_fr": _num(a.iloc[4:, 22]),         # closed arm 2: frequency
        "ctr_pct": _num(a.iloc[4:, 29]),        # center: duration (%)
    }).dropna(subset=["animal", "batch"])
    epm["open_pct"] = epm.oa1_pct + epm.oa2_pct
    epm["open_entr"] = epm.oa1_fr + epm.oa2_fr
    epm["closed_entr"] = epm.ca1_fr + epm.ca2_fr
    epm["open_lat"] = epm[["oa1_lat", "oa2_lat"]].min(axis=1)

    r = pd.read_excel(HERE / "ABA_data.xlsx",
                      sheet_name="Revolutions ABA day 1-3", header=None)
    rev = pd.DataFrame({
        "animal": _num(r.iloc[4:, 1]).astype("Int64"),
        "batch": _num(r.iloc[4:, 2]).astype("Int64"),
        "pre_rwa": _num(r.iloc[4:, 3]),
        **{f"rwa{i}": _num(r.iloc[4:, 4 + i]) for i in range(4)},
        **{f"faa{i}": _num(r.iloc[4:, 8 + i]) for i in range(4)},
        "pre_fi": _num(r.iloc[4:, 12]),
        **{f"fi{i}": _num(r.iloc[4:, 13 + i]) for i in range(4)},
    }).dropna(subset=["animal", "batch"])

    b = pd.read_excel(HERE / "ABA_data.xlsx", sheet_name="BW ABA", header=None)
    bw = pd.DataFrame({
        "animal": _num(b.iloc[4:, 1]).astype("Int64"),
        "batch": _num(b.iloc[4:, 2]).astype("Int64"),
        **{f"bw{i}": _num(b.iloc[4:, 4 + i]) for i in range(4)},
    }).dropna(subset=["animal", "batch"])

    # Animal numbers restart in every batch, so the key is (batch, animal).
    d = (rev.merge(bw, on=["animal", "batch"], validate="1:1")
            .merge(epm, on=["animal", "batch"], how="left", validate="1:1"))

    d["target"] = d.batch.map(TARGET)
    leptin = {(bt, an) for bt, lst in LEPTIN.items() for an in lst}
    d["treat"] = ["leptin" if (int(bt), int(an)) in leptin else "saline"
                  for bt, an in d[["batch", "animal"]].to_numpy()]

    d["cum_rwa"] = d[[f"rwa{i}" for i in range(4)]].sum(axis=1)
    d["cum_faa"] = d[[f"faa{i}" for i in range(4)]].sum(axis=1)
    d["cum_fi"] = d[[f"fi{i}" for i in range(4)]].sum(axis=1)
    d["bwloss"] = (d.bw0 - d.bw3) / d.bw0 * 100

    d["susc"] = np.where(d.bwloss > d.bwloss.median(), "More", "Less")
    d["anx"] = np.where(d.open_pct < d.open_pct.median(), "High", "Low")
    d["runner"] = np.where(d.pre_rwa > d.pre_rwa.median(), "High", "Low")

    batches = sorted(d.batch.unique())
    d["bfig"] = d.batch.map({b_: i + 1 for i, b_ in enumerate(batches)})
    return d


# ----------------------------------------------------------------------------
# 2. Statistics
# ----------------------------------------------------------------------------

def partial_spearman(d, xv, yv):
    """Spearman correlation adjusted for cohort and day -7 infusion group.

    Both variables are rank-transformed and regressed on a design matrix of
    cohort dummies and infusion group; the correlation of the residuals is the
    partial coefficient. Returns n, rs, p, CI bounds and the TOST p value.
    """
    s = d[[xv, yv, "batch", "treat"]].dropna()
    rx, ry = stats.rankdata(s[xv]), stats.rankdata(s[yv])
    D = np.column_stack([
        np.ones(len(s)),
        pd.get_dummies(s.batch, drop_first=True).to_numpy(float),
        (s.treat == "leptin").to_numpy(float),
    ])
    ex = rx - D @ np.linalg.lstsq(D, rx, rcond=None)[0]
    ey = ry - D @ np.linalg.lstsq(D, ry, rcond=None)[0]
    n, k = len(s), D.shape[1]
    dfree = n - k - 1
    rho = float(np.corrcoef(ex, ey)[0, 1])
    t = rho * np.sqrt(dfree / (1 - rho ** 2))
    p = 2 * (1 - stats.t.cdf(abs(t), dfree))
    se = 1 / np.sqrt(dfree - 1)
    z = np.arctanh(rho)
    p_eq = max(1 - stats.norm.cdf((z + ZB) / se), stats.norm.cdf((z - ZB) / se))
    return n, rho, p, np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se), p_eq


def ols(y, X):
    """Least squares with standard errors, p values, CIs and R-squared."""
    n, k = X.shape
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ b
    dfree = n - k
    se = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * (resid @ resid / dfree))
    t = b / se
    p = 2 * (1 - stats.t.cdf(np.abs(t), dfree))
    q = stats.t.ppf(.975, dfree)
    r2 = 1 - (resid @ resid) / ((y - y.mean()) @ (y - y.mean()))
    return b, se, p, b - q * se, b + q * se, r2, dfree, resid


def design(d, preds):
    """Standardised predictors plus cohort dummies and infusion group."""
    s = d[preds + ["bwloss", "batch", "treat"]].dropna()
    Z = s[preds].apply(lambda c: (c - c.mean()) / c.std()).to_numpy()
    y = ((s.bwloss - s.bwloss.mean()) / s.bwloss.std()).to_numpy()
    X = np.column_stack([
        np.ones(len(s)), Z,
        (s.treat == "leptin").to_numpy(float)[:, None],
        pd.get_dummies(s.batch, drop_first=True).to_numpy(float),
    ])
    return s, Z, y, X


def vif(Z, i):
    """Variance inflation factor for column i of a standardised matrix."""
    other = np.delete(Z, i, axis=1)
    Xo = np.column_stack([np.ones(len(Z)), other])
    b = np.linalg.lstsq(Xo, Z[:, i], rcond=None)[0]
    r = Z[:, i] - Xo @ b
    r2 = 1 - (r @ r) / ((Z[:, i] - Z[:, i].mean()) @ (Z[:, i] - Z[:, i].mean()))
    return 1 / (1 - r2)


# Predictors tested for moderation by infusion group. Open-arm time and EPM
# distance were measured on day -14, before the day -7 infusion; pre-ABA RWA
# (day -3 to 0) and initial body weight (day 0) were measured after it.
MODERATION_PREDICTORS = ["pre_rwa", "open_pct", "dist", "bw0"]


def partial_spearman_within(d, xv, yv, group):
    """Spearman correlation within one infusion group, adjusted for cohort.

    Same procedure as partial_spearman, but restricted to rats of one infusion
    group, so infusion group is dropped from the design matrix. Returns n, rs,
    p, CI bounds and the residual degrees of freedom used for the Fisher z SE.
    """
    s = d.loc[d.treat == group, [xv, yv, "batch"]].dropna()
    rx, ry = stats.rankdata(s[xv]), stats.rankdata(s[yv])
    D = np.column_stack([
        np.ones(len(s)),
        pd.get_dummies(s.batch, drop_first=True).to_numpy(float),
    ])
    ex = rx - D @ np.linalg.lstsq(D, rx, rcond=None)[0]
    ey = ry - D @ np.linalg.lstsq(D, ry, rcond=None)[0]
    n, k = len(s), D.shape[1]
    dfree = n - k - 1
    rho = float(np.corrcoef(ex, ey)[0, 1])
    t = rho * np.sqrt(dfree / (1 - rho ** 2))
    p = 2 * (1 - stats.t.cdf(abs(t), dfree))
    se = 1 / np.sqrt(dfree - 1)
    z = np.arctanh(rho)
    return n, rho, p, np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se), dfree


def compare_groups_fisher(d, xv, yv="bwloss"):
    """Leptin vs saline partial correlations, compared with Fisher's z test.

    Returns a dict with the within-group results and the two-sided p value of
    the difference between the two coefficients.
    """
    nl, rl, pl, lol, hil, dfl = partial_spearman_within(d, xv, yv, "leptin")
    ns, rs_, ps, los, his, dfs = partial_spearman_within(d, xv, yv, "saline")
    se_diff = np.sqrt(1 / (dfl - 1) + 1 / (dfs - 1))
    z = (np.arctanh(rl) - np.arctanh(rs_)) / se_diff
    p_diff = 2 * (1 - stats.norm.cdf(abs(z)))
    return {"n_leptin": nl, "rs_leptin": rl, "p_leptin": pl,
            "ci_leptin": (lol, hil),
            "n_saline": ns, "rs_saline": rs_, "p_saline": ps,
            "ci_saline": (los, his),
            "z_diff": z, "p_diff": p_diff}


def interaction_test(d, xv, yv="bwloss"):
    """Test whether infusion group moderates the association of xv with yv.

    Rank-based to match the partial Spearman correlations: both variables are
    rank-transformed across all rats and standardised, then
        rank(y) ~ rank(x) + leptin + rank(x) x leptin + cohort dummies
    is fitted by least squares. The interaction coefficient is the difference
    in slope between leptin and saline rats (in SD of ranks); its p value is
    the moderation test.
    """
    s = d[[xv, yv, "batch", "treat"]].dropna()
    rx = stats.rankdata(s[xv])
    ry = stats.rankdata(s[yv])
    zx = (rx - rx.mean()) / rx.std(ddof=1)
    zy = (ry - ry.mean()) / ry.std(ddof=1)
    lep = (s.treat == "leptin").to_numpy(float)
    X = np.column_stack([
        np.ones(len(s)), zx, lep, zx * lep,
        pd.get_dummies(s.batch, drop_first=True).to_numpy(float),
    ])
    b, se, p, lo, hi, r2, dfree, resid = ols(zy, X)
    return {"n": len(s), "beta_int": b[3], "se_int": se[3],
            "ci_int": (lo[3], hi[3]), "p_int": p[3], "df": int(dfree)}


# ----------------------------------------------------------------------------
# 3. Figure helpers
# ----------------------------------------------------------------------------

def style():
    mpl.rcParams.update({
        "font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10,
        "legend.fontsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlelocation": "left", "axes.titleweight": "regular",
        "xtick.direction": "out", "ytick.direction": "out",
        "legend.frameon": False, "savefig.dpi": 400,
        "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def snap_y(ax):
    """End the y-axis on a labelled tick, never below zero for positive data."""
    ax.autoscale_view()
    lo, hi = ax.get_ylim()
    t = np.asarray(ax.get_yticks(), float)
    if len(t) < 2:
        return
    step = float(np.median(np.diff(t)))
    if not np.isfinite(step) or step <= 0:
        return
    nlo, nhi = math.floor(lo / step) * step, math.ceil(hi / step) * step
    try:
        dmin = float(ax.dataLim.y0)
    except Exception:
        dmin = nlo
    if dmin >= 0 and nlo < 0:
        nlo = 0.0
    ax.set_yticks(np.arange(nlo, nhi + step / 2, step))
    ax.set_ylim(nlo, nhi)


def pstr(p):
    return f"$p$ = {p:.3f}" if p >= .001 else "$p$ < .001"


def save(fig, name):
    fig.savefig(OUT / f"{name}.svg")
    plt.close(fig)
    print(f"  wrote {name}.svg")


def panel_letter(ax, letter, dx=-0.42, dy=1.04):
    ax.text(dx, dy, letter, transform=ax.transAxes,
            fontsize=11, fontweight="bold", va="bottom", ha="left")


def strip(ax, d, var, groups, gvar, labels, xlabel, seed=1):
    rng = np.random.default_rng(seed)
    for i, g in enumerate(groups):
        y = d.loc[d[gvar] == g, var].dropna().values
        ax.scatter(i + rng.uniform(-.17, .17, len(y)), y, s=12,
                   color=GREY, alpha=.85, linewidths=0)
        ax.plot([i - .3, i + .3], [np.median(y)] * 2, color=DARK,
                lw=2.2, solid_capstyle="butt")
    U, p = stats.mannwhitneyu(d.loc[d[gvar] == groups[1], var].dropna(),
                              d.loc[d[gvar] == groups[0], var].dropna())
    ax.set_xticks([0, 1])
    ax.set_xticklabels(labels)
    ax.set_xlabel(xlabel)
    ax.set_title(pstr(p))
    ax.margins(x=.25, y=.08)
    snap_y(ax)
    return p


def forest(ax, rows, labels, band=True, xlabel=r"Partial Spearman $r_s$",
           annot=None):
    ys = np.arange(len(rows))[::-1]
    if band:
        ax.axvspan(-SESOI, SESOI, color="#d9d9d9", alpha=.55, lw=0, zorder=0)
    ax.axvline(0, color=DARK, lw=.8, zorder=1)
    for yy, (est, lo, hi) in zip(ys, rows):
        ax.plot([lo, hi], [yy, yy], color=DARK, lw=1.6,
                solid_capstyle="round", zorder=3)
        ax.plot([est], [yy], marker="o", ms=6, color=DARK, zorder=4)
    if annot:
        for yy, txt in zip(ys, annot):
            ax.annotate(txt, xy=(1.02, yy), xycoords=("axes fraction", "data"),
                        va="center", fontsize=8)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels)
    ax.set_ylim(-.6, len(rows) - .4)
    ax.set_xlabel(xlabel)


# ----------------------------------------------------------------------------
# 4. Variable sets
# ----------------------------------------------------------------------------

OUTCOMES = [("bwloss", "BW loss (%)"), ("cum_rwa", "Revolutions"),
            ("cum_faa", "FAA"), ("cum_fi", "Food intake (g)")]
OUT_LONG = [("bwloss", "Body-weight loss, day 0-3 (%)"),
            ("cum_rwa", "Revolutions, day 0-3"),
            ("cum_faa", "FAA, day 0-3 (revolutions)"),
            ("cum_fi", "Food intake, day 0-3 (g)")]
EPM_EXTRA = [("open_entr", "Open-arm entries"), ("closed_entr", "Closed-arm entries"),
             ("open_lat", "Latency (s)"), ("ctr_pct", "Center time (%)")]
PREDICTORS = ["pre_rwa", "open_pct", "dist", "bw0"]
PRED_LABEL = {"pre_rwa": "Pre-ABA RWA", "open_pct": "Open-arm time",
              "dist": "EPM distance", "bw0": "Initial body weight",
              "cum_rwa": "RWA during ABA", "cum_faa": "FAA during ABA",
              "cum_fi": "Food intake during ABA", "treat": "Leptin infusion (day -7)"}
ALL_VARS = [("pre_rwa", "Pre-ABA revolutions"), ("open_pct", "Open-arm time (%)"),
            ("dist", "EPM distance (cm)"), ("bw0", "BW day 0 (g)"),
            ("bwloss", "BW loss (%)"), ("cum_rwa", "Revolutions"),
            ("cum_faa", "FAA"), ("cum_fi", "Food intake (g)")]
DAYS = np.array([0, 1, 2, 3])


# ----------------------------------------------------------------------------
# 5. Reported statistics
# ----------------------------------------------------------------------------

def report(d):
    print("\n=== Cohort and induction phase (Figure 1) ===")
    print(f"n = {len(d)}   BW loss: median {d.bwloss.median():.1f}%, "
          f"range {d.bwloss.min():.1f}-{d.bwloss.max():.1f}%")
    for label, cols in [("Body weight", [f"bw{i}" for i in range(4)]),
                        ("Total RWA", [f"rwa{i}" for i in range(4)]),
                        ("FAA", [f"faa{i}" for i in range(4)]),
                        ("Food intake", [f"fi{i}" for i in range(4)])]:
        M = d[cols].to_numpy(float)
        chi2, p = stats.friedmanchisquare(*M.T)
        w, pw = stats.wilcoxon(M[:, 0], M[:, 3])
        print(f"  {label:12s} Friedman chi2(3) = {chi2:7.2f}, p = {p:.3g}"
              f"   day 0 vs 3 p = {pw:.3g}")

    print("\n  Cohort differences (Kruskal-Wallis):")
    for v, lab in ALL_VARS:
        H, p = stats.kruskal(*[g[v].dropna().values for _, g in d.groupby("batch")])
        print(f"    {lab:24s} H(6) = {H:6.2f}, p = {p:.4f}")

    print("\n  Day -7 infusion group (Mann-Whitney):")
    for v, lab in ALL_VARS:
        g1 = d.loc[d.treat == "leptin", v].dropna()
        g0 = d.loc[d.treat == "saline", v].dropna()
        U, p = stats.mannwhitneyu(g1, g0)
        print(f"    {lab:24s} U = {U:7.0f}, p = {p:.3f}")

    print("\n=== Partial correlations (Figures 2, 3, S2, S4) ===")
    for xv in ["pre_rwa", "open_pct", "dist", "bw0",
               "open_entr", "closed_entr", "open_lat", "ctr_pct"]:
        for o, _ in OUT_LONG:
            n, rho, p, lo, hi, pe = partial_spearman(d, xv, o)
            print(f"  {xv:12s} x {o:8s} rs = {rho:+.3f}  p = {p:.4f}  "
                  f"CI [{lo:+.3f},{hi:+.3f}]  p_eq = {pe:.4f}")

    print("\n=== Median-split comparisons ===")
    for gvar, groups, vars_ in [
            ("susc", ["Less", "More"], ["open_pct"] + [v for v, _ in EPM_EXTRA]
             + ["dist", "pre_rwa", "bw0"]),
            ("anx", ["Low", "High"], [v for v, _ in OUTCOMES]),
            ("runner", ["Low", "High"], [v for v, _ in OUTCOMES])]:
        print(f"  split on {gvar}:")
        for v in vars_:
            U, p = stats.mannwhitneyu(d.loc[d[gvar] == groups[1], v].dropna(),
                                      d.loc[d[gvar] == groups[0], v].dropna())
            print(f"    {v:12s} U = {U:7.0f}, p = {p:.4f}")

    print("\n=== Regression models (Figure 3F, S5) ===")
    for name, preds in [("Model 1", PREDICTORS),
                        ("Model 2", PREDICTORS + ["cum_rwa", "cum_faa", "cum_fi"])]:
        s, Z, y, X = design(d, preds)
        b, se, p, lo, hi, r2, dfree, resid = ols(y, X)
        W, pw = stats.shapiro(resid)
        print(f"  {name}  R2 = {r2:.3f}  adj R2 = "
              f"{1 - (1 - r2) * (len(s) - 1) / dfree:.3f}  "
              f"residual Shapiro p = {pw:.3f}")
        for i, v in enumerate(preds, start=1):
            print(f"    {PRED_LABEL[v]:24s} beta = {b[i]:+.3f}  "
                  f"CI [{lo[i]:+.3f},{hi[i]:+.3f}]  p = {p[i]:.4f}  "
                  f"VIF = {vif(Z, i - 1):.2f}")
        print(f"    {PRED_LABEL['treat']:24s} beta = {b[len(preds) + 1]:+.3f}  "
              f"p = {p[len(preds) + 1]:.4f}")

    print("\n=== Moderation by day -7 infusion group (Table S1) ===")
    for xv in MODERATION_PREDICTORS:
        it = interaction_test(d, xv)
        fz = compare_groups_fisher(d, xv)
        print(f"  {PRED_LABEL[xv]:20s} x infusion -> BW loss: "
              f"beta_int = {it['beta_int']:+.3f}  "
              f"CI [{it['ci_int'][0]:+.3f},{it['ci_int'][1]:+.3f}]  "
              f"p = {it['p_int']:.4f}")
        print(f"  {'':20s} leptin rs = {fz['rs_leptin']:+.3f} (n = {fz['n_leptin']})  "
              f"saline rs = {fz['rs_saline']:+.3f} (n = {fz['n_saline']})  "
              f"Fisher z = {fz['z_diff']:+.2f}, p = {fz['p_diff']:.4f}")


# ----------------------------------------------------------------------------
# 6. Figures
# ----------------------------------------------------------------------------

def figure1(d):
    print("\nFigure 1")
    # 1B body-weight trajectory
    fig, ax = plt.subplots(figsize=(2.9, 2.4))
    traj = d[[f"bw{i}" for i in range(4)]].to_numpy(float)
    chi2, p = stats.friedmanchisquare(*traj.T)
    tp = traj / traj[:, [0]] * 100
    for row in tp:
        ax.plot(DAYS, row, color=GREY, lw=.45, alpha=.32, zorder=1)
    ax.errorbar(DAYS, tp.mean(0), yerr=tp.std(0, ddof=1) / np.sqrt(len(tp)),
                color=DARK, lw=2, marker="o", ms=5, capsize=3, zorder=3)
    ax.set_xticks(DAYS); ax.set_xlabel("ABA day")
    ax.set_ylabel("Body weight (% of day 0)")
    ax.set_title(f"Weight falls over induction ({pstr(p)})")
    ax.margins(.05); snap_y(ax)
    save(fig, "fig1B_bw_trajectory")

    # 1C distribution of weight loss
    fig, ax = plt.subplots(figsize=(2.9, 2.4))
    ax.hist(d.bwloss, bins=16, color=GREY, edgecolor="white", lw=.5)
    ax.axvline(d.bwloss.median(), color=DARK, ls="--", lw=1.4)
    ax.set_xlabel("Body-weight loss, day 0-3 (%)")
    ax.set_ylabel(f"Rats (n = {len(d)})")
    ax.set_title("Susceptibility varies widely")
    ax.margins(.05); snap_y(ax)
    ax.annotate(f"median\n{d.bwloss.median():.1f}%",
                xy=(d.bwloss.median(), ax.get_ylim()[1] * .97),
                xytext=(5, -2), textcoords="offset points",
                fontsize=9, color=DARK, va="top")
    save(fig, "fig1C_bwloss_distribution")

    # 1D daily measures
    panels = [([f"rwa{i}" for i in range(4)], "Revolutions per day", "o", "Total running"),
              ([f"faa{i}" for i in range(4)], "FAA (revolutions)", "s", "Anticipatory running"),
              ([f"fi{i}" for i in range(4)], "Food intake (g)", "^", "Food intake")]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4))
    for ax, (cols, lab, mk, ttl) in zip(axs, panels):
        M = d[cols].to_numpy(float)
        chi2, p = stats.friedmanchisquare(*M.T)
        for row in M:
            ax.plot(DAYS, row, color=GREY, lw=.4, alpha=.3, zorder=1)
        ax.errorbar(DAYS, M.mean(0), yerr=M.std(0, ddof=1) / np.sqrt(len(M)),
                    color=DARK, lw=2, marker=mk, ms=5, capsize=3, zorder=3)
        ax.set_xticks(DAYS); ax.set_xlabel("ABA day"); ax.set_ylabel(lab)
        ax.set_title(f"{ttl} ({pstr(p)})"); ax.margins(.05); snap_y(ax)
    fig.tight_layout(pad=.7)
    save(fig, "fig1D_daily_measures")

    # 1E cohort contrast
    fig, axs = plt.subplots(1, 2, figsize=(5.4, 2.5))
    for ax, (v, lab) in zip(axs, [("open_pct", "Open-arm time (%)"),
                                  ("pre_rwa", "Pre-ABA revolutions")]):
        cohort_panel(ax, d, v, lab)
    fig.tight_layout(pad=.7)
    save(fig, "fig1E_cohort_contrast")


def cohort_panel(ax, d, v, lab, seed=0):
    rng = np.random.default_rng(seed)
    batches = sorted(d.batch.unique())
    H, p = stats.kruskal(*[g[v].dropna().values for _, g in d.groupby("batch")])
    for i, bt in enumerate(batches):
        y = d.loc[d.batch == bt, v].dropna().values
        ax.scatter(i + rng.uniform(-.16, .16, len(y)), y, s=11,
                   color=GREY, alpha=.85, linewidths=0, zorder=2)
        ax.plot([i - .3, i + .3], [np.median(y)] * 2, color=DARK,
                lw=2.2, solid_capstyle="butt", zorder=3)
    ax.set_xticks(range(len(batches)))
    ax.set_xticklabels([str(i + 1) for i in range(len(batches))])
    ax.set_xlabel("Batch"); ax.set_ylabel(lab); ax.set_title(pstr(p))
    ax.margins(x=.08, y=.11); snap_y(ax)


def scatter_grid(d, xv, xlab, name, title_prefix=""):
    """2x2 grid of one predictor against the four ABA parameters."""
    norm = mpl.colors.BoundaryNorm(np.arange(.5, 8.5, 1), CMAP.N)
    fig, axes = plt.subplots(2, 2, figsize=(5.8, 4.6))
    for ax, (o, lab) in zip(axes.ravel(), OUT_LONG):
        sc = ax.scatter(d[xv], d[o], c=d.bfig, cmap=CMAP, norm=norm,
                        s=16, alpha=.9, linewidths=0)
        n, rho, p, lo, hi, pe = partial_spearman(d, xv, o)
        ptxt = f"$p$ = {p:.2f}" if p >= .001 else "$p$ < .001"
        ax.set_xlabel(xlab); ax.set_ylabel(lab)
        ax.set_title(rf"$r_s$ = {rho:+.3f}, {ptxt}")
        ax.margins(.05); snap_y(ax)
    fig.tight_layout(pad=.7, rect=(0, 0, .90, 1))
    cax = fig.add_axes([.925, .18, .022, .64])
    cb = fig.colorbar(sc, cax=cax, ticks=range(1, 8))
    cb.set_label("Batch"); cb.outline.set_visible(False)
    save(fig, name)


def figure2(d):
    print("\nFigure 2")
    scatter_grid(d, "open_pct", "Open-arm time (%)", "fig2AD_anxiety_scatters")

    fig, ax = plt.subplots(figsize=(2.5, 2.5))
    strip(ax, d, "open_pct", ["Less", "More"], "susc", ["Less", "More"],
          "Susceptibility")
    ax.set_ylabel("Open-arm time (%)")
    save(fig, "fig2E_mediansplit")

    rows, annot = [], []
    for o, _ in OUT_LONG:
        n, rho, p, lo, hi, pe = partial_spearman(d, "open_pct", o)
        rows.append((rho, lo, hi)); annot.append(f"$p_{{eq}}$ = {pe:.3f}")
    fig, ax = plt.subplots(figsize=(4.4, 2.5))
    forest(ax, rows, ["Body-weight loss", "Revolutions", "FAA", "Food intake"],
           annot=annot)
    ax.set_xlim(-.55, .55)
    ax.set_xlabel(r"Partial Spearman $r_s$ with open-arm time")
    save(fig, "fig2F_effectsize_forest")


def figure3(d):
    print("\nFigure 3")
    scatter_grid(d, "pre_rwa", "Pre-ABA revolutions", "fig3AD_prerwa_scatters")

    fig, ax = plt.subplots(figsize=(2.5, 2.5))
    strip(ax, d, "pre_rwa", ["Less", "More"], "susc", ["Less", "More"],
          "Susceptibility")
    ax.set_ylabel("Pre-ABA revolutions")
    save(fig, "fig3E_mediansplit")

    s, Z, y, X = design(d, PREDICTORS)
    b, se, p, lo, hi, r2, dfree, resid = ols(y, X)
    rows = [(b[i], lo[i], hi[i]) for i in range(1, 1 + len(PREDICTORS))]
    annot = ["$p$ < .001" if p[i] < .001 else f"$p$ = {p[i]:.2f}"
             for i in range(1, 1 + len(PREDICTORS))]
    fig, ax = plt.subplots(figsize=(4.4, 2.5))
    forest(ax, rows, [PRED_LABEL[v] for v in PREDICTORS], band=False,
           xlabel=r"Standardized $\beta$ for body-weight loss", annot=annot)
    ax.set_xlim(-.35, .80)
    ax.set_title(f"Only pre-ABA running predicts ($R^2$ = {r2:.2f})")
    save(fig, "fig3F_regression_forest")


def supplements(d):
    print("\nSupplementary figures")
    # S1 cohort variation, all eight variables
    fig, axes = plt.subplots(4, 2, figsize=(6.6, 9.0))
    for n_, (ax, (v, lab)) in enumerate(zip(axes.ravel(), ALL_VARS)):
        cohort_panel(ax, d, v, lab)
        panel_letter(ax, "abcdefgh"[n_])
    fig.tight_layout(pad=1.0, w_pad=2.0)
    save(fig, "figS1_cohort_variation")

    # S2 anxiety supplement
    fig = plt.figure(figsize=(7.2, 9.4))
    gs = fig.add_gridspec(3, 4, height_ratios=[2.2, 2.2, 4.4], hspace=.85, wspace=.85)
    for c, (v, lab) in enumerate(EPM_EXTRA):
        ax = fig.add_subplot(gs[0, c])
        strip(ax, d, v, ["Less", "More"], "susc", ["Less", "More"], "Susceptibility")
        ax.set_ylabel(lab)
        if c == 0:
            panel_letter(ax, "a")
    for c, (v, lab) in enumerate(OUTCOMES):
        ax = fig.add_subplot(gs[1, c])
        strip(ax, d, v, ["Low", "High"], "anx", ["Low", "High"], "Anxiety")
        ax.set_ylabel(lab)
        if c == 0:
            panel_letter(ax, "b")
    ax = fig.add_subplot(gs[2, 0:3])
    rows, labels, bold = [], [], []
    for xv, xlab in EPM_EXTRA[::-1]:
        for o, olab in OUTCOMES[::-1]:
            n, rho, p, lo, hi, pe = partial_spearman(d, xv, o)
            rows.append((rho, lo, hi)); labels.append(olab.split(" (")[0]); bold.append(False)
        rows.append((None, None, None)); labels.append(xlab); bold.append(True)
    ys = np.arange(len(rows))[::-1]
    ax.axvspan(-SESOI, SESOI, color="#d9d9d9", alpha=.55, lw=0, zorder=0)
    ax.axvline(0, color=DARK, lw=.8, zorder=1)
    for yy, (est, lo, hi) in zip(ys, rows):
        if est is None:
            continue
        ax.plot([lo, hi], [yy, yy], color=DARK, lw=1.5, solid_capstyle="round", zorder=3)
        ax.plot([est], [yy], marker="o", ms=5, color=DARK, zorder=4)
    ax.set_yticks(ys); ax.set_yticklabels(labels)
    for lab_obj, bb in zip(ax.get_yticklabels(), bold):
        if bb:
            lab_obj.set_fontweight("bold")
    ax.set_xlim(-.55, .55); ax.set_ylim(-.7, len(rows) - .3)
    ax.set_xlabel(r"Partial Spearman $r_s$")
    ax.set_title("Additional EPM measures")
    panel_letter(ax, "c", dx=-.26)
    save(fig, "figS2_anxiety_supplement")

    # S3 outcomes by runner group
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.6))
    for n_, (ax, (v, lab)) in enumerate(zip(axes, OUTCOMES)):
        strip(ax, d, v, ["Low", "High"], "runner", ["Low", "High"], "Pre-ABA running")
        ax.set_ylabel(lab)
        panel_letter(ax, "abcd"[n_])
    fig.tight_layout(pad=1.0, w_pad=2.4)
    save(fig, "figS3_outcomes_by_runner")

    # S4 predictors without effect
    norm = mpl.colors.BoundaryNorm(np.arange(.5, 8.5, 1), CMAP.N)
    rows_ = [("dist", "EPM distance (cm)"), ("bw0", "BW day 0 (g)")]
    fig = plt.figure(figsize=(7.2, 7.6))
    gs = fig.add_gridspec(3, 4, height_ratios=[2.2, 2.2, 2.4], hspace=.9, wspace=.85)
    for r_, (xv, xlab) in enumerate(rows_):
        for c, (o, lab) in enumerate(OUTCOMES):
            ax = fig.add_subplot(gs[r_, c])
            sc = ax.scatter(d[xv], d[o], c=d.bfig, cmap=CMAP, norm=norm,
                            s=11, alpha=.9, linewidths=0)
            n, rho, p, lo, hi, pe = partial_spearman(d, xv, o)
            ptxt = f"$p$ = {p:.2f}" if p >= .001 else "$p$ < .001"
            ax.set_title(rf"$r_s$ = {rho:+.2f}, {ptxt}", fontsize=8)
            ax.set_ylabel(lab); ax.set_xlabel(xlab)
            ax.margins(.05); snap_y(ax)
            if c == 0:
                panel_letter(ax, "ab"[r_])
    for c, (v, lab) in enumerate(rows_):
        ax = fig.add_subplot(gs[2, c])
        strip(ax, d, v, ["Less", "More"], "susc", ["Less", "More"], "Susceptibility")
        ax.set_ylabel(lab)
        if c == 0:
            panel_letter(ax, "c")
    cax = fig.add_axes([.62, .065, .24, .016])
    cb = fig.colorbar(sc, cax=cax, ticks=range(1, 8), orientation="horizontal")
    cb.set_label("Batch"); cb.outline.set_visible(False)
    save(fig, "figS4_predictors_without_effect")

    # S5 model including during-ABA measures
    preds2 = PREDICTORS + ["cum_rwa", "cum_faa", "cum_fi"]
    s, Z, y, X = design(d, preds2)
    b, se, p, lo, hi, r2, dfree, resid = ols(y, X)
    rows = [(b[i], lo[i], hi[i]) for i in range(1, 1 + len(preds2))]
    annot = ["$p$ < .001" if p[i] < .001 else f"$p$ = {p[i]:.2f}"
             for i in range(1, 1 + len(preds2))]
    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    forest(ax, rows, [PRED_LABEL[v] for v in preds2], band=False,
           xlabel=r"Standardized $\beta$ for body-weight loss", annot=annot)
    ax.set_xlim(-.55, .80)
    ax.set_title(f"Model including measures taken during ABA ($R^2$ = {r2:.2f})")
    save(fig, "figS5_model_with_during_aba")


# ----------------------------------------------------------------------------
# 7. Supplementary tables
# ----------------------------------------------------------------------------

def tables(d):
    fmt = lambda p: "<0.001" if p < .001 else f"{p:.3f}"
    labels = dict(ALL_VARS)

    rows = []
    for v, lab in ALL_VARS:
        g1 = d.loc[d.treat == "leptin", v].dropna()
        g0 = d.loc[d.treat == "saline", v].dropna()
        U, p = stats.mannwhitneyu(g1, g0)
        rk = d.groupby("batch")[v].rank(pct=True)
        U2, p2 = stats.mannwhitneyu(rk[d.treat == "leptin"].dropna(),
                                    rk[d.treat == "saline"].dropna())
        q1l, q3l = np.percentile(g1, [25, 75])
        q1s, q3s = np.percentile(g0, [25, 75])
        rows.append({"Measure": lab,
                     "Leptin, median (IQR)": f"{g1.median():.1f} ({q1l:.1f}-{q3l:.1f})",
                     "Saline, median (IQR)": f"{g0.median():.1f} ({q1s:.1f}-{q3s:.1f})",
                     "U": int(U), "p": fmt(p), "p, within cohort": fmt(p2)})
    t1 = pd.DataFrame(rows)

    rows = []
    for xv in MODERATION_PREDICTORS:
        it = interaction_test(d, xv)
        fz = compare_groups_fisher(d, xv)
        rows.append({
            "Predictor": PRED_LABEL[xv],
            "Measured": "before infusion (day -14)" if xv in ("open_pct", "dist")
                        else "after infusion",
            "Leptin rs (95% CI)": f"{fz['rs_leptin']:+.3f} "
                                  f"({fz['ci_leptin'][0]:+.3f} to {fz['ci_leptin'][1]:+.3f})",
            "n leptin": fz["n_leptin"],
            "Saline rs (95% CI)": f"{fz['rs_saline']:+.3f} "
                                  f"({fz['ci_saline'][0]:+.3f} to {fz['ci_saline'][1]:+.3f})",
            "n saline": fz["n_saline"],
            "Fisher z": round(fz["z_diff"], 2), "p, Fisher z": fmt(fz["p_diff"]),
            "Interaction beta (95% CI)": f"{it['beta_int']:+.3f} "
                                         f"({it['ci_int'][0]:+.3f} to {it['ci_int'][1]:+.3f})",
            "p, interaction": fmt(it["p_int"]),
        })
    t1b = pd.DataFrame(rows)

    rows = []
    for xv in ["pre_rwa", "open_pct", "dist", "bw0",
               "open_entr", "closed_entr", "open_lat", "ctr_pct"]:
        for o, olab in OUT_LONG:
            n, rho, p, lo, hi, pe = partial_spearman(d, xv, o)
            rows.append({"Predictor": PRED_LABEL.get(xv, dict(EPM_EXTRA).get(xv, xv)),
                         "Outcome": olab, "n": n, "rs": round(rho, 3),
                         "95% CI": f"{lo:+.3f} to {hi:+.3f}",
                         "p": fmt(p), "p, equivalence": fmt(pe)})
    t2 = pd.DataFrame(rows)

    rows = []
    for name, preds in [("Model 1 (Figure 3F)", PREDICTORS),
                        ("Model 2 (Figure S5)",
                         PREDICTORS + ["cum_rwa", "cum_faa", "cum_fi"])]:
        s, Z, y, X = design(d, preds)
        b, se, p, lo, hi, r2, dfree, resid = ols(y, X)
        for i, v in enumerate(preds + ["treat"], start=1):
            rows.append({"Model": name, "Term": PRED_LABEL[v],
                         "Standardized beta": round(b[i], 3), "SE": round(se[i], 3),
                         "95% CI": f"{lo[i]:+.3f} to {hi[i]:+.3f}",
                         "p": fmt(p[i]), "R2": round(r2, 3),
                         "df residual": int(dfree)})
    t3 = pd.DataFrame(rows)

    path = OUT / "tablesS1-S3_statistics.xlsx"
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        t1.to_excel(xw, sheet_name="Table S1", index=False)
        t1b.to_excel(xw, sheet_name="Table S1", index=False,
                     startrow=len(t1) + 3)
        t2.to_excel(xw, sheet_name="Table S2", index=False)
        t3.to_excel(xw, sheet_name="Table S3", index=False)
    print(f"\n  wrote {path.name}")


# ----------------------------------------------------------------------------

def main():
    style()
    d = load_data()
    d.to_csv(OUT / "merged_dataset.csv", index=False)
    print(f"merged dataset: {len(d)} rats, {d.batch.nunique()} cohorts")
    report(d)
    figure1(d)
    figure2(d)
    figure3(d)
    supplements(d)
    tables(d)
    print(f"\nAll output in {OUT}")


if __name__ == "__main__":
    main()
