"""
Shared helpers for the anxiety/locomotion/ABA correlation analysis.
Regression line drawn on each scatter now MATCHES the statistical test used:
  - Spearman rho reported -> Theil-Sen robust/rank-consistent line drawn
  - Pearson r reported     -> OLS line drawn
This avoids the mismatch where an OLS line (sensitive to outliers) was drawn
underneath a rank-based Spearman statistic.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["font.size"] = 11
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False


def correlate(x, y, label_x="", label_y=""):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    sw_x = stats.shapiro(x)
    sw_y = stats.shapiro(y)
    normal = (sw_x.pvalue > 0.05) and (sw_y.pvalue > 0.05)
    if normal:
        r, p = stats.pearsonr(x, y)
        method = "Pearson"
        slope, intercept = np.polyfit(x, y, 1)
    else:
        r, p = stats.spearmanr(x, y)
        method = "Spearman"
        ts_slope, ts_intercept, _, _ = stats.theilslopes(y, x)
        slope, intercept = ts_slope, ts_intercept
    return {
        "x": label_x, "y": label_y, "method": method, "r": r, "p": p, "n": len(x),
        "shapiro_x_p": sw_x.pvalue, "shapiro_y_p": sw_y.pvalue,
        "slope": slope, "intercept": intercept,
    }


def _draw_fit_line(ax, xvals, res, color="black"):
    xs = np.linspace(np.min(xvals), np.max(xvals), 100)
    ax.plot(xs, res["slope"] * xs + res["intercept"], color=color,
            linewidth=1.2, linestyle="--")
    line_kind = "Theil-Sen" if res["method"] == "Spearman" else "OLS"
    return line_kind


def scatter_plot_single(df, xcol, ycol, xlabel, ylabel, title, fname, color, out_dir):
    res = correlate(df[xcol], df[ycol], xlabel, ylabel)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.scatter(df[xcol], df[ycol], color=color, alpha=0.75, s=35,
               edgecolor="white", linewidth=0.5)
    line_kind = _draw_fit_line(ax, df[xcol].values, res)
    stat_symbol = "r" if res["method"] == "Pearson" else "\u03c1"
    p_text = f"p = {res['p']:.3f}" if res["p"] >= 0.001 else "p < 0.001"
    ax.text(0.03, 0.97,
            f"{res['method']}: {stat_symbol} = {res['r']:.2f}, {p_text}, n = {res['n']}\n({line_kind} fit line)",
            transform=ax.transAxes, va="top", ha="left", fontsize=9,
            bbox=dict(boxstyle="round", facecolor="white", edgecolor="lightgray", alpha=0.9))
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{out_dir}/{fname}.png", dpi=300)
    plt.close(fig)
    return res


def scatter_plot_grouped(df, xcol, ycol, xlabel, ylabel, title, fname, group_col, colors, out_dir):
    """Overall stats/line computed on pooled data; points colored by group for visual reference."""
    res = correlate(df[xcol], df[ycol], xlabel, ylabel)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for grp, color in colors.items():
        sub = df[df[group_col] == grp]
        ax.scatter(sub[xcol], sub[ycol], color=color, alpha=0.75, s=35,
                   edgecolor="white", linewidth=0.5, label=grp)
    line_kind = _draw_fit_line(ax, df[xcol].values, res)
    stat_symbol = "r" if res["method"] == "Pearson" else "\u03c1"
    p_text = f"p = {res['p']:.3f}" if res["p"] >= 0.001 else "p < 0.001"
    ax.text(0.03, 0.97,
            f"{res['method']}: {stat_symbol} = {res['r']:.2f}, {p_text}, n = {res['n']}\n({line_kind} fit line)",
            transform=ax.transAxes, va="top", ha="left", fontsize=9,
            bbox=dict(boxstyle="round", facecolor="white", edgecolor="lightgray", alpha=0.9))
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.5, frameon=False)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/{fname}.png", dpi=300)
    plt.close(fig)
    return res


def stratified_scatter(df, ycol, ylabel, title_root, fname, group_col, group_values,
                       colors, xcol, xlabel, out_dir):
    """Two-panel figure, each panel fit independently with its own method-consistent line."""
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.5), sharey=True)
    stratified_results = {}
    for ax, grp in zip(axes, group_values):
        sub = df[df[group_col] == grp]
        res = correlate(sub[xcol], sub[ycol])
        stratified_results[grp] = res
        color = colors[grp]
        ax.scatter(sub[xcol], sub[ycol], color=color, alpha=0.75, s=35,
                   edgecolor="white", linewidth=0.5)
        line_kind = _draw_fit_line(ax, sub[xcol].values, res)
        stat_symbol = "r" if res["method"] == "Pearson" else "\u03c1"
        p_text = f"p = {res['p']:.3f}" if res["p"] >= 0.001 else "p < 0.001"
        ax.text(0.03, 0.97,
                f"{res['method']}: {stat_symbol} = {res['r']:.2f}, {p_text}, n = {res['n']}\n({line_kind} fit)",
                transform=ax.transAxes, va="top", ha="left", fontsize=8,
                bbox=dict(boxstyle="round", facecolor="white", edgecolor="lightgray", alpha=0.9))
        ax.set_xlabel(xlabel)
        ax.set_title(grp, fontsize=11, fontweight="bold", color=color)
    axes[0].set_ylabel(ylabel)
    fig.suptitle(f"{title_root}: stratified by {group_col.replace('_', ' ').lower()}", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{out_dir}/{fname}.png", dpi=300)
    plt.close(fig)
    return stratified_results
