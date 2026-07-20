"""
Clean, single-panel locomotion (continuous, no group split) figures for Illustrator:
  - No in-figure statistics text (kept separate in accompanying stats table)
  - Fit line: Theil-Sen if Spearman used, OLS if Pearson used (method-consistent)
  - SVG (vector, editable) + PNG (transparent) outputs
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import sys
sys.path.insert(0, "/home/claude/work")
from plot_helpers import correlate

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["font.size"] = 11
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

OUT_DIR = "/mnt/user-data/outputs"
df = pd.read_excel("/home/claude/work/combined_dataset.xlsx")

LOC_COLOR = "#D68910"


def clean_single_scatter(df, xcol, ycol, xlabel, ylabel, fname, color):
    res = correlate(df[xcol], df[ycol])
    sw_x = stats.shapiro(df[xcol])
    sw_y = stats.shapiro(df[ycol])
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.scatter(df[xcol], df[ycol], color=color, alpha=0.85, s=40,
               edgecolor="white", linewidth=0.6)
    xs = np.linspace(df[xcol].min(), df[xcol].max(), 100)
    ax.plot(xs, res["slope"] * xs + res["intercept"], color="black",
            linewidth=1.3, linestyle="--")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/{fname}.png", dpi=300, transparent=True)
    fig.savefig(f"{OUT_DIR}/{fname}.svg")
    plt.close(fig)
    return {
        "Comparison": f"{xcol} vs {ycol}", "Method": res["method"],
        "r/rho": round(res["r"], 3), "p-value": round(res["p"], 4), "n": res["n"],
        "Slope": round(res["slope"], 4),
        "Fit line type": "Theil-Sen" if res["method"] == "Spearman" else "OLS",
        "Shapiro p (DistanceMoved_Total)": round(sw_x.pvalue, 4),
        "Shapiro p (parameter)": round(sw_y.pvalue, 4),
    }


panels = [
    ("RWA_cumulative", "Cumulative RWA (revolutions, D0-D3)", "clean_fig5_locomotion_vs_RWA"),
    ("FAA_cumulative", "Cumulative FAA (revolutions, D0-D3)", "clean_fig6_locomotion_vs_FAA"),
    ("FoodIntake_cumulative", "Cumulative food intake (g, D0-D3)", "clean_fig7_locomotion_vs_FoodIntake"),
    ("BWloss_z", "Body-weight-loss z-score", "clean_fig8_locomotion_vs_BWloss"),
]

all_stats = []
for ycol, ylabel, fname in panels:
    row = clean_single_scatter(df, "DistanceMoved_Total", ycol,
                                "EPM total distance moved (cm)",
                                ylabel, fname, LOC_COLOR)
    all_stats.append(row)

stats_df = pd.DataFrame(all_stats)
stats_df.to_excel(f"{OUT_DIR}/clean_locomotion_statistics.xlsx", index=False, sheet_name="Statistics")
print(stats_df.to_string(index=False))
print(f"\nClean locomotion figures (SVG+PNG, no embedded stats) saved to {OUT_DIR}")
