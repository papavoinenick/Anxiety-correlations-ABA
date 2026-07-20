"""
Clean versions of the stratified anxiety plots for manual assembly in Illustrator:
  - No in-figure statistics text (kept separate in an accompanying stats table)
  - X-axis tick spacing matched at 0.5 steps across both High- and Low-anxiety panels
    (each panel keeps its own natural data range, just with consistent step size)
  - Fit line remains Theil-Sen (rank-consistent, matches Spearman stat)
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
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

ANX_COLOR = {"High-anxiety": "#C0392B", "Low-anxiety": "#2980B9"}


def clean_stratified_scatter(df, ycol, ylabel, fname):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.5), sharey=True)
    stat_rows = []
    for ax, grp in zip(axes, ["Low-anxiety", "High-anxiety"]):
        sub = df[df["Anxiety_group"] == grp]
        res = correlate(sub["Anxiety_z"], sub[ycol])
        sw_x = stats.shapiro(sub["Anxiety_z"])
        sw_y = stats.shapiro(sub[ycol])
        color = ANX_COLOR[grp]
        ax.scatter(sub["Anxiety_z"], sub[ycol], color=color, alpha=0.85, s=40,
                   edgecolor="white", linewidth=0.6)
        xs = np.linspace(sub["Anxiety_z"].min(), sub["Anxiety_z"].max(), 100)
        ax.plot(xs, res["slope"] * xs + res["intercept"], color="black",
                linewidth=1.3, linestyle="--")
        ax.xaxis.set_major_locator(ticker.MultipleLocator(0.5))
        ax.set_xlabel("EPM anxiety z-score")
        ax.set_title(grp, fontsize=11, fontweight="bold", color=color)
        stat_rows.append({
            "Group": grp, "Comparison": f"Anxiety_z vs {ycol}", "Method": res["method"],
            "r/rho": round(res["r"], 3), "p-value": round(res["p"], 4), "n": res["n"],
            "Slope (Theil-Sen)": round(res["slope"], 4),
            "Shapiro p (Anxiety_z)": round(sw_x.pvalue, 4),
            "Shapiro p (parameter)": round(sw_y.pvalue, 4),
        })
    axes[0].set_ylabel(ylabel)
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/{fname}.png", dpi=300, transparent=True)
    fig.savefig(f"{OUT_DIR}/{fname}.svg")  # vector format, ideal for Illustrator
    plt.close(fig)
    return stat_rows


panels = [
    ("RWA_cumulative", "Cumulative RWA (revolutions, D0-D3)", "clean_fig1_anxiety_vs_RWA"),
    ("FAA_cumulative", "Cumulative FAA (revolutions, D0-D3)", "clean_fig2_anxiety_vs_FAA"),
    ("FoodIntake_cumulative", "Cumulative food intake (g, D0-D3)", "clean_fig3_anxiety_vs_FoodIntake"),
    ("BWloss_z", "Body-weight-loss z-score", "clean_fig4_anxiety_vs_BWloss"),
]

all_stats = []
for col, label, fname in panels:
    rows = clean_stratified_scatter(df, col, label, fname)
    all_stats.extend(rows)

stats_df = pd.DataFrame(all_stats)
stats_df.to_excel(f"{OUT_DIR}/clean_figures_statistics.xlsx", index=False, sheet_name="Statistics")
print(stats_df.to_string(index=False))
print(f"\nClean PNG + SVG figures (no embedded stats) saved to {OUT_DIR}")
