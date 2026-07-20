"""
Mirrors published designs that stratify by susceptible/resilient phenotype first,
then check whether anxiety-like behavior (EPM open-arm time) correlates with
susceptibility severity WITHIN each phenotype group.

Groups: Susceptibility_group (More-susceptible / Less-susceptible), based on
        median split of BWloss_z (as established).
X: raw open-arm % time (Open arm 1 + Open Arm 2 Cumulative Duration %, NOT z-scored)
Y: BWloss_z (continuous susceptibility measure)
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

SUSC_COLOR = {"Less-susceptible": "#27AE60", "More-susceptible": "#8E44AD"}

fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.5), sharey=True)
stat_rows = []
for ax, grp in zip(axes, ["Less-susceptible", "More-susceptible"]):
    sub = df[df["Susceptibility_group"] == grp]
    res = correlate(sub["OpenArm_CumDurPct_sum"], sub["BWloss_z"])
    sw_x = stats.shapiro(sub["OpenArm_CumDurPct_sum"])
    sw_y = stats.shapiro(sub["BWloss_z"])
    color = SUSC_COLOR[grp]
    ax.scatter(sub["OpenArm_CumDurPct_sum"], sub["BWloss_z"], color=color, alpha=0.85, s=40,
               edgecolor="white", linewidth=0.6)
    xs = np.linspace(sub["OpenArm_CumDurPct_sum"].min(), sub["OpenArm_CumDurPct_sum"].max(), 100)
    ax.plot(xs, res["slope"] * xs + res["intercept"], color="black", linewidth=1.3, linestyle="--")
    ax.set_xlabel("EPM open-arm time (% duration)")
    ax.set_title(grp, fontsize=11, fontweight="bold", color=color)
    stat_rows.append({
        "Group": grp, "Comparison": "OpenArm_CumDurPct_sum vs BWloss_z", "Method": res["method"],
        "r/rho": round(res["r"], 3), "p-value": round(res["p"], 4),
        "p-value_bonferroni_x2": round(min(res["p"] * 2, 1.0), 4),
        "n": res["n"], "Slope": round(res["slope"], 4),
        "Fit line type": "Theil-Sen" if res["method"] == "Spearman" else "OLS",
        "Shapiro p (OpenArm%)": round(sw_x.pvalue, 4),
        "Shapiro p (BWloss_z)": round(sw_y.pvalue, 4),
    })
axes[0].set_ylabel("Body-weight-loss z-score")
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/clean_fig17_susceptibility_stratified_openarm_vs_BWloss.png", dpi=300, transparent=True)
fig.savefig(f"{OUT_DIR}/clean_fig17_susceptibility_stratified_openarm_vs_BWloss.svg")
plt.close(fig)

stats_df = pd.DataFrame(stat_rows)
stats_df.to_excel(f"{OUT_DIR}/clean_susceptibility_stratified_statistics.xlsx", index=False, sheet_name="Statistics")
print(stats_df.to_string(index=False))
print(f"\nSaved to {OUT_DIR}")
