"""
Regenerate every figure in the analysis with the corrected regression line
(Theil-Sen for Spearman-tested pairs, OLS for Pearson-tested pairs), replacing
the earlier versions that always drew an OLS line regardless of which test was used.
"""
import pandas as pd
import numpy as np
from scipy import stats
import sys
sys.path.insert(0, "/home/claude/work")
from plot_helpers import scatter_plot_single, scatter_plot_grouped, stratified_scatter, correlate

OUT_DIR = "/mnt/user-data/outputs"
df = pd.read_excel("/home/claude/work/combined_dataset.xlsx")

ANX_COLOR = {"High-anxiety": "#C0392B", "Low-anxiety": "#2980B9"}
SUSC_COLOR = {"More-susceptible": "#8E44AD", "Less-susceptible": "#27AE60"}

all_results = []

# =================================================================
# ANXIETY: Step 1 (pooled, colored by anxiety group) + Step 2
# =================================================================
step1_pairs = [
    ("RWA_cumulative", "Cumulative RWA (revolutions, D0-D3)", "fig1_anxiety_vs_RWA"),
    ("FAA_cumulative", "Cumulative FAA (revolutions, D0-D3)", "fig2_anxiety_vs_FAA"),
    ("FoodIntake_cumulative", "Cumulative food intake (g, D0-D3)", "fig3_anxiety_vs_FoodIntake"),
]
for col, label, fname in step1_pairs:
    res = scatter_plot_grouped(
        df, "Anxiety_z", col, "EPM anxiety z-score (higher = more anxious)", label,
        f"Anxiety vs {label.split('(')[0].strip()}", fname,
        "Anxiety_group", ANX_COLOR, OUT_DIR,
    )
    res["category"] = "Anxiety pooled Step 1"
    all_results.append(res)

res = scatter_plot_grouped(
    df, "Anxiety_z", "BWloss_z", "EPM anxiety z-score (higher = more anxious)",
    "Body-weight-loss z-score", "Anxiety vs ABA susceptibility (BW loss)",
    "fig4_anxiety_vs_BWloss_zscore", "Susceptibility_group", SUSC_COLOR, OUT_DIR,
)
res["category"] = "Anxiety pooled Step 2"
all_results.append(res)

# BW loss (%) group bar plot - unaffected by line-fit issue, but regenerate for consistency
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "DejaVu Sans"

def group_bar_plot(df, group_col, group_colors, ycol, ylabel, title, fname, stat_text):
    groups = list(group_colors.keys())
    means = [df[df[group_col] == g][ycol].mean() for g in groups]
    sems = [df[df[group_col] == g][ycol].sem() for g in groups]
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    x_pos = np.arange(len(groups))
    ax.bar(x_pos, means, yerr=sems, capsize=5, color=[group_colors[g] for g in groups],
           alpha=0.85, width=0.55, edgecolor="black", linewidth=0.8, zorder=2)
    rng = np.random.default_rng(42)
    for i, g in enumerate(groups):
        vals = df[df[group_col] == g][ycol].values
        jitter = rng.uniform(-0.12, 0.12, size=len(vals))
        ax.scatter(np.full(len(vals), x_pos[i]) + jitter, vals, color="black", alpha=0.4, s=18, zorder=3)
    ax.set_xticks(x_pos); ax.set_xticklabels(groups)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.text(0.5, -0.18, stat_text, transform=ax.transAxes, ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/{fname}.png", dpi=300)
    plt.close(fig)

high = df[df["Anxiety_group"] == "High-anxiety"]["BW_loss_pct"]
low = df[df["Anxiety_group"] == "Low-anxiety"]["BW_loss_pct"]
sw_high, sw_low = stats.shapiro(high), stats.shapiro(low)
if sw_high.pvalue > 0.05 and sw_low.pvalue > 0.05:
    tstat, p_group = stats.ttest_ind(high, low); test_name = "Independent t-test"
else:
    tstat, p_group = stats.mannwhitneyu(high, low); test_name = "Mann-Whitney U"
p_txt = f"{test_name}: p = {p_group:.3f}" if p_group >= 0.001 else f"{test_name}: p < 0.001"
group_bar_plot(df, "Anxiety_group", ANX_COLOR, "BW_loss_pct", "Body weight loss D0\u2192D3 (%)",
              "BW loss by anxiety group", "fig5_BWloss_by_anxiety_group", p_txt)

# =================================================================
# ANXIETY: Stratified by anxiety group
# =================================================================
strat_pairs = [
    ("RWA_cumulative", "Cumulative RWA (revolutions, D0-D3)", "fig6_stratified_anxiety_vs_RWA"),
    ("FAA_cumulative", "Cumulative FAA (revolutions, D0-D3)", "fig7_stratified_anxiety_vs_FAA"),
    ("FoodIntake_cumulative", "Cumulative food intake (g, D0-D3)", "fig8_stratified_anxiety_vs_FoodIntake"),
    ("BWloss_z", "Body-weight-loss z-score", "fig9_stratified_anxiety_vs_BWloss"),
]
for col, label, fname in strat_pairs:
    strat_res = stratified_scatter(
        df, col, label, f"Anxiety vs {label.split('(')[0].strip()}", fname,
        "Anxiety_group", ["High-anxiety", "Low-anxiety"], ANX_COLOR,
        "Anxiety_z", "EPM anxiety z-score", OUT_DIR,
    )
    for grp, r in strat_res.items():
        r["category"] = f"Anxiety stratified ({grp})"
        r["x"] = "Anxiety_z"; r["y"] = col
        all_results.append(r)

# =================================================================
# LOCOMOTION: continuous only, no grouping
# =================================================================
loc_pairs = [
    ("RWA_cumulative", "Cumulative RWA (revolutions, D0-D3)", "fig10_locomotion_vs_RWA"),
    ("FAA_cumulative", "Cumulative FAA (revolutions, D0-D3)", "fig11_locomotion_vs_FAA"),
    ("FoodIntake_cumulative", "Cumulative food intake (g, D0-D3)", "fig12_locomotion_vs_FoodIntake"),
    ("BWloss_z", "Body-weight-loss z-score", "fig13_locomotion_vs_BWloss_zscore"),
]
for col, label, fname in loc_pairs:
    res = scatter_plot_single(
        df, "Locomotion_z", col, "EPM locomotion z-score (higher = more active)", label,
        f"Locomotion vs {label.split('(')[0].strip()}", fname, "#D68910", OUT_DIR,
    )
    res["category"] = "Locomotion (continuous)"
    all_results.append(res)

# =================================================================
# BASELINE (pre-ABA) measures
# =================================================================
baseline_vars = [("RWA_pre_ABA", "Pre-ABA RWA (revolutions, D-3 to D0)"), ("BW_D0", "Body weight Day 0 (g)")]
predictors = [
    ("Anxiety_z", "EPM anxiety z-score (higher = more anxious)", "#C0392B"),
    ("Locomotion_z", "EPM locomotion z-score (higher = more active)", "#D68910"),
]
fig_counter = 19
for outcome_col, outcome_label in baseline_vars:
    for pred_col, pred_label, color in predictors:
        fname = f"fig{fig_counter}_{pred_col}_vs_{outcome_col}"
        res = scatter_plot_single(
            df, pred_col, outcome_col, pred_label, outcome_label,
            f"{pred_col.split('_')[0]} vs {outcome_label.split('(')[0].strip()}", fname, color, OUT_DIR,
        )
        res["category"] = "Baseline (pre-ABA)"
        all_results.append(res)
        fig_counter += 1

# =================================================================
# Save master summary
# =================================================================
summary_rows = []
for r in all_results:
    summary_rows.append({
        "Category": r["category"], "Comparison": f"{r['x']} vs {r['y']}", "Method": r["method"],
        "r/rho": round(r["r"], 3), "p-value": r["p"], "n": r["n"], "Slope": round(r["slope"], 4),
        "Fit line type": "Theil-Sen" if r["method"] == "Spearman" else "OLS",
    })
summary_df = pd.DataFrame(summary_rows)
with pd.ExcelWriter(f"{OUT_DIR}/master_correlation_summary.xlsx") as writer:
    summary_df.to_excel(writer, sheet_name="All_statistics", index=False)

print(summary_df.to_string(index=False))
print(f"\nAll figures regenerated with method-consistent fit lines, saved to {OUT_DIR}")
