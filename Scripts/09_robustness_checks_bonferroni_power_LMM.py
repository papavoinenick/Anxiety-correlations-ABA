"""
Final robustness checks:
  1. Bonferroni correction (two families: pooled Step 1/2 [4 tests], stratified [8 tests])
  2. Post-hoc power + minimum detectable |r| for the sample sizes used (n=106 pooled, n=53 stratified)
  3. Batch-covariate check: linear mixed model with Batch as random intercept,
     Anxiety_z as fixed-effect predictor, for each outcome (RWA, FAA, food intake, BW-loss z)
"""
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

df = pd.read_excel("/home/claude/work/combined_dataset.xlsx")
OUT_DIR = "/mnt/user-data/outputs"

# =================================================================
# 1 & 2: Bonferroni correction + power analysis
# =================================================================

def r_test_power(r, n, alpha=0.05):
    """Post-hoc power for an observed correlation r with sample size n (two-sided),
    via Fisher z-transformation (equivalent to R's pwr.r.test)."""
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    h = np.arctanh(r)
    se = 1 / np.sqrt(n - 3)
    z = h / se
    power = stats.norm.cdf(z - z_alpha) + stats.norm.cdf(-z - z_alpha)
    return power


def min_detectable_r(n, alpha=0.05, power=0.80):
    """Minimum |r| detectable at given alpha/power for sample size n."""
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_beta = stats.norm.ppf(power)
    h = (z_alpha + z_beta) / np.sqrt(n - 3)
    return np.tanh(h)


# --- Pooled family (Step 1 + Step 2): 4 tests ---
pooled_tests = [
    ("Anxiety_z vs RWA_cumulative", -0.057, 0.565021, 106),
    ("Anxiety_z vs FAA_cumulative", 0.052, 0.596440, 106),
    ("Anxiety_z vs FoodIntake_cumulative", -0.114, 0.244139, 106),
    ("Anxiety_z vs BWloss_z", -0.011, 0.914074, 106),
]
n_pooled = len(pooled_tests)

# --- Stratified family: 8 tests ---
stratified_tests = [
    ("RWA_cumulative", "High-anxiety", 0.016, 0.908754, 53),
    ("RWA_cumulative", "Low-anxiety", 0.100, 0.477695, 53),
    ("FAA_cumulative", "High-anxiety", 0.177, 0.204032, 53),
    ("FAA_cumulative", "Low-anxiety", 0.089, 0.527853, 53),
    ("FoodIntake_cumulative", "High-anxiety", -0.096, 0.496084, 53),
    ("FoodIntake_cumulative", "Low-anxiety", -0.067, 0.634742, 53),
    ("BWloss_z", "High-anxiety", 0.130, 0.354026, 53),
    ("BWloss_z", "Low-anxiety", -0.266, 0.054605, 53),
]
n_stratified = len(stratified_tests)

rows = []
for label, r, p, n in pooled_tests:
    p_bonf = min(p * n_pooled, 1.0)
    power = r_test_power(r, n)
    rows.append({
        "Family": "Pooled (Step 1+2)", "Comparison": label, "Group": "All",
        "r/rho": r, "p_raw": p, "p_bonferroni": p_bonf,
        "n": n, "post_hoc_power": round(power, 3),
        "min_detectable_|r|_80%power": round(min_detectable_r(n), 3),
    })
for param, group, r, p, n in stratified_tests:
    p_bonf = min(p * 2, 1.0)  # correct within each parameter's High/Low pair only (n=2)
    power = r_test_power(r, n)
    rows.append({
        "Family": "Stratified by anxiety group (per-parameter, x2)", "Comparison": param, "Group": group,
        "r/rho": r, "p_raw": p, "p_bonferroni": p_bonf,
        "n": n, "post_hoc_power": round(power, 3),
        "min_detectable_|r|_80%power": round(min_detectable_r(n), 3),
    })

correction_df = pd.DataFrame(rows)
print("=" * 100)
print("BONFERRONI CORRECTION + POWER ANALYSIS")
print("=" * 100)
print(correction_df.to_string(index=False))

# =================================================================
# 3: Batch-covariate LMM check
# =================================================================
print()
print("=" * 100)
print("BATCH-COVARIATE LINEAR MIXED MODELS (random intercept for Batch)")
print("=" * 100)

outcomes = ["RWA_cumulative", "FAA_cumulative", "FoodIntake_cumulative", "BWloss_z"]
lmm_rows = []
for outcome in outcomes:
    model = smf.mixedlm(f"{outcome} ~ Anxiety_z", data=df, groups=df["Batch"])
    result = model.fit(reml=True, method=["lbfgs", "powell", "cg"], maxiter=500)
    if not result.converged:
        # retry with a different starting point / method order as a fallback
        result = model.fit(reml=True, method=["powell", "lbfgs"], maxiter=1000,
                           start_params=result.params)
    coef = result.params["Anxiety_z"]
    se = result.bse["Anxiety_z"]
    pval = result.pvalues["Anxiety_z"]
    ci_low, ci_high = result.conf_int().loc["Anxiety_z"]
    conv_status = "converged" if result.converged else "DID NOT CONVERGE - interpret with caution"
    print(f"\n--- Outcome: {outcome} ({conv_status}) ---")
    print(f"Anxiety_z fixed effect: coef = {coef:.3f}, SE = {se:.3f}, "
          f"95% CI [{ci_low:.3f}, {ci_high:.3f}], p = {pval:.4f}")
    lmm_rows.append({
        "Outcome": outcome, "Fixed effect": "Anxiety_z",
        "Coefficient": round(coef, 4), "SE": round(se, 4),
        "95% CI low": round(ci_low, 4), "95% CI high": round(ci_high, 4),
        "p-value": pval, "Converged": result.converged,
    })

lmm_df = pd.DataFrame(lmm_rows)

# =================================================================
# Save everything
# =================================================================
with pd.ExcelWriter(f"{OUT_DIR}/robustness_checks_summary.xlsx") as writer:
    correction_df.to_excel(writer, sheet_name="Bonferroni_and_Power", index=False)
    lmm_df.to_excel(writer, sheet_name="Batch_LMM", index=False)

print(f"\nSaved: {OUT_DIR}/robustness_checks_summary.xlsx")
