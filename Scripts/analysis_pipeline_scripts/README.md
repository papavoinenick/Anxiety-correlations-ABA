# EPM anxiety / locomotion vs ABA susceptibility -- analysis pipeline

Rat cohort (n = 106): EPM behavior tested prior to ABA induction, then correlated
against ABA outcome measures (running-wheel activity, food-anticipatory activity,
food intake, body-weight loss).

## Run order

1. **01_build_dataset.py**
   Reads `ABA_data.xlsx` (sheets: "Revolutions ABA day 1-3", "BW ABA") and
   `Anxiety_data.xlsx` (sheet: "Analysis"), merges on (AnimalNumber, Batch).
   Computes:
   - `Anxiety_z` = -1 x z-score(summed open-arm % duration, EPM) -- higher = more anxious
   - `Locomotion_z` = z-score(total distance moved, EPM) -- kept for reference; final
     figures use the **raw** distance value instead (see script 05)
   - `BW_loss_pct` = (BW Day 0 - BW Day 3) / BW Day 0 x 100
   - `BWloss_z` = z-score(BW_loss_pct) -- primary ABA susceptibility proxy
   - `RWA_cumulative`, `FAA_cumulative`, `FoodIntake_cumulative` = sum of Day 0-3
   - Median-split group labels: `Anxiety_group`, `Locomotion_group` (unused in
     final figures), `Susceptibility_group`
   Outputs `combined_dataset.xlsx` -- **required by every script below**.

2. **02_plot_helpers.py**
   Shared functions, imported by all later scripts (not run directly):
   - `correlate(x, y)`: Shapiro-Wilk on both variables -> Pearson (+ OLS fit) if
     both normal, otherwise Spearman (+ Theil-Sen robust fit). The regression
     line always matches the statistic being reported.
   - `scatter_plot_single`, `scatter_plot_grouped`, `stratified_scatter`: plotting
     wrappers used by the analysis scripts.

3. **03_anxiety_correlations.py**
   Anxiety_z vs RWA/FAA/food-intake (cumulative, raw) and vs BWloss_z, pooled and
   stratified by Anxiety_group (High/Low). In-figure stats included (fig1-fig9).

4. **04_anxiety_clean_figures.py**
   Same anxiety comparisons as (3), reformatted for manual figure assembly:
   no in-figure text, panels ordered Low-anxiety (left) / High-anxiety (right),
   X-axis ticks fixed at 0.5-unit steps in both panels. Outputs PNG (transparent)
   + SVG (editable vector) + a separate stats table with Shapiro p-values and a
   Bonferroni-corrected p-value column (x2, for the High-vs-Low pair per parameter).

5. **05_locomotion_clean_figures.py**
   General EPM locomotion (**raw total distance moved, cm** -- not z-scored, not
   grouped into High/Low) vs RWA/FAA/food-intake/BWloss_z. Same clean-figure style
   as (4).

6. **06_preABA_RWA_clean_figures.py**
   Baseline pre-ABA running-wheel activity (raw revolutions, Day -3 to Day 0) vs
   the same four outcomes. This is the strongest predictor found in the whole
   analysis (vs BWloss_z: Spearman rho = 0.444, p < 0.0001).

7. **07_BWD0_clean_figures.py**
   Baseline body weight (Day 0, raw grams) vs the same four outcomes. Serves as a
   negative control confirming the pre-ABA RWA finding isn't just a body-size proxy.

8. **08_susceptibility_stratified_anxiety.py**
   Reverse stratification (mirrors published susceptible/resilient-phenotype
   designs): split by `Susceptibility_group` (More-/Less-susceptible, based on
   BWloss_z median split), then correlate raw EPM open-arm % time against
   BWloss_z **within** each phenotype group.

9. **09_robustness_checks_bonferroni_power_LMM.py**
   For the anxiety analysis: Bonferroni correction (pooled family / stratified
   family, x2 per parameter), post-hoc power + minimum detectable |r|, and a
   batch-covariate linear mixed model (random intercept for Batch) confirming
   the null anxiety result isn't a batch artefact.

## Summary of key findings

- **EPM anxiety (open-arm time)**: no association with any ABA outcome, in any
  stratification (pooled, by anxiety group, or by susceptibility group). Robust
  to Bonferroni correction and batch-covariate adjustment. Post-hoc power was
  low (5-49%), so this should be reported as "no association detected" rather
  than "no association exists."
- **General EPM locomotion**: a weak trend vs cumulative RWA (rho = 0.18,
  p = 0.065) that does not survive correction and disappears when stratified.
- **Pre-ABA RWA (baseline running)**: the one robust, significant predictor of
  ABA susceptibility (vs BWloss_z: rho = 0.444, p < 0.0001; also predicts
  cumulative RWA and FAA). Not explained by baseline body weight.
- **Baseline body weight (Day 0)**: predicts cumulative food intake only
  (an expected allometric effect); does not predict RWA, FAA, or BW-loss
  susceptibility.

## Dependencies
pandas, numpy, scipy, matplotlib, statsmodels (script 09 only)
