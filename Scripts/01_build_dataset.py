"""
Build combined ABA + EPM anxiety dataset.
Merges RWA/food-intake data, BW data, and EPM anxiety data on (AnimalNumber, Batch).
Computes:
  - EPM anxiety score: z-score(-1 * summed open-arm % duration)
  - BW loss (%) from Day 0 to Day 3
  - BW-loss z-score (susceptibility proxy)
  - Median-split classifications for both
"""
import pandas as pd
import numpy as np

UPLOAD_DIR = "/mnt/user-data/uploads"

# ---------------------------------------------------------------
# 1. Load ABA revolutions / food intake sheet
# ---------------------------------------------------------------
rwa = pd.read_excel(f"{UPLOAD_DIR}/ABA_data.xlsx", sheet_name="Revolutions ABA day 1-3",
                     header=None, skiprows=4)
rwa = rwa.dropna(subset=[1, 2]).copy()
rwa.columns = [
    "TrialLabel", "AnimalNumber", "Batch",
    "RWA_pre_ABA", "RWA_D0", "RWA_D1", "RWA_D2", "RWA_D3",
    "RWA_2hPreFood_D0", "RWA_2hPreFood_D1", "RWA_2hPreFood_D2", "RWA_2hPreFood_D3",
    "FoodIntake_pre_ABA", "FoodIntake_D0", "FoodIntake_D1", "FoodIntake_D2", "FoodIntake_D3",
]
rwa["AnimalNumber"] = rwa["AnimalNumber"].astype(int)
rwa["Batch"] = rwa["Batch"].astype(int)
rwa = rwa.drop(columns=["TrialLabel"])

# ---------------------------------------------------------------
# 2. Load BW sheet
# ---------------------------------------------------------------
bw = pd.read_excel(f"{UPLOAD_DIR}/ABA_data.xlsx", sheet_name="BW ABA", header=None, skiprows=4)
bw = bw.dropna(subset=[1, 2]).copy()
bw.columns = ["TrialLabel", "AnimalNumber", "Batch", "_blank",
              "BW_D0", "BW_D1", "BW_D2", "BW_D3"]
bw["AnimalNumber"] = bw["AnimalNumber"].astype(int)
bw["Batch"] = bw["Batch"].astype(int)
bw = bw.drop(columns=["TrialLabel", "_blank"])

# BW loss (%) from day 0 to day 3
bw["BW_loss_pct"] = (bw["BW_D0"] - bw["BW_D3"]) / bw["BW_D0"] * 100

# ---------------------------------------------------------------
# 3. Load EPM anxiety sheet
# ---------------------------------------------------------------
anx = pd.read_excel(f"{UPLOAD_DIR}/Anxiety_data.xlsx", sheet_name="Analysis",
                     header=None, skiprows=4)
anx = anx.dropna(subset=[2, 3]).copy()
# Column indices (0-based) confirmed from header inspection:
# 2=AnimalNumber, 3=Batch, 4=Distance moved Total (cm), 13=OpenArm1 CumDur%, 17=OpenArm2 CumDur%
anx_small = anx[[2, 3, 4, 13, 17]].copy()
anx_small.columns = ["AnimalNumber", "Batch", "DistanceMoved_Total", "OpenArm1_CumDurPct", "OpenArm2_CumDurPct"]
anx_small["AnimalNumber"] = anx_small["AnimalNumber"].astype(int)
anx_small["Batch"] = anx_small["Batch"].astype(int)
anx_small["OpenArm_CumDurPct_sum"] = (
    anx_small["OpenArm1_CumDurPct"] + anx_small["OpenArm2_CumDurPct"]
)

# ---------------------------------------------------------------
# 4. Merge ABA (RWA + BW) with EPM anxiety on (AnimalNumber, Batch)
#    inner join: keep only animals present in ABA paradigm (106)
# ---------------------------------------------------------------
df = rwa.merge(bw, on=["AnimalNumber", "Batch"], how="inner")
df = df.merge(anx_small, on=["AnimalNumber", "Batch"], how="inner")

print(f"Merged dataset: {df.shape[0]} animals, {df.shape[1]} columns")

# ---------------------------------------------------------------
# 5. Compute EPM anxiety z-score
#    anxiety_z = -1 * zscore(open arm % duration)
#    (more open-arm time = less anxious -> flip sign so higher = more anxious)
# ---------------------------------------------------------------
oa = df["OpenArm_CumDurPct_sum"]
df["Anxiety_z"] = -1 * (oa - oa.mean()) / oa.std(ddof=1)

# Median split -> high/low anxiety
median_anx = df["Anxiety_z"].median()
df["Anxiety_group"] = np.where(df["Anxiety_z"] > median_anx, "High-anxiety", "Low-anxiety")

# ---------------------------------------------------------------
# 6. Compute BW-loss z-score (susceptibility proxy)
# ---------------------------------------------------------------
bwloss = df["BW_loss_pct"]
df["BWloss_z"] = (bwloss - bwloss.mean()) / bwloss.std(ddof=1)

median_bw = df["BWloss_z"].median()
df["Susceptibility_group"] = np.where(
    df["BWloss_z"] > median_bw, "More-susceptible", "Less-susceptible"
)

# ---------------------------------------------------------------
# 6c. Compute EPM general-locomotion z-score (total distance moved, no sign flip)
# ---------------------------------------------------------------
dist = df["DistanceMoved_Total"]
df["Locomotion_z"] = (dist - dist.mean()) / dist.std(ddof=1)

median_loc = df["Locomotion_z"].median()
df["Locomotion_group"] = np.where(
    df["Locomotion_z"] > median_loc, "High-activity", "Low-activity"
)

# ---------------------------------------------------------------
# 6b. Cumulative ABA measures (sum D0-D3), same time window as BW loss
# ---------------------------------------------------------------
df["RWA_cumulative"] = df[["RWA_D0", "RWA_D1", "RWA_D2", "RWA_D3"]].sum(axis=1)
df["FAA_cumulative"] = df[
    ["RWA_2hPreFood_D0", "RWA_2hPreFood_D1", "RWA_2hPreFood_D2", "RWA_2hPreFood_D3"]
].sum(axis=1)
df["FoodIntake_cumulative"] = df[
    ["FoodIntake_D0", "FoodIntake_D1", "FoodIntake_D2", "FoodIntake_D3"]
].sum(axis=1)

# ---------------------------------------------------------------
# 7. Save combined dataset
# ---------------------------------------------------------------
out_path = "/home/claude/work/combined_dataset.xlsx"
df.to_excel(out_path, index=False, sheet_name="Combined")
print(f"Saved: {out_path}")
print(df.head())
print()
print("Anxiety group counts:\n", df["Anxiety_group"].value_counts())
print("Susceptibility group counts:\n", df["Susceptibility_group"].value_counts())
