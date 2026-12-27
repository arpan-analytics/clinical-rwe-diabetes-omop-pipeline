import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load Analytic Cohort & Compute Time-to-Event (Days)
df = pd.read_csv("data/cleaned/analytic_cohort.csv", parse_dates=["index_date"])
dx = pd.read_csv("data/cleaned/diagnoses_clean.csv", parse_dates=["dx_date"])

# Find earliest Heart Failure (I50) event within 1 to 365 days post-index
dx_merged = dx.merge(df[["patient_id", "index_date"]], on="patient_id", how="inner")
hf_events = dx_merged[
    (dx_merged["icd10_code"].str.startswith("I50")) &
    (dx_merged["dx_date"] > dx_merged["index_date"]) &
    (dx_merged["dx_date"] <= dx_merged["index_date"] + pd.Timedelta(days=365))
]
first_hf = hf_events.groupby("patient_id")["dx_date"].min().reset_index().rename(columns={"dx_date": "hf_event_date"})

df = df.merge(first_hf, on="patient_id", how="left")
df["time_to_event_days"] = (df["hf_event_date"] - df["index_date"]).dt.days.fillna(365).astype(int)

covariates = ["age", "sex_male", "bmi", "baseline_hba1c", "baseline_cvd", "baseline_htn", "baseline_ckd"]

# Helper: Calculate Standardized Mean Difference (SMD)
def compute_smd(data, treat_col, covs):
    treated = data[data[treat_col] == 1]
    control = data[data[treat_col] == 0]
    smds = {}
    for c in covs:
        mean_diff = treated[c].mean() - control[c].mean()
        pooled_sd = np.sqrt((treated[c].var() + control[c].var()) / 2)
        smds[c] = abs(mean_diff / pooled_sd) if pooled_sd > 0 else 0.0
    return pd.Series(smds)

# 2. Estimate Propensity Scores
X = df[covariates]
y = df["treat_sglt2i"]

ps_model = LogisticRegression(max_iter=1000)
ps_model.fit(X, y)
df["ps"] = ps_model.predict_proba(X)[:, 1]
df["logit_ps"] = np.log(df["ps"] / (1 - df["ps"]))

# 3. 1:1 Nearest-Neighbor Matching with Caliper (0.2 * SD of logit PS)
caliper = 0.2 * df["logit_ps"].std()
treated = df[df["treat_sglt2i"] == 1].reset_index(drop=True)
control = df[df["treat_sglt2i"] == 0].reset_index(drop=True)

nn = NearestNeighbors(n_neighbors=1)
nn.fit(control[["logit_ps"]])
distances, indices = nn.kneighbors(treated[["logit_ps"]])

matched_treated_idx = []
matched_control_idx = []
used_controls = set()

for t_idx, (dist, c_idx) in enumerate(zip(distances.flatten(), indices.flatten())):
    if dist <= caliper and c_idx not in used_controls:
        matched_treated_idx.append(t_idx)
        matched_control_idx.append(c_idx)
        used_controls.add(c_idx)

matched_df = pd.concat([
    treated.iloc[matched_treated_idx],
    control.iloc[matched_control_idx]
], ignore_index=True)

print(f"Matched Pairs Created: {len(matched_treated_idx)} (Total Matched N = {len(matched_df)})")

# 4. Balance Table (Pre vs Post SMD)
smd_pre = compute_smd(df, "treat_sglt2i", covariates)
smd_post = compute_smd(matched_df, "treat_sglt2i", covariates)
balance_table = pd.DataFrame({"Pre_Match_SMD": smd_pre, "Post_Match_SMD": smd_post}).round(4)
balance_table.to_csv("outputs/table1_smd_balance.csv")

print("\n=== COVARIATE BALANCE (TARGET: Post-Match SMD < 0.10) ===")
print(balance_table)

# 5. Binary Outcome Analysis: Naive vs. PSM-Adjusted Odds Ratio
def get_odds_ratio(data):
    X_out = sm.add_constant(data["treat_sglt2i"])
    model = sm.Logit(data["outcome_hf_1yr"], X_out).fit(disp=False)
    or_val = np.exp(model.params["treat_sglt2i"])
    ci = np.exp(model.conf_int().loc["treat_sglt2i"])
    pval = model.pvalues["treat_sglt2i"]
    return or_val, ci[0], ci[1], pval

naive_or, n_lo, n_hi, n_p = get_odds_ratio(df)
psm_or, p_lo, p_hi, p_p = get_odds_ratio(matched_df)

print("\n=== 1-YEAR HEART FAILURE HOSPITALIZATION: ODDS RATIO ===")
print(f"Naive Unadjusted OR : {naive_or:.3f} (95% CI: {n_lo:.3f} - {n_hi:.3f}, p={n_p:.4f})")
print(f"PSM Adjusted OR     : {psm_or:.3f} (95% CI: {p_lo:.3f} - {p_hi:.3f}, p={p_p:.4f})")

# 6. Time-to-Event Survival Analysis: Kaplan-Meier & Log-Rank Test (PSM Cohort)
sglt2_grp = matched_df[matched_df["treat_sglt2i"] == 1]
dpp4_grp = matched_df[matched_df["treat_sglt2i"] == 0]

lr_result = logrank_test(
    sglt2_grp["time_to_event_days"], dpp4_grp["time_to_event_days"],
    event_observed_A=sglt2_grp["outcome_hf_1yr"], event_observed_B=dpp4_grp["outcome_hf_1yr"]
)

plt.figure(figsize=(8, 5))
kmf = KaplanMeierFitter()

kmf.fit(sglt2_grp["time_to_event_days"], event_observed=sglt2_grp["outcome_hf_1yr"], label="SGLT2i (Treated)")
ax = kmf.plot_survival_function(ci_show=True, color="teal", linewidth=2)

kmf.fit(dpp4_grp["time_to_event_days"], event_observed=dpp4_grp["outcome_hf_1yr"], label="DPP-4i (Control)")
kmf.plot_survival_function(ax=ax, ci_show=True, color="crimson", linewidth=2)

plt.title(f"Kaplan-Meier Survival Curve: Heart Failure-Free Survival (PSM Cohort)\nLog-Rank p = {lr_result.p_value:.4f}")
plt.xlabel("Follow-up Time (Days)")
plt.ylabel("Heart Failure-Free Survival Probability")
plt.ylim(0.75, 1.01)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/kaplan_meier_curve.png", dpi=300)
plt.close()

# 7. Cox Proportional Hazards Model (PSM Cohort)
cox_df = matched_df[["time_to_event_days", "outcome_hf_1yr", "treat_sglt2i"]].copy()
cph = CoxPHFitter()
cph.fit(cox_df, duration_col="time_to_event_days", event_col="outcome_hf_1yr")

hr = cph.hazard_ratios_["treat_sglt2i"]
hr_ci_lo = np.exp(cph.confidence_intervals_.loc["treat_sglt2i", "95% lower-bound"])
hr_ci_hi = np.exp(cph.confidence_intervals_.loc["treat_sglt2i", "95% upper-bound"])
hr_p = cph.summary.loc["treat_sglt2i", "p"]

print("\n=== COX PROPORTIONAL HAZARDS MODEL (PSM-MATCHED COHORT) ===")
print(f"PSM Hazard Ratio (HR): {hr:.3f} (95% CI: {hr_ci_lo:.3f} - {hr_ci_hi:.3f}, p={hr_p:.4f})")
print(f"Log-Rank Test p-value: {lr_result.p_value:.4f}")

# Save Cox summary to CSV
cph.summary.to_csv("outputs/cox_ph_summary.csv")

# 8. Visualization: Love Plot (SMD Balance)
plt.figure(figsize=(8, 5))
y_pos = np.arange(len(covariates))
plt.scatter(balance_table["Pre_Match_SMD"], y_pos, color="crimson", label="Pre-Match", s=80, zorder=3)
plt.scatter(balance_table["Post_Match_SMD"], y_pos, color="teal", label="Post-Match (PSM)", s=80, zorder=3)
plt.axvline(0.10, color="gray", linestyle="--", label="SMD = 0.10 Threshold")
plt.yticks(y_pos, covariates)
plt.xlabel("Absolute Standardized Mean Difference (SMD)")
plt.title("Love Plot: Covariate Balance Before vs. After Propensity Score Matching")
plt.legend()
plt.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/love_plot_balance.png", dpi=300)
plt.close()

# 9. Visualization: Propensity Score Overlap
plt.figure(figsize=(8, 4))
sns.kdeplot(df[df["treat_sglt2i"] == 1]["ps"], label="SGLT2i (Treated)", fill=True, alpha=0.4)
sns.kdeplot(df[df["treat_sglt2i"] == 0]["ps"], label="DPP-4i (Control)", fill=True, alpha=0.4)
plt.xlabel("Propensity Score")
plt.title("Propensity Score Distribution (Common Support Check)")
plt.legend()
plt.tight_layout()
plt.savefig("outputs/propensity_score_overlap.png", dpi=300)
plt.close()

print("\nAll outputs saved to outputs/:")
print("- table1_smd_balance.csv")
print("- cox_ph_summary.csv")
print("- love_plot_balance.png")
print("- propensity_score_overlap.png")
print("- kaplan_meier_curve.png")