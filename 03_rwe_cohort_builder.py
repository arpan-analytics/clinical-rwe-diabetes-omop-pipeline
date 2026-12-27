import pandas as pd

patients = pd.read_csv("data/cleaned/patients_clean.csv")
rx = pd.read_csv("data/cleaned/prescriptions_clean.csv", parse_dates=["rx_date"])
dx = pd.read_csv("data/cleaned/diagnoses_clean.csv", parse_dates=["dx_date"])
labs = pd.read_csv("data/cleaned/labs_clean.csv", parse_dates=["lab_date"])

# 1. Identify Index Date & Enforce 180-Day New-User Washout
rx = rx.sort_values(["patient_id", "rx_date"])
rx["prior_rx_date"] = rx.groupby("patient_id")["rx_date"].shift(1)
rx["days_since_prior"] = (rx["rx_date"] - rx["prior_rx_date"]).dt.days

# Patients with a prior Rx within 180 days are prevalent users -> flag for exclusion
prevalent_users = set(rx[rx["days_since_prior"] <= 180]["patient_id"])

# Keep earliest prescription per patient as Index Date
index_rx = rx.groupby("patient_id").first().reset_index()
index_rx = index_rx[~index_rx["patient_id"].isin(prevalent_users)].copy()
index_rx = index_rx.rename(columns={"rx_date": "index_date"})
index_rx["treat_sglt2i"] = (index_rx["drug_class"] == "SGLT2i").astype(int)

print(f"Total clean patients: {len(patients)}")
print(f"Excluded (Prevalent users in 180-day washout): {len(prevalent_users)}")
print(f"Final New-User Cohort: {len(index_rx)}")

# 2. Merge Demographics & Baseline HbA1c
cohort = index_rx[["patient_id", "index_date", "drug_class", "treat_sglt2i"]].merge(patients, on="patient_id", how="inner")
cohort = cohort.merge(labs[["patient_id", "lab_value"]].rename(columns={"lab_value": "baseline_hba1c"}), on="patient_id", how="left")

# 3. Baseline Comorbidities (ICD-10 strictly <= index_date)
dx_merged = dx.merge(cohort[["patient_id", "index_date"]], on="patient_id", how="inner")
baseline_dx = dx_merged[dx_merged["dx_date"] <= dx_merged["index_date"]]

def flag_icd10(df, code_prefix, col_name):
    flagged_ids = set(df[df["icd10_code"].str.startswith(code_prefix)]["patient_id"])
    return cohort["patient_id"].isin(flagged_ids).astype(int)

cohort["baseline_cvd"] = flag_icd10(baseline_dx, "I25", "baseline_cvd")
cohort["baseline_htn"] = flag_icd10(baseline_dx, "I10", "baseline_htn")
cohort["baseline_ckd"] = flag_icd10(baseline_dx, "N18", "baseline_ckd")

# 4. Outcome: 1-Year Heart Failure Hospitalization (I50.9 strictly 1 to 365 days post-index)
followup_dx = dx_merged[
    (dx_merged["dx_date"] > dx_merged["index_date"]) &
    (dx_merged["dx_date"] <= dx_merged["index_date"] + pd.Timedelta(days=365))
]
hf_ids = set(followup_dx[followup_dx["icd10_code"].str.startswith("I50")]["patient_id"])
cohort["outcome_hf_1yr"] = cohort["patient_id"].isin(hf_ids).astype(int)

# Encode Sex for modeling
cohort["sex_male"] = (cohort["sex"] == "M").astype(int)

cohort.to_csv("data/cleaned/analytic_cohort.csv", index=False)
print("Analytic RWE cohort saved to data/cleaned/analytic_cohort.csv")
print(cohort.groupby("drug_class")[["age", "baseline_cvd", "baseline_ckd", "outcome_hf_1yr"]].mean().round(3))