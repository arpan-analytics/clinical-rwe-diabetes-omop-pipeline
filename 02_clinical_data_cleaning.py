import os
import pandas as pd
import numpy as np

os.makedirs("data/cleaned", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

patients = pd.read_csv("data/raw/patients.csv")
prescriptions = pd.read_csv("data/raw/prescriptions.csv", parse_dates=["rx_date"])
diagnoses = pd.read_csv("data/raw/diagnoses_icd10.csv", parse_dates=["dx_date"])
labs = pd.read_csv("data/raw/labs.csv", parse_dates=["lab_date"])

dq_log = []

# 1. Deduplication Check
dup_count = patients.duplicated(subset=["patient_id"]).sum()
dq_log.append({"Table": "patients", "Check": "Duplicate Patient IDs", "Flagged_Records": int(dup_count), "Action": "Dropped duplicates (kept first)"})
patients = patients.drop_duplicates(subset=["patient_id"], keep="first").copy()

# 2. Clinical Plausibility / Range Checks
# Age must be between 18 and 110
invalid_age_mask = (patients["age"] < 18) | (patients["age"] > 110)
dq_log.append({"Table": "patients", "Check": "Implausible Age (<18 or >110)", "Flagged_Records": int(invalid_age_mask.sum()), "Action": "Excluded from study"})
patients = patients[~invalid_age_mask].copy()

# HbA1c must be between 3.5% and 20.0%
invalid_hba1c_mask = (labs["lab_value"] < 3.5) | (labs["lab_value"] > 20.0)
dq_log.append({"Table": "labs", "Check": "Implausible HbA1c (<3.5 or >20.0)", "Flagged_Records": int(invalid_hba1c_mask.sum()), "Action": "Set to NaN for imputation"})
labs.loc[invalid_hba1c_mask, "lab_value"] = np.nan

# 3. Missing Data Audit & Imputation
missing_bmi = patients["bmi"].isna().sum()
dq_log.append({"Table": "patients", "Check": "Missing BMI", "Flagged_Records": int(missing_bmi), "Action": "Imputed with sex-stratified median"})
patients["bmi"] = patients.groupby("sex")["bmi"].transform(lambda x: x.fillna(x.median()))

missing_hba1c = labs["lab_value"].isna().sum()
labs["lab_value"] = labs["lab_value"].fillna(labs["lab_value"].median())

# 4. Referential Integrity (keep only records for valid patients)
valid_ids = set(patients["patient_id"])
prescriptions = prescriptions[prescriptions["patient_id"].isin(valid_ids)]
diagnoses = diagnoses[diagnoses["patient_id"].isin(valid_ids)]
labs = labs[labs["patient_id"].isin(valid_ids)]

# Save cleaned tables & DQ Audit Report
patients.to_csv("data/cleaned/patients_clean.csv", index=False)
prescriptions.to_csv("data/cleaned/prescriptions_clean.csv", index=False)
diagnoses.to_csv("data/cleaned/diagnoses_clean.csv", index=False)
labs.to_csv("data/cleaned/labs_clean.csv", index=False)

dq_df = pd.DataFrame(dq_log)
dq_df.to_csv("outputs/data_quality_audit.csv", index=False)

print("=== CLINICAL DATA QUALITY AUDIT REPORT ===")
print(dq_df.to_string(index=False))