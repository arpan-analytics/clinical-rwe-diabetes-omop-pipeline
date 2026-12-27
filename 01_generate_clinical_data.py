import os
import numpy as np
import pandas as pd

np.random.seed(42)
os.makedirs("data/raw", exist_ok=True)

N_PATIENTS = 2500

# 1. Patients Table (Demographics)
patient_ids = [f"PT_{i:05d}" for i in range(1, N_PATIENTS + 1)]
ages = np.random.normal(62, 10, N_PATIENTS).astype(int)
ages = np.clip(ages, 30, 88)
sex = np.random.choice(["M", "F"], size=N_PATIENTS, p=[0.54, 0.46])
bmi = np.round(np.random.normal(31.5, 5.2, N_PATIENTS), 1)

# Inject realistic clinical data issues: missing BMI & impossible age
bmi[np.random.choice(N_PATIENTS, 120, replace=False)] = np.nan
ages[np.random.choice(N_PATIENTS, 8, replace=False)] = 145  # Data entry error

patients = pd.DataFrame({
    "patient_id": patient_ids,
    "age": ages,
    "sex": sex,
    "bmi": bmi
})
# Inject 15 duplicate patient rows
patients = pd.concat([patients, patients.sample(15, random_state=42)], ignore_index=True)

# 2. Baseline Risk & Confounding by Indication
# Sicker patients (older, higher baseline CVD risk) are more likely to get SGLT2i
base_cvd_prob = 1 / (1 + np.exp(-( -3.0 + 0.04 * (ages - 50) + 0.05 * (np.nan_to_num(bmi, nan=31.5) - 28) )))
has_baseline_cvd = np.random.binomial(1, base_cvd_prob)
has_hypertension = np.random.binomial(1, 0.65, N_PATIENTS)
has_ckd = np.random.binomial(1, 0.22, N_PATIENTS)

# Treatment assignment (1 = SGLT2i, 0 = DPP-4i) confounded by baseline CVD & CKD
treat_logit = -0.3 + 0.8 * has_baseline_cvd + 0.6 * has_ckd + 0.02 * (ages - 60)
treat_prob = 1 / (1 + np.exp(-treat_logit))
treatment = np.random.binomial(1, treat_prob)

# 3. Prescriptions Table (Index Date + Prior Washout Exposure)
start_dates = pd.to_datetime("2022-01-01") + pd.to_timedelta(np.random.randint(0, 730, N_PATIENTS), unit="D")
rx_records = []
for i, pid in enumerate(patient_ids):
    drug = "SGLT2i" if treatment[i] == 1 else "DPP4i"
    rx_records.append({
        "patient_id": pid,
        "drug_class": drug,
        "rx_date": start_dates[i],
        "days_supply": np.random.choice([30, 90], p=[0.4, 0.6])
    })
    # 10% of patients are NOT new users (had prior exposure within 180-day washout)
    if np.random.rand() < 0.10:
        rx_records.append({
            "patient_id": pid,
            "drug_class": drug,
            "rx_date": start_dates[i] - pd.Timedelta(days=np.random.randint(30, 150)),
            "days_supply": 30
        })
prescriptions = pd.DataFrame(rx_records)

# 4. Diagnoses Table (ICD-10 Codes for T2DM, Comorbidities, and Outcome: Heart Failure Hospitalization)
# True treatment effect: SGLT2i reduces 1-year Heart Failure hospitalization risk (OR ~ 0.68)
outcome_logit = -2.4 - 0.40 * treatment + 0.95 * has_baseline_cvd + 0.70 * has_ckd + 0.03 * (ages - 60)
outcome_prob = 1 / (1 + np.exp(-outcome_logit))
hf_outcome = np.random.binomial(1, outcome_prob)

dx_records = []
for i, pid in enumerate(patient_ids):
    idx_dt = start_dates[i]
    # All patients have Type 2 Diabetes (E11.9) prior to index
    dx_records.append({"patient_id": pid, "icd10_code": "E11.9", "dx_date": idx_dt - pd.Timedelta(days=np.random.randint(30, 365))})
    if has_baseline_cvd[i]:
        dx_records.append({"patient_id": pid, "icd10_code": "I25.10", "dx_date": idx_dt - pd.Timedelta(days=np.random.randint(10, 300))})
    if has_hypertension[i]:
        dx_records.append({"patient_id": pid, "icd10_code": "I10", "dx_date": idx_dt - pd.Timedelta(days=np.random.randint(10, 300))})
    if has_ckd[i]:
        dx_records.append({"patient_id": pid, "icd10_code": "N18.3", "dx_date": idx_dt - pd.Timedelta(days=np.random.randint(10, 300))})
    if hf_outcome[i]:
        # Outcome occurs 15 to 365 days AFTER index date
        dx_records.append({"patient_id": pid, "icd10_code": "I50.9", "dx_date": idx_dt + pd.Timedelta(days=np.random.randint(15, 365))})

diagnoses = pd.DataFrame(dx_records)

# 5. Labs Table (Baseline HbA1c with out-of-range errors)
hba1c_vals = np.round(np.random.normal(8.2, 1.3, N_PATIENTS), 1)
hba1c_vals = np.clip(hba1c_vals, 5.5, 14.0)
hba1c_vals[np.random.choice(N_PATIENTS, 12, replace=False)] = 99.9  # Impossible lab value

labs = pd.DataFrame({
    "patient_id": patient_ids,
    "lab_name": "HbA1c",
    "lab_value": hba1c_vals,
    "lab_date": start_dates - pd.to_timedelta(np.random.randint(1, 90, N_PATIENTS), unit="D")
})

# Save to CSV
patients.to_csv("data/raw/patients.csv", index=False)
prescriptions.to_csv("data/raw/prescriptions.csv", index=False)
diagnoses.to_csv("data/raw/diagnoses_icd10.csv", index=False)
labs.to_csv("data/raw/labs.csv", index=False)

print("Raw clinical datasets generated successfully in data/raw/")