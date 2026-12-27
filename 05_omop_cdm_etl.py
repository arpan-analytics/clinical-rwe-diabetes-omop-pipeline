import os
import pandas as pd

os.makedirs("data/omop_cdm", exist_ok=True)

# 1. Load Cleaned Project Tables
patients = pd.read_csv("data/cleaned/patients_clean.csv")
rx = pd.read_csv("data/cleaned/prescriptions_clean.csv", parse_dates=["rx_date"])
dx = pd.read_csv("data/cleaned/diagnoses_clean.csv", parse_dates=["dx_date"])
labs = pd.read_csv("data/cleaned/labs_clean.csv", parse_dates=["lab_date"])

# ---------------------------------------------------------
# OMOP RULE: person_id must be a unique integer primary key
# ---------------------------------------------------------
patients = patients.reset_index(drop=True)
patients["person_id"] = patients.index + 1
id_map = dict(zip(patients["patient_id"], patients["person_id"]))

# =========================================================
# 1. OMOP TABLE: person
# =========================================================
gender_concept_map = {"M": 8507, "F": 8532}  # OMOP Standard Gender Concepts
REFERENCE_YEAR = 2023

omop_person = pd.DataFrame({
    "person_id": patients["person_id"],
    "gender_concept_id": patients["sex"].map(gender_concept_map),
    "year_of_birth": REFERENCE_YEAR - patients["age"],
    "race_concept_id": 0,             # 0 = No matching concept (not collected)
    "ethnicity_concept_id": 0,
    "person_source_value": patients["patient_id"],
    "gender_source_value": patients["sex"]
})

# =========================================================
# 2. OMOP TABLE: drug_exposure
# =========================================================
# Representative ATC/OMOP class concept IDs (in production, map NDC -> RxNorm via Athena)
drug_concept_map = {
    "SGLT2i": 21600744,  # ATC A10BK: Sodium-glucose co-transporter 2 (SGLT2) inhibitors
    "DPP4i": 21600712    # ATC A10BH: Dipeptidyl peptidase 4 (DPP-4) inhibitors
}

omop_drug_exposure = pd.DataFrame({
    "drug_exposure_id": range(1, len(rx) + 1),
    "person_id": rx["patient_id"].map(id_map),
    "drug_concept_id": rx["drug_class"].map(drug_concept_map),
    "drug_exposure_start_date": rx["rx_date"].dt.strftime("%Y-%m-%d"),
    "drug_exposure_end_date": (rx["rx_date"] + pd.to_timedelta(rx["days_supply"], unit="D")).dt.strftime("%Y-%m-%d"),
    "drug_type_concept_id": 32817,    # EHR prescription record
    "days_supply": rx["days_supply"],
    "drug_source_value": rx["drug_class"]
})

# =========================================================
# 3. OMOP TABLE: condition_occurrence
# =========================================================
# Standard ICD-10-CM -> SNOMED CT OMOP Concept IDs
icd10_to_snomed_map = {
    "E11.9": 201826,    # Type 2 diabetes mellitus
    "I25.10": 317576,   # Coronary arteriosclerosis
    "I10": 320128,      # Essential hypertension
    "N18.3": 46271022,  # Chronic kidney disease
    "I50.9": 316139     # Heart failure
}

omop_condition_occurrence = pd.DataFrame({
    "condition_occurrence_id": range(1, len(dx) + 1),
    "person_id": dx["patient_id"].map(id_map),
    "condition_concept_id": dx["icd10_code"].map(icd10_to_snomed_map).fillna(0).astype(int),
    "condition_start_date": dx["dx_date"].dt.strftime("%Y-%m-%d"),
    "condition_type_concept_id": 32817,  # EHR problem list / encounter diagnosis
    "condition_source_value": dx["icd10_code"]
})

# =========================================================
# 4. OMOP TABLE: measurement (Combines Labs + Baseline BMI)
# =========================================================
# Part A: HbA1c Labs (LOINC 3004410)
meas_labs = pd.DataFrame({
    "person_id": labs["patient_id"].map(id_map),
    "measurement_concept_id": 3004410,   # Hemoglobin A1c/Hemoglobin.total in Blood
    "measurement_date": labs["lab_date"].dt.strftime("%Y-%m-%d"),
    "measurement_type_concept_id": 32856,  # Lab result
    "value_as_number": labs["lab_value"],
    "unit_source_value": "%",
    "measurement_source_value": labs["lab_name"]
})

# Part B: Baseline BMI from patients table (LOINC 3038553)
# Attach earliest Rx date as baseline measurement date for BMI
first_rx = rx.groupby("patient_id")["rx_date"].min().reset_index()
bmi_df = patients[["patient_id", "person_id", "bmi"]].merge(first_rx, on="patient_id", how="left")

meas_bmi = pd.DataFrame({
    "person_id": bmi_df["person_id"],
    "measurement_concept_id": 3038553,   # Body mass index (BMI) [Ratio]
    "measurement_date": bmi_df["rx_date"].dt.strftime("%Y-%m-%d"),
    "measurement_type_concept_id": 32817,  # EHR vitals
    "value_as_number": bmi_df["bmi"],
    "unit_source_value": "kg/m2",
    "measurement_source_value": "BMI"
})

omop_measurement = pd.concat([meas_labs, meas_bmi], ignore_index=True)
omop_measurement.insert(0, "measurement_id", range(1, len(omop_measurement) + 1))

# Save OMOP CDM Tables
omop_person.to_csv("data/omop_cdm/person.csv", index=False)
omop_drug_exposure.to_csv("data/omop_cdm/drug_exposure.csv", index=False)
omop_condition_occurrence.to_csv("data/omop_cdm/condition_occurrence.csv", index=False)
omop_measurement.to_csv("data/omop_cdm/measurement.csv", index=False)

print("=== OMOP CDM v5.4 ETL COMPLETE ===")
print(f"person.csv               : {len(omop_person)} rows")
print(f"drug_exposure.csv        : {len(omop_drug_exposure)} rows")
print(f"condition_occurrence.csv : {len(omop_condition_occurrence)} rows")
print(f"measurement.csv          : {len(omop_measurement)} rows (HbA1c + BMI)")