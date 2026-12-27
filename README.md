# clinical-rwe-diabetes-omop-pipeline
End-to-end Clinical Data &amp; RWE Python pipeline: EHR data quality checks, OMOP CDM v5.4 ETL, 1:1 Propensity Score Matching, and Kaplan-Meier/Cox survival analysis evaluating SGLT2i vs. DPP-4i in Type 2 Diabetes.

# Real-World Comparative Effectiveness Study: SGLT2i vs. DPP-4i in Type 2 Diabetes

An end-to-end **Clinical Data Analytics & Real-World Evidence (RWE)** Python pipeline evaluating the 1-year risk of Heart Failure (HF) hospitalisation among Type 2 Diabetes Mellitus (T2DM) patients initiating **SGLT2 inhibitors (SGLT2i)** versus **DPP-4 inhibitors (DPP-4i)**.

This project demonstrates the complete lifecycle of observational healthcare data—from raw EHR/claims quality assurance and **OMOP CDM v5.4** standardisation to causal inference (**Propensity Score Matching**) and time-to-event survival analysis (**Kaplan-Meier & Cox Proportional Hazards**).

---

## Study Design & Methodology

* **Design:** Retrospective, New-User, Active-Comparator Cohort Study
* **Population:** Adults with Type 2 Diabetes (`ICD-10: E11.9`) initiating SGLT2i (Treated) or DPP-4i (Active Comparator)
* **Washout Period:** 180-day pre-index washout to exclude prevalent users and prevent prevalent-user bias
* **Baseline Covariates:** Age, Sex, BMI, Baseline HbA1c, Cardiovascular Disease (`I25.10`), Hypertension (`I10`), and Chronic Kidney Disease (`N18.3`) captured strictly on or before the index date to prevent look-ahead bias
* **Primary Outcome:** 1-year Heart Failure hospitalisation (`ICD-10: I50.9`) occurring 1–365 days post-index

---

## Pipeline Architecture

| Script | Role Alignment | Core Functionality |
| :--- | :--- | :--- |
| `01_generate_clinical_data.py` | Data Simulation | Generates 4 relational EHR/claims tables (`N = 2,500`) with realistic clinical flaws (duplicates, out-of-range labs, missing BMI) and confounding by indication. |
| `02_clinical_data_cleaning.py` | Clinical Data Analyst | Executes automated clinical edit checks (age/HbA1c plausibility ranges), deduplication, referential integrity, sex-stratified median imputation, and outputs `data_quality_audit.csv`. |
| `03_rwe_cohort_builder.py` | RWE Analyst | Enforces the 180-day new-user washout, assigns index dates, performs ICD-10 baseline phenotyping, and flags 1-year HF outcomes. |
| `04_rwe_propensity_and_analysis.py` | RWE / Biostats Analyst | Estimates propensity scores (Logistic Regression), performs 1:1 Nearest-Neighbor Matching (`caliper = 0.2 * SD(logit PS)`), validates balance (`|SMD| < 0.10`), and runs Logit, Kaplan-Meier, Log-Rank, and Cox PH models. |
| `05_omop_cdm_etl.py` | Clinical Data / OHDSI | Transforms cleaned source tables into **OMOP CDM v5.4** schema (`person`, `drug_exposure`, `condition_occurrence`, `measurement`) using SNOMED CT, LOINC, and ATC concept IDs. |

---

## Key Results & Diagnostics

* **Matched Cohort:** `[Insert Matched Pairs]` 1:1 matched pairs (`N = [Insert Total Matched N]`)
* **Covariate Balance:** All 7 baseline covariates achieved post-match `|SMD| < 0.10`
* **Naive Unadjusted Odds Ratio:** `[Insert Naive OR]` (95% CI: `[Lo - Hi]`)
* **PSM-Adjusted Odds Ratio:** `[Insert PSM OR]` (95% CI: `[Lo - Hi]`)
* **PSM Cox Hazard Ratio (HR):** `[Insert HR]` (95% CI: `[Lo - Hi]`, Log-Rank `p = [Insert p-value]`)

### Visual Outputs
*(Generated automatically in `outputs/`)*
* **Covariate Balance (Love Plot):** `outputs/love_plot_balance.png`
* **Common Support Check:** `outputs/propensity_score_overlap.png`
* **Heart Failure-Free Survival:** `outputs/kaplan_meier_curve.png`

---

## How to Run Locally

```bash
# 1. Clone the repository
git clone [https://github.com/](https://github.com/)<your-username>/rwe-diabetes-study.git
cd rwe-diabetes-study

# 2. Install dependencies
pip install pandas numpy scikit-learn statsmodels lifelines matplotlib seaborn

# 3. Execute the pipeline in sequence
python 01_generate_clinical_data.py
python 02_clinical_data_cleaning.py
python 03_rwe_cohort_builder.py
python 04_rwe_propensity_and_analysis.py
python 05_omop_cdm_etl.py
