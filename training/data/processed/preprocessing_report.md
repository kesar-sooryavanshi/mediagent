# MediAgent – Data Preprocessing & Feature Engineering Report (Phase 2)

**Pipeline Version**: 1.0.0  
**Execution Script**: [`training/scripts/prepare_triage_dataset.py`](file:///c:/Users/Pintoo%20Kumar/OneDrive/Desktop/Projects/clinix/training/scripts/prepare_triage_dataset.py)  
**Processed Dataset Location**: [`training/data/processed/mediagent_triage_clean.csv`](file:///c:/Users/Pintoo%20Kumar/OneDrive/Desktop/Projects/clinix/training/data/processed/mediagent_triage_clean.csv)  
**Date**: 2026-10-31  

---

## 1. Executive Summary

Phase 2 of the **MediAgent** data pipeline transforms raw MIMIC-IV-ED Demo tables into a clean, leakage-free, clinically validated dataset prepared for supervised machine learning experimentation.

### Key Preprocessing Achievements:
- **Encounter Cleaned**: 207 labeled encounters across 56 unique patients processed with zero duplicate `stay_id` values.
- **Unassigned Acuity Quarantined**: 15 records lacking triage acuity (trauma / arrest bypass encounters) isolated into [`training/data/processed/missing_acuity_records.csv`](file:///c:/Users/Pintoo%20Kumar/OneDrive/Desktop/Projects/clinix/training/data/processed/missing_acuity_records.csv).
- **Target Formulation**: Original ESI labels preserved in `esi_acuity`. Research binary target `target` formulated:
  - **High Acuity (`1`)**: ESI 1 & ESI 2 $\rightarrow 115$ encounters (55.56%)
  - **Standard/Lower Acuity (`0`)**: ESI 3 & ESI 4 $\rightarrow 92$ encounters (44.44%)
- **Clinical Anomalies Cleaned & Logged**:
  - Normalized temperature entry from Celsius (36.5°C) to 97.7°F.
  - Eliminated impossible diastolic blood pressure entry (879.0 mmHg).
  - Cleaned alphanumeric pain strings into 0-10 numeric scale, preserving non-numeric responses (`"unable"`, `"critical"`, `"ett"`) in a dedicated indicator.
- **Feature Engineering**: Engineered 30 triage-station input features across 5 functional clinical groups.
- **Patient-Level Data Splitting**: Strict `StratifiedGroupKFold` on `subject_id` generated Train ($N=138$), Validation ($N=29$), and Test ($N=40$) partitions with **zero patient overlap**.
- **Data Leakage Quarantine**: Strict exclusion of post-triage tables (`diagnosis`, `pyxis`, `vitalsign`) and downstream outcomes (`disposition`, `hadm_id`, `outtime`).
- **Validation**: All 7 validation checks passed.

---

## 2. Target Variable Preparation

The primary triage target is the **Emergency Severity Index (ESI)** (values 1.0 to 5.0).

### 2.1 Original ESI Acuity vs Binary Target
| Original ESI Acuity | Clinical Description | Raw Count | Supervised Count | Binary Target Assignment | Prevalence in Supervised Cohort |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **1.0** | Resuscitation (Immediate life threat) | 18 | 18 | **1 (High Acuity)** | 8.70% |
| **2.0** | Emergent (High-risk, vital instability) | 97 | 97 | **1 (High Acuity)** | 46.86% |
| **3.0** | Urgent (Stable, 2+ resources) | 90 | 90 | **0 (Standard Acuity)** | 43.48% |
| **4.0** | Less Urgent (Stable, 1 resource) | 2 | 2 | **0 (Standard Acuity)** | 0.97% |
| **5.0** | Non-Urgent (Stable, 0 resources) | 0 | 0 | — | 0.00% (Absent in demo) |
| **NaN** | Unassigned / Pre-hospital alert | 15 | 0 | *Excluded from supervised* | — |
| **Total** | | **222** | **207** | | **100.00%** |

> **IMPORTANT CLINICAL GOVERNANCE NOTE**:  
> The binary classification target ($1 = \text{High Acuity (ESI 1-2)}$, $0 = \text{Standard Acuity (ESI 3-4)}$) is an empirical **research simplification** designed for preliminary machine learning experiments on small-scale datasets. It **does NOT constitute a clinical decision rule** and cannot substitute for multidisciplinary emergency nurse triage assessment.

### 2.2 Analysis of Excluded Missing Acuity Cohort ($N = 15$)
The 15 encounters with unassigned acuity were isolated into a dedicated audit file [`missing_acuity_records.csv`](file:///c:/Users/Pintoo%20Kumar/OneDrive/Desktop/Projects/clinix/training/data/processed/missing_acuity_records.csv).
- **Arrival Mode**: 14 of 15 (93.3%) arrived via `AMBULANCE`; 1 was `UNKNOWN`.
- **Hospital Outcome**: 12 of 15 (80.0%) were directly `ADMITTED` to inpatient beds or ICU.
- **Chief Complaints**: `"MVC/INTUBATED TRAUMA"`, `"S/P ARREST"`, `"RESP ARREST"`, `"HEAD BLEED"`, `"CAR VS POLE"`, `"FACIAL DROOP"`, `"SEIZURE"`.
- **Reason for Missingness**: Patients in extreme physiological distress or severe trauma are transferred directly to resuscitation bays or trauma suites, bypassing standard nurse intake triage documentation desks.

---

## 3. Data Cleaning & Clinical Anomaly Log

All sanitization actions were applied deterministically without fabricating synthetic data:

| Stay ID | Feature | Raw Value | Cleaned Value | Action Taken | Clinical Rationale |
| :---: | :---: | :---: | :---: | :--- | :--- |
| **34992024** | `temperature` | `36.5` | `97.7` | Converted °C $\rightarrow$ °F | Value $< 50.0$ represents entry in Celsius ($36.5 \times 1.8 + 32 = 97.7^\circ\text{F}$). |
| **37298974** | `dbp` | `879.0` | `NaN` (Imputed) | Set to NaN, flagged `dbp_na = 1` | Diastolic BP of 879 mmHg is physiologically impossible (data entry typo). |
| **Multiple (11)** | `pain` | `"unable"`, `"ett"`, `"critical"`, `"ua"` | `NaN` (Imputed) | Flagged `pain_unable_to_assess = 1` | Non-verbal/critical patient unable to provide numeric pain score. |
| **30279522** | `pain` | `"o"` | `0.0` | Mapped typo to 0.0 | Entry of letter 'o' for digit '0'. |
| **31422731** | `pain` | `"13"` | `10.0` | Capped to 10.0 | Numeric score $> 10$ exceeds standard 0-10 clinical pain scale. |

### Missingness Handling Strategy:
- **Explicit Indicators**: Binary indicators (`temperature_na`, `heartrate_na`, `resprate_na`, `o2sat_na`, `sbp_na`, `dbp_na`, `pain_na`) preserve the clinical informativeness of missing measurements.
- **Train-Safe Imputation**: Missing continuous values were imputed using **median values computed exclusively on the Training partition**, ensuring zero test-set leakage.

---

## 4. Feature Manifest (30 Input Features)

All 30 engineered features are strictly restricted to data captured at or before the triage evaluation:

```json
{
  "vital_signs_numeric": [
    "temperature",
    "heartrate",
    "resprate",
    "o2sat",
    "sbp",
    "dbp",
    "pain_numeric"
  ],
  "derived_physiological_metrics": [
    "shock_index",
    "pulse_pressure",
    "mean_arterial_pressure",
    "shock_index_elevated"
  ],
  "vital_missingness_indicators": [
    "temperature_na",
    "heartrate_na",
    "resprate_na",
    "o2sat_na",
    "sbp_na",
    "dbp_na",
    "pain_na",
    "pain_unable_to_assess"
  ],
  "presentation_and_demographics": [
    "gender_male",
    "arrival_ambulance"
  ],
  "chief_complaint_clinical_categories": [
    "cc_chest_pain",
    "cc_shortness_of_breath",
    "cc_abdominal_pain",
    "cc_altered_mental",
    "cc_neurological",
    "cc_trauma",
    "cc_fever_infection",
    "cc_cardiac_arrest_or_syncope",
    "cc_hemorrhage"
  ]
}
```

### 4.1 Demographic Feature Policy (Fairness Analysis)
- `gender_male`: Included (0 = Female, 1 = Male).
- `race`: **Preserved in `mediagent_triage_clean.csv` for fairness and subgroup bias audits, but deliberately excluded from the active ML feature set** (`feature_columns.json`) to prevent disparate impact and algorithmic bias.

---

## 5. Patient-Level Splitting & Partition Distribution

To prevent cross-partition leakage from repeat emergency department visitors (one subject visited 23 times), patient-level partitioning was conducted using `StratifiedGroupKFold` on `subject_id`:

| Partition | Encounter Count ($N$) | Unique Patients | High Acuity ($1$) | Standard Acuity ($0$) | High Acuity Rate (%) | Patient Overlap |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train** | 138 (66.7%) | 37 (66.1%) | 78 | 60 | **56.52%** | **0 (None)** |
| **Validation** | 29 (14.0%) | 9 (16.1%) | 15 | 14 | **51.72%** | **0 (None)** |
| **Test** | 40 (19.3%) | 10 (17.9%) | 22 | 18 | **55.00%** | **0 (None)** |
| **Total** | **207 (100%)** | **56 (100%)** | **115** | **92** | **55.56%** | **Zero Overlap** |

---

## 6. Data Leakage Prevention Audit

The following downstream tables and columns are **strictly excluded** from model inputs:

| Source Table | Excluded Leaking Column | Reason for Quarantine |
| :--- | :--- | :--- |
| `edstays.csv.gz` | `disposition` | ED discharge outcome (admitted, home, expired) determined hours after triage. |
| `edstays.csv.gz` | `hadm_id` | Inpatient hospital admission identifier generated post-triage. |
| `edstays.csv.gz` | `outtime`, `ed_los` | Discharge timestamp and length of ED stay. |
| `diagnosis.csv.gz` | `icd_code`, `icd_title` | Final clinical billing diagnoses determined at discharge. |
| `vitalsign.csv.gz` | Longitudinal vitals | Serial nursing vitals charted during inpatient ED stay. |
| `pyxis.csv.gz` | Medication dispenses | Medications dispensed by ED nurses during care. |
| `medrecon.csv.gz` | In-depth reconciliations | Post-triage pharmacy reconciliation. |

---

## 7. Validation Checklist

| Check Description | Validation Status | Evidence |
| :--- | :---: | :--- |
| **1. No duplicate `stay_id`** | **PASSED** | 207 unique stays in 207 rows. |
| **2. No missing targets in supervised cohort** | **PASSED** | 0 nulls in `target`. |
| **3. Zero patient overlap across splits** | **PASSED** | $\text{Train} \cap \text{Val} = \emptyset$, $\text{Train} \cap \text{Test} = \emptyset$, $\text{Val} \cap \text{Test} = \emptyset$. |
| **4. Zero post-triage leakage in features** | **PASSED** | Quarantine audit confirmed 0 leaking columns in feature manifest. |
| **5. Original ESI labels preserved** | **PASSED** | Column `esi_acuity` contains original labels $[1.0, 4.0]$. |
| **6. No impossible values silently retained** | **PASSED** | Temp $\in [94^\circ\text{F}, 105^\circ\text{F}]$, DBP $\in [42, 130\text{ mmHg}]$. |
| **7. Zero NaNs in active features** | **PASSED** | 30 engineered features fully populated via train-safe median imputation. |

---

## 8. Unresolved Limitations & Recommendations for Model Training

1. **Small Sample Size ($N = 207$)**: The MIMIC-IV-ED demo provides a compact proof-of-concept cohort. While sufficient for baseline model benchmarking (e.g. Logistic Regression, Random Forest, XGBoost), cross-validation variance will be relatively high.
2. **Absence of ESI Level 5**: The demo dataset lacks non-urgent ESI 5 encounters. Multiclass 5-tier classification cannot be performed reliably without the full MIMIC-IV-ED dataset.
3. **Repeated Cross-Validation Recommended**: Given the small test set ($N=40$), model performance should be evaluated via both hold-out test set metrics and 5-fold Stratified Group Cross-Validation on the training/validation data.
