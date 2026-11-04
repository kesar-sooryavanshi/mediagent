# MediAgent: MIMIC-IV-ED Demo Dataset Inspection & ML Feasibility Report

**Project Title**: MediAgent – Multi-Agent AI System for Healthcare Triage and Clinical Report Generation  
**Dataset**: MIMIC-IV-ED Demo (v2.2)  
**Inspection Date**: 2026-10-31  
**Report Location**: `training/reports/dataset_inspection_report.md`  
**Execution Script**: `training/scripts/inspect_mimic_dataset.py`  

---

## Executive Summary

As part of the initial data engineering and machine learning preparation phase for **MediAgent**, a thorough audit of the repository architecture and the newly placed **MIMIC-IV-ED Demo dataset** was conducted.

### Key Inspection Takeaways:
1. **Existing Architecture**: MediAgent contains a functional multi-agent clinical pipeline (FastAPI + React/TypeScript + SQLite) driven by 6 specialized agents (Intake, Triage, Safety, Evidence, Critic, Report) with an existing synthetic Gradient Boosting baseline (`GBMService`).
2. **Dataset Loaded**: Six compressed clinical tables were verified inside `dataset/ed/` (`diagnosis.csv.gz`, `edstays.csv.gz`, `medrecon.csv.gz`, `pyxis.csv.gz`, `triage.csv.gz`, `vitalsign.csv.gz`).
3. **Core Triage Target**: `triage.csv.gz` contains **222 encounters** across **64 unique patients**. The target variable `acuity` represents the Emergency Severity Index (ESI levels 1 to 5).
4. **Class Distribution & Imbalance**: 207 cases are labeled with acuity; 15 are unassigned (6.8%). Significant class imbalance is observed: ESI 2 (43.7%) and ESI 3 (40.5%) dominate; ESI 1 represents 8.1%; ESI 4 represents only 0.9% (2 cases); and ESI 5 is completely absent (0%).
5. **Real-world Clinical Data Quality Issues**:
   - **Temperature**: Entry recorded as `36.5` (Celsius entry requiring conversion to 97.7°F).
   - **Blood Pressure**: Diastolic BP entry of `879.0 mmHg` (physiological anomaly / typo requiring sanitization).
   - **Pain Score**: Mixed free-text responses (`"unable"`, `"Critical"`, `"ett"` [intubated], `"UA"` [unable to assess], `"o"` instead of 0, and out-of-bounds `13`).
6. **Data Leakage Risk**: Downstream columns such as `disposition`, `hadm_id`, `outtime`, `diagnosis`, and `pyxis` medications are strictly post-triage events and must be quarantined from model training.
7. **Split Recommendation**: 35 of the 64 patients (54.7%) have multiple ED visits (one patient has 23 visits). **A patient-level Grouped split on `subject_id` is mandatory** to prevent cross-partition leakage.
8. **Feasibility Verdict**: The demo dataset is suitable for a **proof-of-concept pipeline validation, feature engineering verification, and baseline architecture test**, but is statistically insufficient for standalone clinical deployment due to small sample size ($N=207$ labeled) and absence of ESI level 5.

---

## 1. Project Structure Findings

An architectural review of the existing MediAgent codebase revealed the following components:

```
clinix/
├── backend/
│   ├── app/
│   │   ├── main.py                     # FastAPI application entrypoint
│   │   ├── core/                       # Database config (SQLite), security, settings
│   │   ├── models/domain.py            # SQLAlchemy database models
│   │   ├── schemas/domain.py           # Pydantic validation schemas
│   │   ├── api/router.py               # REST API endpoints (Case, Report, GBM, Audit)
│   │   ├── agents/                     # Specialized Clinical AI Agents
│   │   │   ├── base.py                 # Abstract base agent with execution tracking
│   │   │   ├── intake_agent.py         # Agent A: Patient presentation parsing
│   │   │   ├── triage_agent.py         # Agent B: ESI Acuity rule-based calculator
│   │   │   ├── safety_agent.py         # Agent C: Red flags & vital trigger gating
│   │   │   ├── evidence_agent.py       # Agent D: Vector retrieval of clinical evidence
│   │   │   ├── critic_agent.py         # Agent E: Hallucination & contradiction auditor
│   │   │   └── report_agent.py         # Agent F: Clinical synthesis & PDF report writer
│   │   ├── workflows/orchestrator.py   # MultiAgentOrchestrator state machine
│   │   ├── retrieval/vector_store.py   # ChromaDB vector store wrapper
│   │   └── services/
│   │       ├── gbm_service.py          # Gradient Boosting & Explainability (SHAP/LIME)
│   │       ├── evaluation_service.py   # Metric computation and evaluation runs
│   │       └── report_export_service.py# PDF/HTML export generation
│   └── mediagent.db                    # SQLite persistent relational store
├── frontend/                           # React 18 + TypeScript + Vite + Tailwind UI
├── dataset/                            # MIMIC-IV-ED Demo dataset files
│   └── ed/                             # Emergency Department tables (.csv.gz)
├── training/
│   ├── scripts/                        # Dataset inspection & preprocessing scripts
│   └── reports/                        # Visual charts, summaries, and Markdown audit reports
└── venv/ / mediagent-env/              # Python 3.14 environments
```

### Existing Model Integrations:
- **`triage_agent.py`**: Operates deterministically using ESI 4th Edition decision rules (combining chief complaint keyword matching and vital sign threshold escalation).
- **`gbm_service.py`**: Houses a `GradientBoostingClassifier` with `GridSearchCV`, `shap.TreeExplainer`, and `lime.lime_tabular.LimeTabularExplainer`. Previously trained on a synthetic 1,000-record triage simulation dataset.

### Python Environment & Dependencies:
- **Active Environment**: `venv` (Python 3.14.3) and `mediagent-env` (Python 3.14.3).
- **Machine Learning & Analytics Stack**: `pandas 3.0.6/3.1.0`, `scikit-learn 1.9.1`, `numpy 2.5.3/2.5.4`, `scipy 1.18.1`, `shap 0.54.1`, `lime 0.2.0.1`, `matplotlib 3.11.2`, `seaborn 0.13.2`, `xgboost 3.4.1`.
- **Backend Stack**: `fastapi 0.162.0`, `uvicorn 0.54.0`, `sqlalchemy 2.1.4`, `pydantic 2.14.0`.

---

## 2. MIMIC-IV-ED Demo Dataset Discovery

All dataset files inside `dataset/ed/` were successfully detected and verified:

| File Name | Compressed Size | Uncompressed Dimensions | Primary Key / Keys | Clinical Domain |
| :--- | :--- | :--- | :--- | :--- |
| `triage.csv.gz` | 5.36 KB | **222 rows × 11 columns** | `stay_id` | Initial emergency triage vitals & complaint |
| `edstays.csv.gz` | 6.11 KB | **222 rows × 9 columns** | `stay_id`, `subject_id` | ED encounter timestamps, demographics, disposition |
| `vitalsign.csv.gz` | 14.95 KB | **1,038 rows × 11 columns** | `stay_id`, `charttime` | Longitudinal nursing vital signs charted during stay |
| `diagnosis.csv.gz` | 8.78 KB | **545 rows × 6 columns** | `stay_id`, `seq_num` | Post-visit ICD-9 / ICD-10 diagnostic codes |
| `medrecon.csv.gz` | 38.73 KB | **2,764 rows × 9 columns** | `stay_id`, `charttime` | Medication reconciliation upon arrival |
| `pyxis.csv.gz` | 12.14 KB | **1,082 rows × 7 columns** | `stay_id`, `charttime` | Automated pharmacy dispensing records in ED |

---

## 3. Detailed Inspection of `triage.csv.gz`

### 3.1 Schema & Missing Values
`triage.csv.gz` contains exactly 222 patient encounters:

| Column Name | Data Type | Non-Null Count | Null Count | Null % | Unique Values | Description / Clinical Meaning |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `subject_id` | `int64` | 222 | 0 | 0.00% | 64 | Unique patient identifier |
| `stay_id` | `int64` | 222 | 0 | 0.00% | 222 | Unique emergency department encounter ID |
| `temperature` | `float64` | 196 | 26 | 11.71% | 42 | Body temperature (predominantly °F) |
| `heartrate` | `float64` | 198 | 24 | 10.81% | 70 | Heart rate (beats per minute) |
| `resprate` | `float64` | 199 | 23 | 10.36% | 13 | Respiratory rate (breaths per minute) |
| `o2sat` | `float64` | 198 | 24 | 10.81% | 14 | Pulse oximetry oxygen saturation (%) |
| `sbp` | `float64` | 199 | 23 | 10.36% | 85 | Systolic blood pressure (mmHg) |
| `dbp` | `float64` | 199 | 23 | 10.36% | 65 | Diastolic blood pressure (mmHg) |
| `pain` | `object` | 201 | 21 | 9.46% | 18 | Patient-reported pain score (0–10 or text) |
| `acuity` | `float64` | 207 | 15 | 6.76% | 4 | **Target: Emergency Severity Index (1–5)** |
| `chiefcomplaint` | `object` | 222 | 0 | 0.00% | 182 | Free-text reason for emergency presentation |

### 3.2 Numeric Feature Descriptive Statistics

| Feature | Count | Mean | Std Dev | Min | 25% | Median | 75% | Max |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `temperature` | 196 | 97.79 | 4.48 | 36.50* | 97.60 | 98.10 | 98.50 | 100.30 |
| `heartrate` | 198 | 91.17 | 18.89 | 43.00 | 77.00 | 89.50 | 104.00 | 157.00 |
| `resprate` | 199 | 18.14 | 3.01 | 14.00 | 16.00 | 18.00 | 18.00 | 32.00 |
| `o2sat` | 198 | 97.69 | 2.70 | 78.00 | 97.00 | 98.00 | 100.00 | 100.00 |
| `sbp` | 199 | 136.95 | 27.83 | 70.00 | 116.50 | 136.00 | 154.50 | 218.00 |
| `dbp` | 199 | 77.04 | 59.27 | 42.00 | 62.00 | 72.00 | 82.50 | 879.00* |
| `acuity` | 207 | 2.37 | 0.65 | 1.00 | 2.00 | 2.00 | 3.00 | 4.00 |

*\*Noteworthy clinical anomalies: Min temp `36.5` (°C entry); Max DBP `879.0` (data entry typo).*

---

## 4. Target Variable Analysis (`acuity`)

The target variable for triage prediction is the **Emergency Severity Index (ESI)** score, an internationally recognized 5-tier triage algorithm:

- **Level 1**: Resuscitation (immediate life-saving intervention needed)
- **Level 2**: Emergent (high-risk situation, confusional state, severe pain, or vital danger zone)
- **Level 3**: Urgent (stable, but requiring multiple diagnostic/therapeutic resources)
- **Level 4**: Less Urgent (stable, anticipated to need 1 resource e.g., simple X-ray)
- **Level 5**: Non-Urgent (stable, anticipated 0 resources e.g., suture removal, prescription refill)

### 4.1 Class Distribution Breakdown

| ESI Acuity Class | Clinical Urgency | Encounter Count | Overall % ($N=222$) | Labeled % ($N=207$) |
| :---: | :--- | :---: | :---: | :---: |
| **1.0** | Resuscitation | 18 | 8.11% | 8.70% |
| **2.0** | Emergent / High-Risk | 97 | 43.69% | 46.86% |
| **3.0** | Urgent | 90 | 40.54% | 43.48% |
| **4.0** | Less Urgent | 2 | 0.90% | 0.97% |
| **5.0** | Non-Urgent | 0 | **0.00%** | **0.00%** |
| **NaN** | Missing / Unassigned | 15 | 6.76% | — |
| **Total** | | **222** | **100.00%** | **100.00%** |

### 4.2 Class Distribution Chart

The visualization below depicts the severe skew toward ESI 2 and 3, the rarity of ESI 1 and 4, and the complete absence of ESI 5:

![Triage Acuity Distribution](file:///c:/Users/Pintoo%20Kumar/OneDrive/Desktop/Projects/clinix/training/reports/triage_acuity_distribution.png)

### 4.3 Missing Target Context
Inspection of the 15 records with `acuity = NaN` revealed that their vitals were also completely unrecorded (`NaN`). Their chief complaints included:
- `"PICC EVAL"`
- `"FACIAL DROOP"`
- `"MVC/INTUBATED TRAUMA"`
- `"S/P ARREST"`
- `"HEAD BLEED"`

**Clinical Context**: These patients bypassed standard ED triage screening desks due to emergent pre-hospital direct alerts (e.g. trauma code, cardiac arrest in transit, stroke fast-track, direct ICU bed placement). In supervised learning, these rows cannot serve as training targets and must be excluded or evaluated separately.

---

## 5. Clinical Features & Physiological Distribution

### 5.1 Vital Signs & Pain Analysis
The generated multi-panel distribution below illustrates the physiological spread of available clinical vital signs:

![Triage Clinical Features Distribution](file:///c:/Users/Pintoo%20Kumar/OneDrive/Desktop/Projects/clinix/training/reports/triage_clinical_features_distribution.png)

1. **Temperature**: Normal mean at 98.1°F. One record with `36.5` represents an inadvertent recording in Celsius ($36.5 \times \frac{9}{5} + 32 = 97.7^\circ\text{F}$).
2. **Heart Rate**: Mean 91.2 bpm; range 43 to 157 bpm. Tachycardia (>100 bpm) is present in 31% of encounters, serving as an important clinical escalation indicator.
3. **Respiratory Rate**: Mean 18.1 bpm; range 14 to 32 bpm. Tachypnea (>20 bpm) is present in 12% of encounters.
4. **Oxygen Saturation**: Mean 97.7%; minimum 78%. Hypoxia ($<92\%$) occurs in 3.5% of cases.
5. **Blood Pressure**: Mean SBP 136.9 mmHg; DBP has an anomalous record at 879 mmHg. Normalizing DBP by filtering erroneous entries yields a physiological median of 72 mmHg.
6. **Pain Score**: Pain is documented as an alphanumeric string in raw data:
   - 82 patients reported `0` (no pain).
   - 87 patients reported severe pain (`5` to `10`).
   - 21 missing (`NaN`).
   - 11 non-numeric entries: `"unable"`, `"Critical"`, `"ett"`, `"UA"`, `"uta"`. These represent intubated, comatose, or severely distressed patients who cannot provide a verbal pain rating.

### 5.2 Chief Complaint Text Features
Out of 222 encounters, there are **182 unique chief complaints**. The most frequent complaints include:
- `Abd pain` (Abdominal pain)
- `Chest pain`
- `Altered mental status`
- `Dyspnea` (Shortness of breath)
- `HEAD BLEED`
- `BRBPR` (Bright red blood per rectum)
- `SEIZURE`

---

## 6. Machine Learning Feasibility Analysis

### 6.1 Usable Input Features (Pre-Triage & At-Triage)
To ensure strict clinical validity, only information known at the triage intake station may be used as model inputs:

1. **Vital Signs (Continuous / Numeric)**:
   - `temperature` (normalized to °F)
   - `heartrate` (bpm)
   - `resprate` (breaths/min)
   - `o2sat` (%)
   - `sbp` (systolic blood pressure, mmHg)
   - `dbp` (diastolic blood pressure, mmHg)
   - `shock_index` (derived feature: $\frac{\text{heartrate}}{\text{sbp}}$)
   - `mean_arterial_pressure` (derived feature: $\text{dbp} + \frac{\text{sbp} - \text{dbp}}{3}$)
   - `pulse_pressure` (derived feature: $\text{sbp} - \text{dbp}$)
2. **Patient Reported Pain**:
   - `pain_score_numeric` (0 to 10 scale)
   - `pain_unable_to_assess` (binary indicator for intubated/critical patients)
3. **Patient Demographics & Presentation Mode (from `edstays.csv.gz`)**:
   - `gender` (M/F categorical)
   - `race` (categorical)
   - `arrival_transport` (e.g. `WALK IN`, `AMBULANCE`, `HELICOPTER`)
4. **Chief Complaint (Text / Categorical)**:
   - TF-IDF or clinical keyword embeddings (e.g., chest pain, shortness of breath, altered mental status, trauma).

### 6.2 Data Leakage Prevention (Strict Exclusions)
The following fields from linked tables are generated **after triage evaluation** and MUST be quarantined:

| Table | Leaking Column | Reason for Exclusion |
| :--- | :--- | :--- |
| `edstays` | `disposition` | ED discharge outcome (e.g. `ADMITTED`, `HOME`, `EXPIRED`) determined at end of stay. |
| `edstays` | `hadm_id` | Inpatient hospital admission identifier assigned only if admitted to inpatient ward/ICU. |
| `edstays` | `outtime` / `ed_los` | ED departure time and length of stay are post-triage outcomes. |
| `diagnosis` | `icd_code` / `icd_title` | Final clinical billing diagnoses coded post-treatment. |
| `vitalsign` | Subsequent vital signs | Dynamic vitals charted during inpatient ED stay (post-triage). |
| `pyxis` | Medication dispenses | Medications administered by ED nurses during clinical management. |

### 6.3 Train / Validation / Test Splitting Strategy
**Critical Finding**: 35 of the 64 unique patients (54.7%) returned to the emergency department for repeat visits. One subject had 23 separate admissions.

- **Naive Random Split (Rejected)**: Randomly shuffling `stay_id` rows would place visits from the same individual into both training and testing sets. The model would memorize patient-specific baseline vitals and chronic diagnoses, severely inflating test accuracy.
- **Recommended Splitting Methodology**:
  - **Patient-Level Grouped Splitting**: Use `GroupKFold` or `GroupShuffleSplit` partitioned on `subject_id`.
  - **Stratified Group Split**: Ensure the minority ESI classes (ESI 1 and ESI 4) are balanced across training, validation, and test sets while maintaining complete separation of patients.
  - Recommended split ratio: **70% Train (approx. 45 patients), 15% Validation (approx. 9 patients), 15% Test (approx. 10 patients)**.

### 6.4 Suitable Target Formulation for Preliminary Modeling
Given that ESI 4 has only 2 samples and ESI 5 has 0 samples:
1. **5-Class Classification**: Infeasible on demo dataset because ESI 5 does not exist and ESI 4 cannot support separate train/test splits.
2. **Binary High-Acuity vs Low-Acuity Formulation (Recommended for Demo)**:
   - **Target**: `high_acuity = 1` for ESI 1 and ESI 2; `high_acuity = 0` for ESI 3 and ESI 4.
   - Distribution: High Acuity ($N=115$, 55.6%) vs Standard/Low Acuity ($N=92$, 44.4%).
   - This provides a balanced, clinically meaningful benchmark (predicting which patients require immediate/urgent resuscitation vs standard bed placement).
3. **3-Class Formulation (Alternative)**:
   - Class 1 (Critical: ESI 1, $N=18$), Class 2 (Emergent: ESI 2, $N=97$), Class 3 (Urgent/Non-critical: ESI 3+4, $N=92$).

### 6.5 Preprocessing Recommendations
1. **Temperature Normalization**:
   $$\text{If } \text{temperature} < 50.0 \implies \text{temperature} = \text{temperature} \times 1.8 + 32$$
2. **Blood Pressure Sanitization**:
   - Filter or clip DBP where $\text{dbp} > \text{sbp}$ or $\text{dbp} > 250$ mmHg.
3. **Pain Score Parsing**:
   - Convert numeric strings to integer range $[0, 10]$.
   - Cap values $> 10$ to $10$.
   - Create binary flag `pain_unresponsive_or_critical = 1` for text entries (`"unable"`, `"critical"`, `"ett"`).
4. **Missing Value Imputation**:
   - Vital signs missing at triage are typically "Missing Not At Random" (MNAR).
   - Use median imputation grouped by age/gender, accompanied by missingness indicator flags (`temperature_is_missing`).
5. **Chief Complaint Processing**:
   - Standardize text (lowercasing, punctuation stripping).
   - Extract clinical symptom flags (e.g., `has_chest_pain`, `has_dyspnea`, `has_altered_mental`, `has_trauma`, `has_abdominal_pain`).

---

## 7. Limitations of Using the Demo Dataset

1. **Restricted Sample Size**: $N = 222$ encounters ($N = 207$ with recorded triage acuity) across 64 patients. This is suitable for pipeline scaffolding and baseline testing, but lacks power for statistical convergence of complex deep learning architectures.
2. **Truncated Acuity Spectrum**: ESI Level 5 is absent, and ESI Level 4 has only 2 examples. The demo dataset cannot evaluate full 5-tier classification.
3. **Single-Institution Bias**: MIMIC-IV-ED originates solely from Beth Israel Deaconess Medical Center (Boston, MA); demographic distributions and triage nursing protocols may not generalize to community emergency care.
4. **Synthetic De-identification Offsets**: Timestamps are randomly shifted into future centuries (e.g. years 2125–2175) to preserve patient privacy, preventing alignment with calendar-based seasonal disease peaks.

---

## 8. Summary of Machine Learning Feasibility

| Assessment Dimension | Rating | Technical Rationale |
| :--- | :---: | :--- |
| **Data Completeness** | **Good** | Core triage vitals and chief complaints are present in $>88\%$ of records. |
| **Pipeline Scaffolding** | **Excellent** | Perfect alignment between MIMIC-IV-ED tables and MediAgent's `GBMService` and `TriageAgent`. |
| **Binary Triage Prediction** | **Feasible** | $N=207$ allows high-risk (ESI 1/2) vs standard (ESI 3/4) classification with cross-validation. |
| **Full 5-Tier ESI Prediction** | **Infeasible on Demo** | Requires full MIMIC-IV-ED dataset ($>400,000$ records) to cover ESI 4 and ESI 5 reliably. |
| **Data Leakage Safety** | **Strict Protocol Defined** | Post-triage features (disposition, labs, admissions) strictly identified and isolated. |

---

## 9. Recommended Next Steps (Awaiting User Confirmation)

Before initiating actual model training, the following structured sequence is recommended:

1. **Step 1: Build the Data Preprocessing & Feature Engineering Module** (`training/scripts/prepare_triage_dataset.py`):
   - Implements temperature unit conversion, DBP clipping, pain score parsing, and derived shock index.
   - Merges demographics (`gender`, `arrival_transport`) from `edstays.csv.gz`.
   - Exports a clean, leak-free training parquet/CSV file.
2. **Step 2: Define the Split & Cross-Validation Scheme**:
   - Implement `GroupKFold` ($K=5$) grouped on `subject_id`.
3. **Step 3: Baseline Model Architecture**:
   - Benchmark a Baseline Logistic Regression vs Gradient Boosting (LightGBM/XGBoost/sklearn GBM).
   - Compute Area Under the ROC Curve (AUROC), PR-AUC, F1-score, and Confusion Matrices.
4. **Step 4: Bridge Trained Model into MediAgent Multi-Agent Workflow**:
   - Replace the synthetic generator in `gbm_service.py` with the calibrated MIMIC-trained model artifact.

---
*Report generated automatically by MediAgent Research Inspection Suite. All raw artifacts stored in `training/reports/`.*
