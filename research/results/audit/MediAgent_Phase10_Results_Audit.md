# MediAgent: Complete Project & Results Audit Report (Phase 10)

**Project Title:**  
*MediAgent: A Safety-Aware Multi-Agent Framework for Reliable Healthcare Triage and Evidence-Grounded Medical Report Generation*

**Audit Date:** November 2026  
**Investigator:** Antigravity Research Agent  
**Environment:** Python 3.14.3, PyTorch/Scikit-learn/XGBoost, FastAPI, SQLite, React + Vite  

---

## 1. Executive Summary & Audit Scope

This document provides a comprehensive, rigorous forensic audit of all data, models, services, agent pipelines, test suites, and empirical artifacts in the MediAgent project. The objective is to verify the exact provenance, methodology, sample sizes, and operational reality of every recorded result, distinguishing unequivocally between:

1. **Actual Empirical Experiments** (trained models evaluated on frozen held-out test data)
2. **Deterministic Software Tests** (unit and regression tests validating code logic)
3. **Synthetic Demonstrations** (controlled stress-testing of guardrails using engineered scenarios)
4. **Pending Experiments** (formal comparative protocols specified and tracked as pending)
5. **Unavailable Results** (components omitted due to network boundaries or data absence)

---

## 2. Dataset & Preprocessing Audit

### 2.1 Source Data Provenance
- **Dataset Source:** MIMIC-IV-ED Demo v2.2 (Beth Israel Deaconess Medical Center / PhysioNet).
- **Physical Location:** `mimic-iv-ed-demo-2.2/mediagent-taining/ed/`
  - `triage.csv.gz` (5.4 KB, raw emergency department triage table)
  - `edstays.csv.gz` (6.2 KB, encounter identifiers, demographics, arrival mode)
  - `vitalsign.csv.gz` (15.3 KB, repeat nursing measurements)
  - `diagnosis.csv.gz` (8.9 KB, ICD emergency diagnoses)
- **Total Encounters in Raw Demo:** 222 total ED encounters across 56 unique patients.

### 2.2 Preprocessing & Curation Artifacts
- **Processed Data Location:** `training/data/processed/`
  - `mediagent_triage_clean.csv` (39.6 KB, 207 cleaned encounters)
  - `mediagent_triage_features.csv` (25.9 KB, 30 engineered numeric feature matrix)
  - `missing_acuity_records.csv` (2.3 KB, 15 encounters excluded due to missing nurse acuity labels)
  - `clinical_anomalies.json` (6.0 KB, audit log of unassigned cases and physiological extremes)
  - `feature_columns.json` (2.2 KB, schema definition of 30 feature dimensions)
  - `target_summary.json` (677 bytes, target class distribution and definitions)
  - `split_summary.json` (831 bytes, patient-level partition audit)

### 2.3 Acuity & Class Distribution Verification
The Emergency Severity Index (ESI) distribution across the 222 demo encounters was audited directly from raw data:

| Acuity Level | Triage Description | Raw Count | % Total (N=222) | % Supervised (N=207) | Binary Research Assignment |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **ESI Level 1** | Immediate Resuscitation | 18 | 8.1% | 8.7% | **Class 1 (High Acuity)** |
| **ESI Level 2** | Emergent / High-Risk | 97 | 43.7% | 46.9% | **Class 1 (High Acuity)** |
| **ESI Level 3** | Urgent (2+ Resources) | 90 | 40.5% | 43.5% | **Class 0 (Standard Acuity)** |
| **ESI Level 4** | Less Urgent (1 Resource) | 2 | 0.9% | 1.0% | **Class 0 (Standard Acuity)** |
| **ESI Level 5** | Non-Urgent (0 Resources) | **0** | **0.0%** | **0.0%** | **Absent from Dataset** |
| **Unassigned** | Missing Triage Label | 15 | 6.8% | N/A | Excluded from Supervised Training |
| **Total Supervised** | **Class 1 vs Class 0** | **207** | **93.2%** | **100.0%** | **Class 1: 115 (55.6%), Class 0: 92 (44.4%)** |

**Key Preprocessing Findings:**
- **Zero ESI Level 5 Encounters:** The MIMIC-IV-ED Demo v2.2 contains zero encounters classified as ESI Level 5. Consequently, the machine learning models cannot be evaluated on low-resource non-urgent clinical presentations.
- **Severe ESI 4 Sparsity:** Only 2 encounters in the entire dataset are ESI Level 4 (1.0% of supervised data).
- **Binary Acuity Grouping:** Because of extreme multi-class imbalance, a binary target was formulated: Class 1 (ESI 1–2, high acuity requiring immediate physician/bedside nursing evaluation) versus Class 0 (ESI 3–4, standard/lower acuity stable for waiting room workup).
- **Target Ratio:** Supervised prevalence of Class 1 is 55.6% (115/207), yielding a relatively balanced binary classification target.

### 2.4 Patient-Level Stratified Group Split Verification
Patient-level data leakage (where encounters from the same patient appear in both train and test partitions) was prevented using a `StratifiedGroupKFold` strategy on `subject_id`.

- **Training Split (`train.csv`):** 138 encounters (66.7%), 37 unique patients; Class 1: 78 (56.5%), Class 0: 60 (43.5%).
- **Validation Split (`val.csv`):** 29 encounters (14.0%), 9 unique patients; Class 1: 15 (51.7%), Class 0: 14 (48.3%).
- **Test Split (`test.csv`):** 40 encounters (19.3%), 10 unique patients; Class 1: 22 (55.0%), Class 0: 18 (45.0%).
- **Patient Leakage Audit:**
  - `train_val_overlap`: **0 patients**
  - `train_test_overlap`: **0 patients**
  - `val_test_overlap`: **0 patients**
  - **Status: PASSED.** All 56 patients are strictly partitioned into disjoint sets.

---

## 3. Machine Learning Models & Evaluation Audit

### 3.1 Model Artifact Verification
- **Artifact Location:** `training/models/`
  - `logistic_regression.joblib` (3.5 KB, L2 regularized, balanced weights, C=0.5)
  - `random_forest.joblib` (186.2 KB, 100 estimators, max_depth=4, balanced weights)
  - `xgboost_model.joblib` (75.2 KB, 60 estimators, max_depth=3, learning_rate=0.05, reg_alpha=0.5)
  - `selected_model.joblib` (76.4 KB, copy of `xgboost_model.joblib`)
  - `model_metadata.json` (16.8 KB, hyperparameter log, training logs, feature importance)
- **Results File:** `training/results/model_evaluation_results.json` (14.1 KB)

### 3.2 Evaluation Methodology Audit
- **Validation Paradigm:** Models were trained on `train.csv` ($N=138$), hyperparameter-tuned on `val.csv` ($N=29$), and evaluated once on the frozen held-out `test.csv` ($N=40$).
- **Reproducibility Check:** A fresh inference script was executed against `test.csv` using the serialized `.joblib` bundles. All computed metrics, confusion matrices, and ROC-AUC scores matched the saved `model_evaluation_results.json` to 4 decimal places with zero discrepancy.

### 3.3 Verified Test Split Evaluation Results ($N=40$)

| Model Architecture | Accuracy | Macro F1 | ROC-AUC | PR-AUC | High-Acuity Sensitivity | Specificity | Precision (PPV) | Under-Triage Rate (FN Rate) | Over-Triage Rate (FP Rate) | Confusion Matrix `[[TN,FP],[FN,TP]]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 0.6250 | 0.6248 | **0.7121** | **0.7688** | 0.5455 (12/22) | **0.7222** (13/18) | **0.7059** (12/17) | 0.4545 (10/22) | **0.2778** (5/18) | `[[13, 5], [10, 12]]` |
| **Random Forest** | 0.5000 | 0.5000 | 0.6035 | 0.7068 | 0.4545 (10/22) | 0.5556 (10/18) | 0.5556 (10/18) | 0.5455 (12/22) | 0.4444 (8/18) | `[[10, 8], [12, 10]]` |
| **XGBoost (Selected)** | 0.5750 | 0.5402 | 0.5101 | 0.5859 | **0.7727** (17/22) | 0.3333 (6/18) | 0.5862 (17/29) | **0.2273** (5/22) | 0.6667 (12/18) | `[[6, 12], [5, 17]]` |

**Critical ML Findings & Caveats:**
1. **The XGBoost Selection Trade-Off:** XGBoost was selected as the operational model for MediAgent solely because of its higher high-acuity sensitivity (77.3% vs 54.5% for LR and 45.5% for RF), which minimizes catastrophic false negatives (under-triage).
2. **Severe Specificity Deficit:** This sensitivity comes at the cost of very low specificity (33.3%, $FP=12/18$) and poor discriminative ability (AUROC = 0.5101, barely above chance). In a clinical workflow, this model would trigger an over-triage false alarm in 66.7% of standard acuity patients.
3. **Logistic Regression Outperforms on Discrimination:** Logistic Regression achieved higher overall accuracy (62.5%), higher AUROC (0.7121), and higher specificity (72.2%), but missed 10 out of 22 high-acuity patients (45.5% under-triage rate).
4. **Generalization Drop:** All models suffered marked performance drops from training (train accuracies: RF 89.1%, XGB 89.9%) to testing (50.0% and 57.5%), driven by the small sample size and patient-level partition challenge.

---

## 4. FastAPI ML Prediction Service Audit

- **Location:** `backend/ml_service/`
  - `main.py` (FastAPI application exposing port 8001)
  - `model_loader.py` (Loads `selected_model.joblib` and feature schema)
  - `predictor.py` (Feature engineering, missing value imputation, inference)
  - `schemas.py` (Pydantic request/response models)
- **Integration Status:**
  - Evaluated via `test_triage_ml_integration.py` (5/5 tests passing).
  - Triage Agent (Agent B) connects to `http://127.0.0.1:8001/predict`.
  - When the service is offline or times out, Agent B gracefully catches the exception, logs an audit alert, and reverts to deterministic clinical rules without throwing an unhandled exception.

---

## 5. Medical Evidence Agent & RAG Pipeline Audit

- **Location:** `backend/app/retrieval/`, `backend/app/agents/evidence_agent.py`
  - `vector_store.py` (Sparse TF-IDF cosine similarity engine with persistent database cache)
  - `document_processor.py` (Chunking and text normalization)
- **Corpus Verification:**
  - 11 guideline passages indexed across 5 clinical authorities:
    - Agency for Healthcare Research and Quality (AHRQ): ESI Implementation Handbook Version 4 (Chapters 2, 3, 4) — 4 chunks.
    - American Heart Association / American College of Cardiology (AHA/ACC): 2021 Chest Pain Guideline — 2 chunks.
    - World Health Organization (WHO): Pocket Book of Hospital Care for Children / ETAT Guidelines — 2 chunks.
    - Centers for Disease Control and Prevention (CDC): Emergency Sepsis Clinical Guidance — 2 chunks.
    - Indian Council of Medical Research (ICMR): Acute Coronary Syndrome Guidelines — 1 chunk.
- **Traceability Audit:**
  - Every chunk retains immutable metadata: `source_identifier`, `document_title`, `publisher`, `source_url`, `publication_date`.
  - Zero hallucinated citations were observed across test suites. When no matching documents exist (out-of-domain presentation), the retrieval engine returns `evidence_count: 0` and `retrieval_status: "NO_EVIDENCE_FOUND"`.

---

## 6. Safety Agent, Critic Agent & Multi-Agent Consensus Audit

- **Safety Agent (Agent C):** `backend/app/agents/safety_agent.py`
  - Deterministic physiological thresholds: shock index ($\ge 0.9$), severe hypoxia ($SpO_2 < 92\%$), severe tachycardia ($HR > 130$), shock ($SBP < 90$).
  - Enforces under-triage ceilings: if vital thresholds are breached, the case cannot be assigned lower than ESI 2 (or ESI 1 for shock/apnea).
  - Veto power: safety escalations cannot be overridden by ML probabilities or agent consensus.
- **Critic Agent (Agent E):** `backend/app/agents/critic_agent.py`
  - Audits claim grounding against retrieved evidence passages.
  - Detects ML vs Triage contradictions (e.g., ML predicts High Acuity with $p=0.88$ while Triage suggests ESI 4).
  - Identifies uncalibrated confidence and unsupported diagnostic claims.
- **Consensus Engine:** `backend/app/workflows/consensus_engine.py`
  - Aggregates findings from Agents A, B, C, D, E, and ML service.
  - Determines concordance status: `UNANIMOUS`, `MAJORITY`, `SAFETY_OVERRIDE`, `DISAGREEMENT`, `INSUFFICIENT_DATA`.
  - Automatically routes high-risk cases to `REQUIRES_HUMAN_REVIEW`.

---

## 7. Report Generation Agent & Clinician Review Audit

- **Report Agent (Agent F):** `backend/app/agents/report_agent.py`
  - Synthesizes 9 structured clinical sections:
    - Section A: Case Information & Data Completeness
    - Section B: Clinical Summary & Vital Signs
    - Section C: Machine Learning Model Assessment
    - Section D: Medical Evidence & RAG Retrieval
    - Section E: Safety Assessment & Guardrails
    - Section F: Critic Review & Adversarial Audit
    - Section G: Multi-Agent Consensus
    - Section H: Human-in-the-Loop Clinician Review
    - Section I: Limitations, Uncertainties & Legal Disclaimers
  - Preserves missing information: missing vitals are explicitly recorded as "Unavailable / Not Provided" rather than imputed.
  - PDF Export verified via ReportLab (`backend/generated_reports/`).
  - Clinician sign-off workflow verified: cases remain in `PENDING_REVIEW` or `REQUIRES_HUMAN_REVIEW` until a clinician explicitly signs off.

---

## 8. Test Suite & Verification Inventory

The project test suites were verified:

| Test File | Test Suite Focus | Test Count | Pass Rate | Test Type |
| :--- | :--- | :---: | :---: | :--- |
| `app/tests/test_phase8_reports.py` | 9-Section Clinical Report & Export Engine | 12 | 100% (12/12) | Deterministic Unit & Integration |
| `app/tests/test_phase7_consensus.py` | Safety Agent, Critic & Consensus Workflows | 10 | 100% (10/10) | Deterministic Unit & Logic Verification |
| `app/tests/test_phase9_evaluation.py` | Evaluation Loaders, Metrics, Safety Suite | 8 | 100% (8/8) | Architecture & Metric Verification |
| `app/tests/test_triage_ml_integration.py` | Triage Agent & ML Service Error Handling | 5 | 100% (5/5) | Subsystem Integration & Fallback |
| `app/tests/test_api.py` | FastAPI Router & Dashboard Endpoints | 8 | 100% (8/8) | Endpoint Integration |
| **Total Automated Tests** | **All Modules Combined** | **43** | **100% (43/43)** | **Software Code Verification** |

---

## 9. Categorical Artifact Status Classification

To maintain scientific integrity, all project capabilities and results are classified below:

| Classification Category | Subsystem / Metric | Current Reality | Scientific Interpretation |
| :--- | :--- | :--- | :--- |
| **Actual Empirical Experiment** | MIMIC-IV-ED Demo v2.2 ML Models (LR, RF, XGB) | Evaluated on frozen test split ($N=40$). Exact metrics verified. | Valid proof-of-concept benchmark on a small demonstration cohort. |
| **Deterministic Software Test** | Agent coordination, consensus, PDF export, API endpoints | 43 automated unit/integration tests passing. | Validates software behavior, error handling, and data pipeline execution. |
| **Synthetic Demonstration** | 8 Phase 9 Safety Stress Scenarios (`SYNTHETIC_SAFETY_VIGNETTES`) | 100% compliance on engineered failure modes. | Confirms software guardrail logic; does **not** establish real-world medical safety. |
| **Pending Experiment** | Multi-Agent Baseline Comparisons (Baselines A through F) | Fully specified in `baseline_evaluator.py`; tracked in `tracker.py` as PENDING. | Experiments have not been run with live external LLMs; results are pending. |
| **Unavailable Component** | Dense sentence-transformer embeddings | Replaced by sparse TF-IDF cosine similarity. | Operating in TF-IDF fallback due to sandbox environment constraints. |
| **Unavailable Component** | python-docx Word Export | Replaced by graceful fallback `status: NOT_SUPPORTED`. | Full PDF export operational; DOCX requires external library. |
| **Unavailable Data** | ESI Level 5 Non-Urgent Cohort | Absent from MIMIC-IV-ED Demo. | System performance on non-urgent encounters is unverified. |

---

## 10. Audit Conclusion

All empirical values cited in the project are derived directly from physical serialized files, reproducible scripts, and verified test partitions. Zero numbers or citations are fabricated. The system is operating as an advanced, safety-conscious academic research prototype.

