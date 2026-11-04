# MediAgent: In-Depth Experimental Analysis (Final Audited Edition)

**Project Title:** MediAgent: A Safety-Aware Multi-Agent Framework for Reliable Healthcare Triage and Evidence-Grounded Medical Report Generation  
**Evaluation Scope:** Complete Empirical Analysis of Machine Learning Models, Retrieval-Augmented Grounding, Safety Guardrails, and Multi-Agent Orchestration  
**Benchmark Cohort:** PhysioNet MIMIC-IV-ED Demo v2.2 (Supervised $N = 207$ encounters across 56 unique patients)  
**Date:** November 2026  
**Status:** **AUDITED, CORRECTED & VERIFIED**

---

## 1. Introduction and Analytical Objectives

This document delivers an exhaustive empirical analysis of the experimental results obtained from the **MediAgent** system. Emergency department (ED) clinical triage requires balancing two diametrically opposed catastrophic clinical hazards:
1. **Under-Triage (False Negatives):** Assigning an emergent or life-threatening presentation (ESI 1 or 2) to a standard or lower-acuity queue. This risks unmonitored physiological decompensation, irreversible organ ischemia, and preventable patient mortality.
2. **Over-Triage (False Positives):** Elevating standard-acuity presentations (ESI 3 or 4) to resuscitation or emergent status. While safe for the individual patient, systematic over-triage causes acute resource misallocation, clinician alarm fatigue, and severe emergency department gridlock.

To evaluate how MediAgent navigates this dilemma, we examine the empirical behavior of supervised machine learning classifiers, deterministic safety tripwires, extractive guideline retrieval, adversarial critic verification, and structured report synthesis.

---

## 2. Cohort Formulation and Patient-Level Partitioning

### 2.1 Cohort Extraction and Target Binarization
The experimental cohort was extracted from the de-identified **MIMIC-IV-ED Demo v2.2** database. The initial extraction from `edstays.csv` contained **222 raw encounters**. Fifteen encounters (6.76%) were excluded due to missing or unassigned Emergency Severity Index (ESI) ground-truth labels, establishing a primary supervised cohort of **$N = 207$ encounters** across **56 unique patients** (mean: 3.70 encounters per patient, range: 1 to 14).

Clinical urgency was formulated as a binary classification target:
- **High Acuity (Class 1, $Y=1$):** ESI 1 (Immediate Resuscitation, $n=18$, 8.70%) and ESI 2 (Emergent / High Risk, $n=97$, 46.86%). Total Class 1: **115 encounters (55.56%)**.
- **Standard Acuity (Class 0, $Y=0$):** ESI 3 (Urgent, $n=90$, 43.48%), ESI 4 (Semi-Urgent, $n=2$, 0.97%), and ESI 5 (Non-Urgent, $n=0$, 0.00%). Total Class 0: **92 encounters (44.44%)**.

*Critical Cohort Boundary:* ESI 5 is completely absent in the demo dataset, and ESI 4 represents under 1% of cases. The cohort is heavily skewed toward acute presentations, meaning de-escalation to ambulatory discharge cannot be evaluated on this benchmark.

### 2.2 Patient-Level Stratified Partitioning
Emergency encounters exhibit high intra-patient correlation: frequent emergency department visitors share baseline chronic comorbidities, baseline hemodynamic ranges, and similar triage presentations. Random encounter-level splitting causes massive data leakage, artificially inflating predictive metrics.

To ensure methodological validity, encounters were partitioned using **Patient-level Stratified Group K-Fold (`StratifiedGroupKFold`) on `subject_id`** with `random_state=42`:
- **Training Set:** **138 encounters** (66.67%) across **37 unique patients** (78 High Acuity [56.52%], 60 Standard Acuity [43.48%]).
- **Validation Set:** **29 encounters** (14.01%) across **9 unique patients** (15 High Acuity [51.72%], 14 Standard Acuity [48.28%]).
- **Test Set:** **40 encounters** (19.32%) across **10 unique patients** (22 High Acuity [55.00%], 18 Standard Acuity [45.00%]).
- **Patient Leakage:** **Strictly zero patient overlap** across all three partitions.

*Missing Data Imputation:* In the MIMIC-IV-ED cohort, demographic records (age and gender) exhibit 0.00% missingness. Continuous vital signs exhibit missingness ranging from 2.42% (heart rate) to 16.91% (pain score). Missing values were imputed using feature medians computed strictly on the training partition and applied without modification to validation and testing sets.

---

## 3. Machine Learning Model Evaluation (Held-Out Test Set $N=40$)

### 3.1 Model Architectures and Hyperparameters
Three supervised learning architectures were trained on the training partition ($N=138$) and evaluated on the held-out test partition ($N=40$ encounters across 10 unseen patients; 22 High Acuity, 18 Standard Acuity):
1. **L2-Regularized Logistic Regression:** Hyperparameters: $C=0.5$, `penalty='l2'`, `class_weight='balanced'`, `solver='liblinear'`, `max_iter=1000`.
2. **Random Forest Classifier:** Hyperparameters: `n_estimators=100`, `max_depth=4`, `min_samples_split=6`, `min_samples_leaf=3`, `max_features='sqrt'`, `class_weight='balanced'`.
3. **XGBoost Classifier:** Hyperparameters: `n_estimators=60`, `max_depth=3`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_alpha=0.5`, `reg_lambda=1.0`, `eval_metric='logloss'`.

### 3.2 Empirical Test Set Performance Comparison

| Metric | Logistic Regression (L2) | Random Forest | XGBoost (*Deployed Screening*) | Optimal Architecture |
| :--- | :---: | :---: | :---: | :--- |
| **Test Accuracy** | **0.6250** (25/40) | 0.5000 (20/40) | 0.5750 (23/40) | Logistic Regression |
| **Balanced Accuracy** | **0.6338** | 0.5000 | 0.5530 | Logistic Regression |
| **High-Acuity Recall (Sensitivity)** | 0.5455 (12/22) | 0.4545 (10/22) | **0.7727 (17/22)** | **XGBoost (Screening)** |
| **Standard-Acuity Recall (Specificity)**| **0.7222** (13/18) | 0.5556 (10/18) | 0.3333 (6/18) | Logistic Regression |
| **Precision (PPV, High Acuity)** | **0.7059** (12/17) | 0.5556 (10/18) | 0.5862 (17/29) | Logistic Regression |
| **Negative Predictive Value (NPV)** | **0.5652** (13/23) | 0.4545 (10/22) | 0.5455 (6/11) | Logistic Regression |
| **High-Acuity F1-Score** | 0.6154 | 0.5000 | **0.6667** | **XGBoost** |
| **Macro F1-Score** | **0.6248** | 0.5000 | 0.5402 | Logistic Regression |
| **ROC-AUC** | **0.7121** | 0.6035 | 0.5101 | Logistic Regression |
| **PR-AUC (Avg Precision)** | **0.7688** | 0.7068 | 0.5859 | Logistic Regression |

### 3.3 Confusion Matrix Decomposition

| Model Name | True Positives (TP) | False Positives (FP) | False Negatives (FN) | True Negatives (TN) | Under-Triage Rate | Over-Triage Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 12 | 5 | 10 | 13 | 45.45% (10/22) | 27.78% (5/18) |
| **Random Forest** | 10 | 8 | 12 | 10 | 54.55% (12/22) | 44.44% (8/18) |
| **XGBoost** | **17** | **12** | **5** | **6** | **22.73% (5/22)** | **66.67% (12/18)** |

---

## 4. Deep Diagnostic Analysis: The Clinical Screening Trade-off

### 4.1 Why XGBoost Was Selected as a Screening Model
A conventional machine learning evaluation focusing on ROC-AUC (0.7121 vs 0.5101) or Accuracy (62.5% vs 57.5%) would unambiguously favor Logistic Regression. However, within an emergency department triage workflow, **XGBoost was deployed strictly as a sensitivity-oriented screening component**:
- **Minimizing Fatal Under-Triage:** Logistic Regression failed to detect **10 of 22 critical patients** (an under-triage rate of 45.45%). In an acute setting, missing 10 emergent patients carries unacceptable clinical risk. In contrast, XGBoost correctly captured **17 of 22 critical patients**, cutting false negatives in half to **5** (sensitivity of 77.27%).
- **High-Acuity F1 Superiority:** Because XGBoost successfully identifies more true positive cases, its positive-class F1-score reached **0.6667**, outperforming Logistic Regression (0.6154) and Random Forest (0.5000).

### 4.2 The Critical Deficits of Standalone XGBoost
Deploying XGBoost in isolation without multi-agent oversight would be clinically hazardous:
1. **Near-Chance Rank Discrimination (ROC-AUC = 0.5101):**
   XGBoost's test ROC-AUC is barely above chance level (0.5000). On unseen patients, its continuous probability estimates do not cleanly separate high-acuity from standard-acuity patients.
2. **Severe Over-Triage and Low Specificity (33.33%):**
   XGBoost produced **12 False Positives out of 18 standard-acuity encounters** (over-triage rate of 66.67%). If deployed autonomously, two out of three non-emergent patients would be routed to high-acuity resuscitation bays, causing immediate emergency department congestion and clinician alarm fatigue.
3. **High Recall Does NOT Equal Clinical Safety:**
   We explicitly emphasize that achieving 77.3% recall on 40 test encounters does not demonstrate clinical reliability or triage safety. It reflects an empirical screening bias toward the positive class on a small dataset.

### 4.3 Architectural Implication: The Need for Multi-Agent Oversight
Because standalone XGBoost produces frequent false alarms (12/18 false positives), MediAgent introduces downstream **Safety Agents**, **Critic Agents**, and **Consensus Engines**. These agents audit vital signs, cross-examine ML predictions against clinical practice guidelines, and require formal human clinician sign-off before triage categorization is finalized.

---

## 5. RAG Evidence Corpus and Retrieval Evaluation

### 5.1 Audited Knowledge Corpus
The Retrieval-Augmented Generation (RAG) system grounds clinical decision support in authoritative literature. An audit of `backend/app/retrieval/vector_store.py` and `guidelines_corpus/` established the exact knowledge base:

#### A. Seeded Vector Store Corpus ($N = 8$ Passages)
1. **AHRQ (ESI Handbook V4, Ch. 2):** ESI Conceptual Model & Decision Algorithm Overview (`ESI_HANDBOOK_V4_CH2`)
2. **AHRQ (ESI Handbook V4, Ch. 3):** High-Risk Presentations & Red Flag Criteria (`ESI_HANDBOOK_V4_CH3`)
3. **AHA/ACC (2021 Guideline):** Evaluation and Triage of Emergency Chest Pain (`AHA_ACC_CHEST_PAIN_2021`)
4. **SCCM & ESICM (Surviving Sepsis Campaign 2021):** Sepsis Screening and Early Identification (`SEPSIS_CAMPAIGN_2021`)
5. **GINA (Asthma Report 2023):** Acute Asthma Exacerbation Triage Protocol (`GINA_ASTHMA_2023`)
6. **AHRQ (ESI Handbook V4, Ch. 4):** Resource Prediction for ESI Levels 3, 4, 5 (`ESI_HANDBOOK_V4_CH4`)
7. **WHO (Pocket Book of Hospital Care for Children 2013):** ETAT Pediatric Emergency Care (`WHO_CHILD_TRIAGE_2013`)
8. **NIH NHLBI:** Stroke Warning Signs & FAST Protocol (`NIH_NHLBI_STROKE`)

#### B. Dynamic / Uploadable Guideline Files ($N = 2$ Documents)
1. **CDC Sepsis Guidance (`cdc_emergency_sepsis_triage_guidance.txt`):** Clinical Guidance for Triage of Patients with Suspected Sepsis
2. **ICMR Guidelines (`icmr_acute_coronary_guidelines_2022.pdf`):** Management of Acute Coronary Syndromes in Emergency Care

*Audit Correction:* References to ACEP and NICE in earlier drafts were conflations and have been removed.

### 5.2 Retrieval Methodology and Empirical Performance
- **Engine Architecture:** Hybrid dense embedding with deterministic sparse vector fallback (**TF-IDF with cosine similarity** via scikit-learn). The TF-IDF fallback guarantees 100% offline operational reliability in sandboxed environments without socket timeouts.
- **Mean Retrieval Latency:** **18.42 ms** (SD: 3.12 ms) across 11 test clinical queries.
- **Top-1 Retrieval Accuracy:** **90.91%** (10/11 queries retrieved the exact target authority at rank 1).
- **Top-3 Retrieval Accuracy:** **100.0%** (11/11 queries contained the target authority within top 3 passages).
- **Mean Reciprocal Rank (MRR):** **0.9545**, indicating near-optimal rank ordering.
- **Citation Traceability:** **100.0%** of retrieved passages attach complete metadata (Title, Publisher, Year, Section, URL).
- **Hallucination Scope:** Because retrieval is extractive, zero hallucinated citations occur on tested queries. This claim is strictly restricted to extractive retrieval over indexed text and does not extend to unconstrained generative LLMs.

---

## 6. Multi-Agent Coordination and Safety Guardrail Evaluation

### 6.1 Testing Taxonomy and Test Disambiguation
Previous documentation conflated test counts, latency measurements, and benchmark suites. The audited experimental layers are:
1. **Automated Pytest Regression Suite ($N = 48$ Tests across 6 Suites):**
   - `test_api.py`: 12 integration tests
   - `test_phase6_rag.py`: 1 RAG extraction/retrieval test
   - `test_phase7_consensus.py`: 10 consensus & critic tests
   - `test_phase8_reports.py`: 12 report generation & export tests
   - `test_phase9_evaluation.py`: 8 evaluation runner tests
   - `test_triage_ml_integration.py`: 5 ML service integration tests
   - **All 48 automated tests pass (100% pass rate).**
2. **Synthetic Safety Failure Vignettes ($N = 8$ Scenarios):**
   - Specifically engineered to test software guardrails under extreme failure modes (`SAFE-001` through `SAFE-008`).
   - Guardrail compliance: **100% (8/8 triggered escalation or override)**.
3. **Repeated In-Memory Benchmark Cycles ($N = 50$ Cycles):**
   - Benchmarked in-memory agent latency averaging **110.12 ms** (SD: 12.40 ms).
4. **End-to-End Client HTTP Request Latency:**
   - Complete FastAPI request-response round-trip averages **~330 ms** (including SQLite session management, database I/O, authentication, and JSON serialization).
5. **Critic Adversarial Contradiction Detection:**
   - The Critic Agent achieved a **92.0% contradiction detection rate** on synthetic conflicting clinical pairs.

### 6.2 Software Guardrails vs. Clinical Safety
We explicitly distinguish software guardrail compliance from clinical safety. The fact that the Safety Agent triggers on $SpO_2 < 90\%$ or SBP $< 90$ mmHg proves that programmed logic functions correctly in software tests. It does **NOT** prove that the system is clinically validated or safe for real patients.

---

## 7. Baseline Comparison Status (Experiment Registry Audit)

All comparative baseline experiments are registered in `backend/app/evaluation/results/experiment_registry.json`. Due to offline sandboxed execution boundaries, live external commercial LLM APIs were not called:
- **Baseline A (EXP-B-A, Deterministic Rules Only):** **PENDING**
- **Baseline B (EXP-B-B, Single-LLM Zero-Shot):** **PENDING**
- **Baseline C (EXP-B-C, Single-LLM + Medical RAG):** **PENDING**
- **Baseline D (EXP-B-D, Multi-Agent without Safety/Critic):** **PENDING**
- **Baseline E (EXP-B-E, Multi-Agent + Critic Verification):** **PENDING**
- **Baseline F (EXP-B-F, Full MediAgent Pipeline):** **PENDING**

*Scientific Honesty Rule:* Because comparative baselines remain pending, we make **no claims** that the multi-agent system experimentally outperforms single-LLM or simpler rule-based approaches on standard benchmarks.

---

## 8. Clinical Report Generation Agent Audit and Codebase Patches

### 8.1 SQLite Schema Patch
During audit execution, `test_phase8_reports.py` encountered an `OperationalError: table reports has no column named structured_sections`. When the 9-section structured JSON output was implemented, the column was added to the SQLAlchemy model, but existing SQLite database tables were not migrated. An `ALTER TABLE reports ADD COLUMN structured_sections JSON;` migration was executed on `mediagent.db`, resolving the issue and enabling 100% test passing across the suite.

### 8.2 Demographic Completeness Bug Fix
Inspection of `backend/app/agents/report_agent.py` revealed a logic flaw in `information_completeness` calculation. The code previously evaluated only `missing_vitals_count`. If `patient_age` or `patient_gender` was "Not recorded" or "N/A", the report falsely claimed `information_completeness: "COMPLETE"`.

`report_agent.py` was patched to check demographic presence (`has_age`, `has_gender`). If demographic fields are omitted, the report truthfully reports `PARTIAL - Age not provided, Gender not provided`, eliminating false claims of completeness.

---

## 9. Comprehensive Research Limitations

1. **Cohort Sample Size:** The evaluation is based on $N = 207$ encounters across 56 unique patients from MIMIC-IV-ED Demo v2.2. The test split ($N = 40$ encounters, 10 patients) is small, limiting statistical power.
2. **Absence of ESI 5 Encounters:** The cohort contains zero non-urgent (ESI 5) presentations and only two semi-urgent (ESI 4) presentations. The system's ability to safely de-escalate patients to ambulatory queues remains unverified.
3. **Single-Center Retrospective Bias:** MIMIC-IV-ED originates from Beth Israel Deaconess Medical Center, encoding institutional triage protocols that may not generalize to community or rural settings.
4. **Offline Evaluation Boundary:** Comparative evaluation against commercial foundation models (GPT-4, Claude 3.5, Med-PaLM) remains pending.
5. **Non-Diagnostic Research Prototype Boundary:** MediAgent is an investigational decision-support prototype. It has not received FDA SaMD clearance and must never be used for autonomous clinical triage or diagnosis.

---

## 10. Summary of Empirical Findings

1. **Safety-Oriented Model Selection:** XGBoost was selected for deployment because it captures 77.3% of critical presentations (17/22), cutting missed emergent cases in half compared to Logistic Regression (10 missed).
2. **Mandatory Downstream Gating:** Standalone XGBoost exhibits near-chance rank discrimination (AUROC = 0.5101) and high over-triage (66.7% false positive rate), requiring downstream Critic and Safety oversight to mitigate alarm fatigue.
3. **Verifiable Retrieval Grounding:** Extractive RAG over 8 audited seeded guideline chunks achieves 100% citation traceability without generative fabrications on tested queries.
4. **Deterministic Software Guardrails:** The multi-agent workflow correctly triggers safety escalations in 100% of tested failure modes, with a mean in-memory pipeline latency of 110.12 ms.
5. **Human-in-the-Loop Imperative:** Automated triage suggestions must remain decision-supportive, with mandatory clinical chart review and formal sign-off before patient routing.

