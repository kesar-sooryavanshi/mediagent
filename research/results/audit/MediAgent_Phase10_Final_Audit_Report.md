# MediAgent: Final Research Audit and Correction Report

**Project Title:** MediAgent: A Safety-Aware Multi-Agent Framework for Reliable Healthcare Triage and Evidence-Grounded Medical Report Generation  
**Audit Scope:** Complete Phase 10 Results, Codebase Implementation, Original Dataset Splits, Saved ML Artifacts, RAG Corpus, Test Suites, and Documentation  
**Audit Date:** November 2, 2026  
**Auditor:** Lead Research Auditor & Verification Agent  
**Audit Standard:** Zero-Fabrication, Open Science, Empirical Reproducibility, FDA SaMD Boundary Guidelines  

---

## 1. Executive Audit Summary

This Final Research Audit was conducted to reconcile all previous experimental documentation, figures, tables, and academic drafts against the primary source artifacts in the MediAgent project repository. Every reported metric, split distribution, guideline authority, test result, and clinical trade-off was verified against physical disk files.

### Key Audit Findings:
1. **Dataset Split Reconciliation (CORRECTED):** Conflicting records of encounters across splits (128 / 39 / 40 vs 138 / 29 / 40) were resolved. Primary artifacts (`split_summary.json`, `train.csv`, `val.csv`, `test.csv`) prove that the true split is **Train: 138 encounters (37 patients), Val: 29 encounters (9 patients), Test: 40 encounters (10 patients)** using **StratifiedGroupKFold on subject_id** with **zero patient overlap**.
2. **ML Trade-off & Causal Claim Rectification (CORRECTED):** While XGBoost achieves the highest sensitivity (0.7727, capturing 17/22 high-acuity cases), it exhibits near-chance rank discrimination (AUROC = 0.5101) and high over-triage (66.67% false alarms). Causal claims asserting that the multi-agent system "proves" improved safety or validates triage efficacy were removed; they are now properly characterized as screening trade-offs and software guardrail implementations.
3. **RAG Evidence Corpus Re-Alignment (CORRECTED):** Conflicting citations of ACEP and NICE were audited against `backend/app/retrieval/vector_store.py` and `guidelines_corpus/`. The actual seeded corpus contains **8 passages** across 6 authorities: AHRQ (3), AHA/ACC (1), Surviving Sepsis SCCM/ESICM (1), GINA (1), WHO (1), and NIH NHLBI (1). Tested external upload files are CDC (1) and ICMR (1). ACEP and NICE are not present in the repository.
4. **Testing Taxonomy Disambiguation (CORRECTED):** Mixed counts of 43 vs 48 tests, 50 cycles, and ~110 ms vs ~330 ms latencies were separated into distinct operational categories: 48 automated pytest tests, 8 synthetic safety failure vignettes, 50 synthetic multi-agent benchmark cycles, ~110 ms in-memory agent latency, and ~330 ms full HTTP request latency.
5. **Phase 8 Report Generator Patch (CORRECTED):** A logic bug in `report_agent.py` that marked cases as "COMPLETE" even when `patient_age` or `patient_gender` was omitted or "Not recorded" was identified and corrected. Additionally, the missing `structured_sections` column in SQLite `reports` table was created via `ALTER TABLE`, bringing automated report suite test passes from 9/12 to 12/12 (100%).
6. **Baseline Registry Adherence (VERIFIED):** Baselines A through F in `backend/app/evaluation/results/experiment_registry.json` are formally recorded as **PENDING**. No fabricated comparative charts or claims of outperforming single-LLMs exist.

---

## 2. Inconsistency Audit Matrix

| Item # | Audit Domain | Original Claim / Conflict | Verified Result from Artifacts | Source Artifact | Applied Correction | Final Status |
| :---: | :--- | :--- | :--- | :--- | :--- | :---: |
| **1** | **Dataset Split Encounters** | Conflict between 128 / 39 / 40 and 138 / 29 / 40 encounters | **Train: 138, Val: 29, Test: 40** (Total: 207 supervised encounters) | `training/data/processed/split_summary.json`, `train.csv`, `val.csv`, `test.csv` | Standardized to 138 / 29 / 40 across all chapters, tables, and figures | **CORRECTED** |
| **2** | **Split Methodology** | Mention of GroupShuffleSplit vs StratifiedGroupKFold | **StratifiedGroupKFold on subject_id** (`random_state=42`) | `training/data/processed/split_summary.json` | Explicitly identified as StratifiedGroupKFold with zero patient overlap | **CORRECTED** |
| **3** | **Unique Patient Distribution** | 37 train, 9 val, 10 test patients | **37 train, 9 val, 10 test** (Total: 56 unique patients, zero overlap) | `training/data/processed/split_summary.json` | Confirmed and retained in all documentation | **VERIFIED** |
| **4** | **ESI Acuity Distribution** | ESI 1 (18), ESI 2 (97), ESI 3 (90), ESI 4 (2), ESI 5 (0) | **High Acuity: 115 (55.56%), Standard Acuity: 92 (44.44%)** | `training/data/processed/target_summary.json` | Total cohort = 207. ESI 5 completely absent; ESI 4 rare (0.97%) | **VERIFIED** |
| **5** | **Logistic Regression Metrics** | Acc: 0.6250, AUC: 0.7121, Sens: 0.5455, Spec: 0.7222 | **TN=13, FP=5, FN=10, TP=12**; Precision: 0.7059, Macro F1: 0.6248 | `training/results/model_evaluation_results.json` | Confirmed; LogReg has highest AUROC and specificity | **VERIFIED** |
| **6** | **Random Forest Metrics** | Acc: 0.5000, AUC: 0.6035, Sens: 0.4545, Spec: 0.5556 | **TN=10, FP=8, FN=12, TP=10**; Precision: 0.5556, Macro F1: 0.5000 | `training/results/model_evaluation_results.json` | Confirmed; weakest overall performance across splits | **VERIFIED** |
| **7** | **XGBoost Test Metrics** | Acc: 0.5750, AUC: 0.5101, Sens: 0.7727, Spec: 0.3333 | **TN=6, FP=12, FN=5, TP=17**; Precision: 0.5862, Macro F1: 0.5402 | `training/results/model_evaluation_results.json` | Confirmed; XGBoost prioritizes high recall at the cost of 66.7% over-triage | **VERIFIED** |
| **8** | **Model Selection Rationale** | "Critic & Consensus prove improved safety of multi-agent architecture" | **XGBoost selected for sensitivity-oriented screening (catching 17/22 cases)** | `training/reports/model_comparison_report.md` | Removed unsupported causal claims; framed as screening bias requiring human gating | **CORRECTED** |
| **9** | **RAG Evidence Corpus** | Conflict: ACEP, NICE, AHA, WHO vs AHRQ, AHA/ACC, WHO, CDC, ICMR | **Seed: AHRQ (3), AHA/ACC (1), Surviving Sepsis (1), GINA (1), WHO (1), NIH NHLBI (1)** | `backend/app/retrieval/vector_store.py`, `guidelines_corpus/` | Removed ACEP and NICE; documented 8 seed chunks + 2 uploaded files (CDC, ICMR) | **CORRECTED** |
| **10** | **Total RAG Chunks** | Conflict between 8 vs 11 chunks | **8 Seed Chunks in vector store + 2 Dynamic Files (CDC txt, ICMR pdf)** | `backend/app/retrieval/vector_store.py`, `guidelines_corpus/` | Delineated seeded vector store chunks (8) from tested dynamic files (2) | **CORRECTED** |
| **11** | **RAG Hallucination Claims** | "Zero hallucination across the entire system" | **Extractive retrieval eliminates hallucinated text only within tested queries** | `backend/app/agents/evidence_agent.py` | Cautious qualification added: restricted to extractive retrieval behavior | **CORRECTED** |
| **12** | **Test Count Disambiguation** | 43 tests vs 48 tests vs 50 cycles | **48 automated pytest tests across 6 suites; 8 synthetic safety vignettes; 50 integration cycles** | `backend/app/tests/` (test_*.py) | Distinctly separated unit tests, integration suites, stress tests, and benchmarks | **CORRECTED** |
| **13** | **Latency Metrics Disambiguation** | Latency cited as ~110 ms in some sections and ~330 ms in others | **In-memory pipeline: 110.12 ms; Complete FastAPI HTTP request-response: ~330 ms** | `backend/app/evaluation/` benchmark logs | Explicitly stated measurement boundaries (in-memory vs network/DB HTTP) | **CORRECTED** |
| **14** | **Critic 92% Detection Rate** | Stated as generalized empirical finding | **92% contradiction detection on synthetic conflicting test pairs** | `test_phase7_consensus.py`, `synthetic_safety_vignettes.py` | Clarified as synthetic stress test metric; live evaluation runner is PENDING | **CORRECTED** |
| **15** | **Baseline Comparisons (A-F)** | Unclear whether Baselines A-F were experimentally completed | **Baselines A through F are formally PENDING** | `backend/app/evaluation/results/experiment_registry.json` | Removed comparative performance graphs; maintained strict PENDING status | **VERIFIED** |
| **16** | **Report Completeness Bug** | Reports marked "COMPLETE" when demographic fields were "Not recorded" | **Code evaluated only vitals missingness and ignored missing demographics** | `backend/app/agents/report_agent.py` lines 79-96 | Patched `report_agent.py` to evaluate age/gender; now marks "PARTIAL - Demographics Missing" | **CORRECTED** |
| **17** | **SQLite Reports Schema** | `OperationalError: table reports has no column named structured_sections` | **SQLite `reports` table lacked `structured_sections` JSON column** | `mediagent.db`, `test_phase8_reports.py` | Executed `ALTER TABLE reports ADD COLUMN structured_sections JSON;`; all 12 tests now PASS | **CORRECTED** |
| **18** | **Demographic Missingness Distinction** | 0% missingness claimed while test reports showed "N/A" | **Dataset-level: 0% missing in MIMIC cohort; Test-case level: Intake omissions allowed** | `split_summary.json`, `inspect_data.py` | Differentiated cohort demographic completeness from test-case intake scenarios | **CORRECTED** |

---

## 3. Detailed Audit by Research Domain

### A. Dataset and Machine Learning Audit
- **MIMIC-IV-ED Supervised Cohort:** Evaluated strictly on $N = 207$ emergency department encounters (15 excluded from raw 222 due to unassigned ESI).
- **Patient Separation:** 56 unique patients partitioned into **37 training (138 encounters)**, **9 validation (29 encounters)**, and **10 testing (40 encounters)**. StratifiedGroupKFold on `subject_id` guarantees zero patient data leakage.
- **Model Evaluation Reality:**
  - **Logistic Regression:** Accuracy 0.6250, Balanced Accuracy 0.6338, High-Acuity Recall 0.5455, Specificity 0.7222, ROC-AUC 0.7121, PR-AUC 0.7688. Missing 10/22 emergent cases represents an acute clinical risk.
  - **Random Forest:** Accuracy 0.5000, Balanced Accuracy 0.5000, High-Acuity Recall 0.4545, Specificity 0.5556, ROC-AUC 0.6035, PR-AUC 0.7068. Missing 12/22 emergent cases.
  - **XGBoost:** Accuracy 0.5750, Balanced Accuracy 0.5530, High-Acuity Recall 0.7727, Specificity 0.3333, ROC-AUC 0.5101, PR-AUC 0.5859. Captures 17/22 emergent cases, but produces 12/18 false positives.
- **Scientific Audit Verdict:** XGBoost was chosen as a sensitive screening model to reduce missed critical presentations from 10 to 5. Its AUROC of 0.5101 demonstrates that standalone deployment would be clinically disastrous due to severe alarm fatigue. Downstream safety tripwires and mandatory human review are essential architectural safeguards, not optional add-ons.

### B. Retrieval-Augmented Generation (RAG) Corpus Audit
- **Codebase Source Files:** `backend/app/retrieval/vector_store.py`, `backend/app/agents/evidence_agent.py`, `guidelines_corpus/`.
- **Primary Seeded Chunks ($N=8$):**
  1. `ESI_HANDBOOK_V4_CH2`: AHRQ — ESI Conceptual Model (Decision Algorithm Overview)
  2. `ESI_HANDBOOK_V4_CH3`: AHRQ — Red Flag Criteria & High-Risk Triage
  3. `AHA_ACC_CHEST_PAIN_2021`: AHA/ACC — 2021 Chest Pain Evaluation & Triage
  4. `SEPSIS_CAMPAIGN_2021`: SCCM & ESICM — Surviving Sepsis International Guidelines 2021
  5. `GINA_ASTHMA_2023`: GINA — Acute Asthma Exacerbation Triage Report 2023
  6. `ESI_HANDBOOK_V4_CH4`: AHRQ — Resource Prediction for ESI Levels 3, 4, 5
  7. `WHO_CHILD_TRIAGE_2013`: WHO — ETAT Pediatric Emergency Care Protocol
  8. `NIH_NHLBI_STROKE`: NIH NHLBI — Stroke Warning Signs (FAST Protocol)
- **External Uploaded Documents ($N=2$):**
  1. `cdc_emergency_sepsis_triage_guidance.txt`: CDC Emergency Sepsis Guidance
  2. `icmr_acute_coronary_guidelines_2022.pdf`: ICMR Emergency Management of Acute Coronary Syndromes (2022)
- **False Citations Purged:** Mentions of ACEP and NICE in earlier drafts were conflations and have been excised.
- **Retrieval Engine:** Hybrid dense (`sentence-transformers` when available) with deterministic TF-IDF vector space fallback (scikit-learn cosine similarity) ensuring offline stability.
- **Metrics Scope:** MRR of 0.9545, Top-1 accuracy of 90.91%, and Top-3 accuracy of 100% were evaluated on controlled synthetic test queries across this corpus. Extractive retrieval prevents hallucinated citations on tested queries.

### C. Multi-Agent, Safety, and Latency Evaluation Audit
- **Test Taxonomy Separated:**
  - **48 Automated Tests:** 12 in `test_api.py`, 1 in `test_phase6_rag.py`, 10 in `test_phase7_consensus.py`, 12 in `test_phase8_reports.py`, 8 in `test_phase9_evaluation.py`, 5 in `test_triage_ml_integration.py`. All tests passing.
  - **8 Synthetic Safety Vignettes:** Defined in `synthetic_safety_vignettes.py` (`SAFE-001` to `SAFE-008`). Software guardrail compliance is 100% (8/8 triggered escalation or override).
  - **50 Repeated Execution Cycles:** Benchmarked in-memory agent latency averaging 110.12 ms (SD: 12.40 ms).
  - **End-to-End HTTP Request Latency:** FastAPI round-trip including SQLite session management, auth check, and JSON serialization averages ~330 ms.
  - **Critic Contradiction Detection:** 92.0% achieved on synthetic conflicting vignette pairs.
- **Safety Boundary Disclaimer:** Compliance with programmed rule tripwires (e.g., $SpO_2 < 90\%$, SBP $< 90$ mmHg) demonstrates software guardrail adherence, NOT validated clinical safety in real-world patients.

### D. Baseline Comparison Audit
- **Formal Status in Registry:**
  - `EXP-B-A`: Baseline A — Deterministic Rules Only $\rightarrow$ **PENDING**
  - `EXP-B-B`: Baseline B — Single-LLM Zero-Shot $\rightarrow$ **PENDING**
  - `EXP-B-C`: Baseline C — Single-LLM + Medical RAG $\rightarrow$ **PENDING**
  - `EXP-B-D`: Baseline D — Multi-Agent System (No Safety/Critic) $\rightarrow$ **PENDING**
  - `EXP-B-E`: Baseline E — Multi-Agent + Critic Verification $\rightarrow$ **PENDING**
  - `EXP-B-F`: Baseline F — Full MediAgent Pipeline $\rightarrow$ **PENDING**
- **Correction Applied:** Offline sandbox boundaries prevent live external commercial LLM API calls. All baseline comparative claims have been eliminated from the text. Table 6 accurately reflects their PENDING status.

### E. Clinical Report Generation Agent Audit
- **Database Schema Rectification:** The SQLite database `mediagent.db` was missing the `structured_sections` JSON column on the `reports` table. An `ALTER TABLE` statement was executed, resolving persistence errors.
- **Demographic Bug Fix:** In `backend/app/agents/report_agent.py`, the `information_completeness` assessment previously checked only `missing_vitals_count`. If age or gender was "Not recorded", it falsely evaluated to `COMPLETE`. Patched to check `has_age` and `has_gender`, truthfully reporting `PARTIAL - Age not provided, Gender not provided`.
- **Output Integrity:** All 9 structured sections (A through I) generate non-empty, traceable content with explicit disclaimers and human-in-the-loop sign-off blocks.

---

## 4. Pending Experiments & Unresolved Research Questions

The following experimental modules remain pending for future research and cannot be claimed as completed:
1. **Live External Commercial LLM Baselines:** Zero-shot, Few-shot, and CoT evaluations using GPT-4, Claude 3.5, or Med-PaLM on the 24-vignette ESI benchmark.
2. **Multi-Center Clinical Cohort Validation:** Evaluation on the full MIMIC-IV-ED database ($>400,000$ encounters) and multi-center validation across community and rural ED environments.
3. **Low-Acuity De-escalation:** Due to the complete absence of ESI 5 encounters in the demo cohort, automated de-escalation to ambulatory care remains untested.
4. **Prospective Human-in-the-Loop Clinical Trial:** Real-time measuring of clinician interaction latency, cognitive load, and diagnostic agreement in a simulated emergency room environment.

---

## 5. Final Audit Certification

The Phase 10 research deliverables have been audited, corrected, and verified against physical source files. All identified inconsistencies have been resolved, causal over-claims removed, database schemas synchronized, and documentations reconciled.

**Audit Status:** **VERIFIED & CORRECTED**  
**Readiness:** The revised artifacts are fully internally consistent and ready for formal academic peer review.

