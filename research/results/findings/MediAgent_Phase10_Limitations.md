# MediAgent: Research Limitations & Methodological Constraints (Phase 10)

**Project Research Title:**  
*MediAgent: A Safety-Aware Multi-Agent Framework for Reliable Healthcare Triage and Evidence-Grounded Medical Report Generation*

---

## 9.6 Comprehensive Research Limitations

In keeping with rigorous academic integrity and clinical AI safety reporting standards, this document explicitly details all known limitations, data constraints, and methodological boundaries of the MediAgent project.

---

### 1. Small Demonstration Dataset Cohort
- **Dataset Origin:** The machine learning models and data preprocessing pipelines were developed using the open-access MIMIC-IV-ED Demo v2.2 dataset, which comprises only 222 total ED encounters (207 supervised encounters with recorded triage acuity).
- **Statistical Power Constraints:** Training complex statistical models (such as Gradient Boosted Decision Trees) on 138 training encounters and 29 validation encounters introduces severe variance and high risk of sample-specific artifacts.
- **Academic Scope:** The quantitative findings presented in this research must be interpreted as proof-of-concept software and architectural demonstrations, rather than statistically definitive clinical claims.

---

### 2. Limited Patient Diversity & Geographic Representation
- **Patient Count:** The 207 supervised encounters originate from only 56 unique individuals admitted to a single urban academic emergency medical center in Boston, Massachusetts, USA.
- **Repeat Presentation Skew:** Several patients in the cohort presented repeatedly (up to 19 visits for a single individual), skewing the feature distribution toward specific chronic disease presentations (e.g., recurrent heart failure, end-stage renal disease, chronic psychiatric evaluations).
- **Demographic Homogeneity:** The cohort does not capture broad regional, ethnic, socioeconomic, pediatric, or rural emergency presentation variations.

---

### 3. Complete Absence of ESI Level 5 Encounters
- **Distribution Anomaly:** In the raw MIMIC-IV-ED Demo v2.2 cohort, zero encounters are classified as ESI Level 5 (Non-Urgent).
- **Methodological Impact:** The triage system's performance on patients who require zero diagnostic resources (e.g., simple prescription refills, suture removals, form completions) cannot be empirically evaluated using this cohort.
- **Triage Tier Compression:** The supervised dataset is heavily compressed into ESI 1 (8.7%), ESI 2 (46.9%), ESI 3 (43.5%), and ESI 4 (1.0%).

---

### 4. Small Held-Out Test Set Sample Size ($N=40$)
- **Wide Confidence Intervals:** The held-out test split comprises exactly 40 encounters across 10 patients (22 Class 1 High Acuity, 18 Class 0 Standard Acuity).
- **Impact of Individual Errors:** Because $N=40$, a single misclassified patient shifts the accuracy metric by 2.5%, and shifts the sensitivity metric by 4.5%. Consequently, the resulting performance estimates have wide binomial confidence intervals:
  - XGBoost Sensitivity: 77.27% (95% CI: 54.6% to 92.2%)
  - XGBoost Specificity: 33.33% (95% CI: 13.3% to 59.0%)
- **Validation Requirement:** Robust validation will require testing on the full MIMIC-IV-ED database ($> 400,000$ encounters) or prospective multi-center hospital registries.

---

### 5. High False-Positive Rate & Discriminative Uncertainty in ML Model
- **Discriminative Failure of XGBoost:** While XGBoost was selected for its high sensitivity (77.3%), its test AUROC of 0.5101 indicates that across the entire receiver operating characteristic curve, the model performs near random chance.
- **Severe Over-Triage:** The model exhibits an over-triage false-positive rate of 66.7% ($FP=12/18$). In an operational ED, this rate of false alarms would cause rapid clinician alert fatigue, diluting trust in the decision support system and potentially misallocating critical resuscitation resources to stable patients.
- **Non-Autonomous Requirement:** The ML prediction service cannot be permitted to operate autonomously or to directly assign ED beds. It can only function as an advisory feature within a supervised multi-agent pipeline.

---

### 6. Binary Acuity Simplification vs 5-Tier Clinical Reality
- **Dimensionality Reduction:** Emergency nursing triage requires assigning patients to 1 of 5 distinct ESI tiers (Levels 1 through 5), each linked to specific nursing protocols, bed assignments, and time-to-physician targets.
- **Model Simplification:** Due to sample size limits, the ML model was constrained to a binary task (Class 1: ESI 1–2 vs Class 0: ESI 3–4).
- **Operational Gap:** While the rule-based Triage Agent (Agent B) and Safety Agent (Agent C) output 5-level recommendations, the ML prior only informs the binary boundary, creating an inherent granularity gap between statistical inference and clinical triage assignment.

---

### 7. Lexical vs Semantic Retrieval Boundaries in RAG Pipeline
- **Sparse TF-IDF Limitation:** Due to sandbox environment boundaries and the absence of pre-downloaded dense neural embedding weights (`sentence-transformers`), the evidence retrieval engine operates in TF-IDF sparse vector mode.
- **Lexical Overlap Constraint:** The engine depends on exact keyword matching between patient clinical parameters and guideline phrases. Synonymous clinical terminology (e.g., "diaphoresis" vs "profuse sweating", "dyspnea" vs "shortness of breath") that is not explicitly present in the 1-gram/2-gram vocabulary may escape retrieval.
- **Corpus Breadth:** The indexed corpus contains 11 curated guideline passages. While high in authority, it is not an exhaustive medical library and does not cover specialized trauma, pediatric toxicology, or psychiatric emergency guidelines.

---

### 8. Synthetic Safety Evaluation vs Clinical Safety Validation
- **Software Verification Only:** Phase 9 safety evaluations were conducted using 8 controlled synthetic software test vignettes (`SYNTHETIC_SAFETY_VIGNETTES`).
- **No Substitute for Clinical Trials:** Demonstrating that programmatic rules execute as intended in code is a software verification achievement, **not** clinical safety validation. Passing 100% of synthetic unit tests does not establish that the system is medically safe, effective, or ready for bedside clinical deployment.
- **Absence of Prospective Trials:** The system has not been evaluated in prospective clinical observation, randomized controlled trials, or silent shadow deployments in a live emergency department.

---

### 9. Pending Status of Comparative Multi-Agent Baselines
- **Offline Sandbox Boundary:** Standardized comparative baselines (Baseline A: Rules Only, Baseline B: Single-LLM, Baseline C: LLM + RAG, Baseline D: Multi-Agent without Critic, Baseline E: Multi-Agent with Critic, Baseline F: Full Pipeline) were formally specified in Phase 9, but could not be executed with live external commercial LLMs due to sandbox network isolation.
- **Scientific Integrity:** Rather than fabricating simulated comparison values, these baselines are formally cataloged as **PENDING**. No claims of empirical superiority over existing commercial LLMs can be made until live API benchmarking is executed.

---

### 10. Research Prototype Scope & Medical Disclaimers
- **Strictly Investigational:** MediAgent is an academic research prototype developed to study multi-agent coordination, deterministic safety vetoes, and evidence-grounded report synthesis.
- **No Medical Advice:** MediAgent does not provide medical advice, establish diagnoses, or prescribe treatments.
- **Mandatory Human Oversight:** All outputs generated by the system are advisory decision support drafts that require independent physical assessment, clinical judgment, and formal verification by a licensed emergency physician before any clinical action is taken.

