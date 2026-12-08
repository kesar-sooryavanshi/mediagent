# MediAgent: A Safety-Gated Hybrid Multi-Agent Framework for Emergency Department Triage and Evidence-Grounded Clinical Decision Support

---

## Abstract

Emergency Department (ED) triage requires rapid, accurate stratification under high uncertainty, where under-triage delays life-saving care and over-triage strains scarce clinical resources. Standalone machine learning (ML) triage classifiers suffer from class-imbalance sensitivity trade-offs and lack transparent clinical guideline grounding, whereas standalone Large Language Models (LLMs) risk unverified citations and unsafe autonomous recommendations. We present **MediAgent (Clinix)**, a safety-gated hybrid multi-agent clinical decision-support prototype combining calibrated supervised ML priors, hybrid Retrieval-Augmented Generation (RAG), deterministic clinical safety vetoes, adversarial critic verification, and hierarchical human-in-the-loop (HITL) consensus. Using patient-level `StratifiedGroupKFold` on MIMIC-IV-ED Demo v2.2 ($N=207$ labeled encounters, 56 unique patients, zero patient overlap), 5-fold cross-validated and Platt-calibrated models improved hold-out test discrimination over uncalibrated v1 baselines (Logistic Regression v2: Accuracy $0.7000$, ROC-AUC $0.7399$, Sensitivity $0.7727$, Brier $0.2101$; Random Forest v2: CV ROC-AUC $0.7621$, Test ROC-AUC $0.6944$; XGBoost v2: Test ROC-AUC $0.6338$ vs. $0.5101$ in v1). In RAG ablation ($N=15$ queries), recursive chunking with hybrid Reciprocal Rank Fusion (Okapi BM25 + TF-IDF) achieved Precision@3 $= 0.7949$, MRR $= 1.0000$, and $100\%$ out-of-scope rejection at $3.47\text{ ms}$ mean latency. All 58 automated backend regression tests and the React/TypeScript frontend build pass. Live external LLM baseline comparisons (Baselines B–F) remain pending API key provisioning and are explicitly reported as unexecuted.

## Index Terms

Clinical Decision Support Systems, Emergency Severity Index, Multi-Agent Systems, Retrieval-Augmented Generation, Machine Learning Calibration, Patient Safety, Human-in-the-Loop AI.

---

## 1. Introduction

Emergency Department overcrowding and high cognitive load make initial nurse triage error-prone. The Emergency Severity Index (ESI) stratifies patients from Level 1 (immediate resuscitation) to Level 5 (non-urgent) [1]. While statistical ML models (e.g., logistic regression, gradient boosting) can estimate acuity from vital signs and chief complaints [2], they operate as black boxes without citing clinical guidelines. Conversely, Large Language Models (LLMs) offer natural-language synthesis but cannot be trusted to enforce hard physiological thresholds or avoid fabricated citations [3]. MediAgent addresses this gap through a modular six-agent architecture governed by deterministic safety vetoes and mandatory clinician sign-off.

## 2. Related Work

- **ML for ED Triage:** Prior work on MIMIC-IV-ED and electronic health records demonstrates that gradient-boosted trees and regularized linear models predict hospital admission and ESI acuity from triage vitals [2], [4], though small-sample overfitting and calibration drift remain major challenges.
- **Clinical RAG & Guardrails:** Retrieval-augmented generation anchors LLM outputs to authoritative guidelines [5], while hybrid lexical-dense fusion (BM25 + vector cosine) improves terminology recall in clinical text [6].
- **Multi-Agent Healthcare Systems:** Recent multi-agent clinical frameworks separate intake, reasoning, and verification roles [7], yet few integrate calibrated ML priors with deterministic under-triage blockers and formal HITL consensus escalation.

## 3. Research Gap

Existing systems rarely combine (1) leakage-free, calibrated tabular ML priors, (2) hybrid BM25 + vector RAG with explicit out-of-scope rejection, (3) non-overridable deterministic physiological safety ceilings, and (4) adversarial cross-agent auditing in an auditable, clinician-gated pipeline.

## 4. Problem Formulation

Given pre-triage patient input $x_i = (v_i, c_i, d_i)$ comprising vital signs $v_i$, chief complaint text $c_i$, and arrival/demographic features $d_i$, the system predicts binary high acuity $y_i \in \{0, 1\}$ ($1$: ESI 1–2; $0$: ESI 3–5) via calibrated ML probability $\hat{p}_i = f_{\text{ML}}(x_i)$, recommends a 5-tier ESI level $\hat{e}_i \in \{1,\dots,5\}$ grounded in retrieved guideline chunks $\mathcal{E}_i$, enforces a deterministic safety ceiling $e_{\text{safe}, i} \le 5$, and outputs a structured 9-section report with `requires_human_review` $\in \{\text{True}, \text{False}\}$.

## 5. Proposed Methodology & 6. System Architecture

```
Patient Input
  └─> Agent A (Intake & OLDCARTS Extraction)
        └─> Agent D (Evidence-RAG: Hybrid BM25 + Vector RRF)
              └─> Agent B (Triage: Calibrated ML Prior + LLM Reasoning)
                    └─> Agent C (Safety: Deterministic SF-01..SF-05 Gate + LLM Audit)
                          └─> Agent E (Critic: Cross-Agent & Citation Audit)
                                └─> Consensus Engine (Hierarchical Arbiter)
                                      └─> Agent F (9-Section Decision-Support Report)
                                            └─> Human Clinician Review (Mandatory Sign-Off)
```

*(See `research/results/figures/fig10_mediagent_architecture.pdf` for the visual architecture diagram.)*

## 7. Dataset Description

Experiments use **MIMIC-IV-ED Demo v2.2** (`mimic-iv-ed-demo-2.2/mediagent-taining/ed/`, 222 total encounters, 56 unique patients) [8]. Fifteen encounters lacking nurse-assigned `acuity` were quarantined (`missing_acuity_records.csv`), leaving $N=207$ supervised encounters: ESI 1 ($18$, $8.7\%$), ESI 2 ($97$, $46.9\%$), ESI 3 ($90$, $43.5\%$), ESI 4 ($2$, $1.0\%$), and **ESI 5 ($0$, $0.0\%$)**. Using `StratifiedGroupKFold(n_splits=5, random_state=42)` on `subject_id`, data were partitioned into **Dev ($N=167$, 46 patients)** and **Hold-Out Test ($N=40$, 10 patients)** with **zero patient overlap**. Post-triage tables (`diagnosis`, `pyxis`, `vitalsign`, `disposition`, `hadm_id`) were strictly excluded.

## 8. ML Model Development (Phase A v2)

Preprocessing (`prepare_triage_dataset_v2.py`) sanitizes physiological bounds, adds derived hemodynamic indices (`shock_index`, `modified_shock_index`, `pulse_pressure`, `mean_arterial_pressure`, `spo2_deficit`, `vital_missing_count`), and preserves raw `NaN`s and `chiefcomplaint_clean` so `SimpleImputer(strategy="median")`, `StandardScaler`, and `TfidfVectorizer(max_features=25)` fit strictly inside each 5-fold `StratifiedGroupKFold` pipeline (`train_triage_models_v2.py`). Models were tuned via `GridSearchCV` (scoring `roc_auc`), Platt-calibrated (`CalibratedClassifierCV(method='sigmoid')`), and evaluated once on the untouched Test set ($N=40$) with 1,000x patient-clustered bootstrap 95% CIs.

## 9. Multi-Agent Framework (Phase B)

Implemented in `backend/app/agents/` and `backend/app/workflows/` with `LLMClient` (`llm_client.py`), versioned prompts (`PROMPT_VERSION = "v2.0-phase-b"`), and Pydantic v2 schemas (`agent_io.py`). Deterministic rules (`SF-01..SF-05`) retain absolute veto power over any ML or LLM proposal, and `MultiAgentConsensusEngine` escalates any safety override, critic rejection, missing-vitals ($\ge 3$), or ML/rule disagreement to `REQUIRES_HUMAN_REVIEW`.

## 10. Evidence-RAG Methodology (Phase C)

`document_processor.py` supports PDF/TXT ingestion, SHA-256 duplicate detection, version tracking, and fixed/recursive/semantic chunking. `vector_store.py` combines Okapi BM25 ($k_1=1.5, b=0.75$) and vector cosine similarity via Reciprocal Rank Fusion (`hybrid`), metadata filtering, and optional clinical reranking over 8 seeded authority chunks (AHRQ, AHA/ACC, SCCM/ESICM, GINA, WHO, NIH NHLBI) plus `guidelines_corpus/` (CDC, ICMR).

## 11. Experimental Setup

- **Environment:** Python 3.14.3, scikit-learn 1.9.1, XGBoost 3.4.1, SciPy 1.18.1, FastAPI, React 19 + Vite 8.3.4. Seed $= 42$.
- **Validation:** `pytest` backend regression suite (`58 passed`) and `npm run build` frontend production bundle (`0` errors).

## 12. Results and Discussion

### Table I: ML Model Comparison on Untouched Hold-Out Test Set ($N=40$, Threshold $= 0.50$, Platt-Calibrated)

| Model | CV ROC-AUC | Test Acc [95% CI] | Macro F1 [95% CI] | Sensitivity | Specificity | ROC-AUC [95% CI] | PR-AUC | Brier / ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression v2** | 0.7482 | **0.7000** [0.571, 0.885] | **0.6931** [0.571, 0.846] | **0.7727** | **0.6111** | **0.7399** [0.602, 0.947] | 0.7537 | **0.2101** / **0.0256** |
| **Random Forest v2** *(CV-Selected)* | **0.7621** | 0.6750 [0.545, 0.830] | 0.6698 [0.516, 0.806] | 0.7273 | **0.6111** | 0.6944 [0.574, 0.853] | **0.7560** | 0.2182 / 0.1028 |
| **XGBoost v2** | 0.7455 | 0.6500 [0.546, 0.829] | 0.6354 [0.526, 0.785] | **0.7727** | 0.5000 | 0.6338 [0.492, 0.852] | 0.6637 | 0.2314 / 0.1504 |

*Note: All three v2 models improved substantially over v1 (e.g., XGBoost ROC-AUC $0.5101 \to 0.6338$, Specificity $0.3333 \to 0.5000$; Logistic Regression Accuracy $0.6250 \to 0.7000$, Sensitivity $0.5455 \to 0.7727$).*

### Table II: RAG Ablation Results ($N=15$ Queries: 13 In-Scope, 2 Out-of-Scope)

| Experiment Axis | Variant | P@3 | Recall@3 | MRR | Context Rel. | OOS Rejection | Latency (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Chunking** | Fixed | 0.6410 | 1.0000 | 1.0000 | 0.4316 | 1.0000 | 3.876 |
| **Chunking** | **Recursive** | **0.7692** | 1.0000 | 1.0000 | **0.4503** | 1.0000 | **3.765** |
| **Chunking** | Semantic | 0.6410 | 1.0000 | 1.0000 | 0.4366 | 1.0000 | 3.882 |
| **Retrieval** | Dense (Med-Weighted) | 0.7436 | 1.0000 | 1.0000 | 0.3090 | 1.0000 | 2.819 |
| **Retrieval** | BM25 | 0.7692 | 1.0000 | 1.0000 | **0.6267** | 1.0000 | **0.557** |
| **Retrieval** | **Hybrid (RRF)** | **0.7949** | 1.0000 | 1.0000 | 0.4850 | 1.0000 | 3.473 |
| **Reranking** | Without Reranker | **0.7949** | 1.0000 | 1.0000 | 0.4850 | 1.0000 | 3.701 |
| **Reranking** | With Reranker | 0.7692 | 1.0000 | 1.0000 | 0.4456 | 1.0000 | 4.018 |

### Table III: Comparative Multi-Agent Baselines (A–F) — **PENDING**

- **Status:** **PENDING LIVE LLM API KEY.** Baselines A–F (`experiment_registry.json`) and live token/cost/latency benchmarks have **not** been executed against external LLM APIs because `.env` has `LLM_PROVIDER="mock"`. No simulated UI benchmark numbers are reported here.

## 13. Statistical Analysis

Exact two-sided McNemar's tests on the paired Test predictions ($N=40$) show no statistically significant pairwise accuracy differences at $\alpha = 0.05$:
- Logistic Regression v2 vs. Random Forest v2: $n_{10}=3, n_{01}=2$, exact $p = 1.0000$.
- Logistic Regression v2 vs. XGBoost v2: $n_{10}=5, n_{01}=3$, exact $p = 0.7266$.
- Random Forest v2 vs. XGBoost v2: $n_{10}=3, n_{01}=2$, exact $p = 1.0000$.
Wide 95% bootstrap CIs (e.g., $\pm 15$–$20\%$ width) confirm that $N=40$ is underpowered for model ranking claims.

## 14. Limitations & 15. Ethical Considerations

1. **Small Demo Dataset ($N=207$, 56 patients):** Single Boston center; **ESI 5 is completely absent**; `anchor_age` is unavailable in `edstays.csv.gz`.
2. **Pending Live LLM Benchmarks:** Multi-agent vs. single-LLM superiority cannot be claimed until Baselines B–F are executed with a live LLM key.
3. **Offline RAG Embeddings:** Neural dense embeddings (`sentence-transformers` / PubMedBERT) were not installed in `venv`.
4. **Non-Autonomous Safety Boundary:** MediAgent is an investigational prototype, not an FDA-cleared medical device; all outputs require licensed clinician verification.

## 16. Conclusion & 17. Future Work

MediAgent demonstrates a reproducible, safety-gated hybrid architecture with calibrated ML priors, hybrid RRF RAG, and verified software reliability (`58` backend tests + frontend build passing). Future work will (1) retrain on full PhysioNet MIMIC-IV-ED ($>400{,}000$ stays including ESI 5), (2) execute live LLM Baselines A–F and 8-variant ablations, and (3) benchmark biomedical dense embeddings (PubMedBERT).

## References

[1] N. Gilboy, P. Tanabe, D. Travers, and A. M. Rosenau, *Emergency Severity Index (ESI): A Triage Tool for Emergency Department Care, Version 4*, AHRQ Publication No. 12-0014, 2011.  
[2] S. Levin et al., "Machine-learning-based electronic triage more accurately differentiates patients with respect to clinical outcomes compared with the Emergency Severity Index," *Annals of Emergency Medicine*, vol. 71, no. 5, pp. 565–574, 2018, doi: 10.1016/j.annemergmed.2017.08.005.  
[3] A. J. Thirunavukarasu et al., "Large language models in medicine," *Nature Medicine*, vol. 29, pp. 1930–1940, 2023, doi: 10.1038/s41591-023-02448-8.  
[4] F. Xie et al., "Benchmarking emergency department prediction models with machine learning and public electronic health records," *Scientific Data*, vol. 9, 658, 2022, doi: 10.1038/s41597-022-01782-9.  
[5] P. Lewis et al., "Retrieval-augmented generation for knowledge-intensive NLP tasks," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 33, pp. 9459–9474, 2020.  
[6] S. Robertson and H. Zaragoza, "The probabilistic relevance framework: BM25 and beyond," *Foundations and Trends in Information Retrieval*, vol. 3, no. 4, pp. 333–389, 2009, doi: 10.1561/1500000019.  
[7] X. Tang et al., "MedAgents: Large language models as collaborators for zero-shot medical reasoning," in *Findings of the Association for Computational Linguistics (ACL)*, 2024, doi: 10.18653/v1/2024.findings-acl.33.  
[8] A. Johnson, L. Bulgarelli, T. Pollard, S. Horng, L. A. Celi, and R. Mark, "MIMIC-IV-ED Demo (version 2.2)," *PhysioNet*, 2023, doi: 10.13026/296a-w464.
