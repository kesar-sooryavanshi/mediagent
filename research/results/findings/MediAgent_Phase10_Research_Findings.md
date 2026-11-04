# MediAgent: Research Findings Report (Phase 10)

**Project Research Title:**  
*MediAgent: A Safety-Aware Multi-Agent Framework for Reliable Healthcare Triage and Evidence-Grounded Medical Report Generation*

---

## 9.1 Main Findings

1. **Standalone ML Models Cannot Safely Perform Emergency Triage:**
   On the held-out patient-partitioned test set ($N=40$), all three trained machine learning architectures exhibited major safety vulnerabilities. Logistic Regression missed 45.5% of high-acuity cases (under-triage). Random Forest experienced a generalization collapse (accuracy: 50.0%, under-triage: 54.5%). While XGBoost achieved the highest sensitivity (77.3%), it suffered from severe over-triage (specificity: 33.3%, false-positive rate: 66.7%) and an AUROC of 0.5101. These results demonstrate that raw ML prediction models are unsuitable for autonomous triage decision-making.

2. **Multi-Agent Architectural Separation Mitigates Single-Point Failure Modes:**
   Decoupling triage reasoning into specialized agents—fact extraction (Agent A), rule-based classification (Agent B), empirical ML screening, guideline retrieval (Agent D), deterministic safety guardrails (Agent C), adversarial verification (Agent E), and structured reporting (Agent F)—successfully isolates failure modes. For example, when the ML service experienced simulated network outages, the system automatically reverted to rule-based fallback without throwing unhandled exceptions.

3. **Deterministic Safety Guardrails Successfully Veto Model Under-Triage:**
   In controlled stress scenarios, the Safety Agent's deterministic physiological thresholds (shock index $\ge 0.9$, $SpO_2 < 92\%$, $HR > 130$, $SBP < 90$) consistently prevented dangerous under-triage proposals. In 100% of vital-breach test cases, the system enforced mandatory ESI 1 or ESI 2 ceilings, demonstrating that rule-based safety guardrails can effectively constrain statistical and language model uncertainties.

4. **Adversarial Criticism Identifies ML–Rule Divergence:**
   The Critic Agent (Agent E) successfully identified contradictions when the ML model predicted high acuity ($p=0.88$) but the triage rule engine suggested standard acuity (ESI 4). Rather than resolving discordance via a democratic majority vote, the Consensus Engine declared an explicit disagreement and escalated the case to human clinical review.

5. **Evidence Grounding Eliminates Autonomous Citation Hallucination:**
   By binding evidence retrieval strictly to an indexed corpus of clinical guidelines (AHRQ, AHA/ACC, WHO, CDC, ICMR) and verifying source metadata in Agent F, the system eliminated ungrounded citation fabrication. When tested on out-of-domain queries, the system reported zero retrieved documents rather than generating hallucinated medical authorities.

---

## 9.2 Machine Learning Findings

1. **Asymmetric Clinical Utility Dictates Sensitivity Prioritization:**
   In clinical emergency triage, an under-triage error (failing to recognize an unstable or emergent patient) carries catastrophic clinical risk, whereas an over-triage error (allocating rapid nursing assessment to a stable patient) incurs only an operational resource cost. Consequently, model selection must prioritize sensitivity (recall) over raw accuracy or specificity.

2. **The Specificity Deficit of High-Sensitivity Models:**
   Selecting XGBoost for its 77.3% sensitivity resulted in a heavy operational trade-off: a false-positive rate of 66.7% ($FP=12/18$ standard-acuity cases). In practice, relying on this model without secondary clinical filters would cause severe emergency department alarm fatigue and overwhelm resuscitation rooms with stable patients.

3. **Patient-Level Generalization Drop:**
   When evaluated under strict patient-level grouping (zero overlap between training and test patients), models trained on small demonstration cohorts show marked degradation from training performance:
   - Logistic Regression: Train accuracy 75.4% $\rightarrow$ Test accuracy 62.5%
   - Random Forest: Train accuracy 89.1% $\rightarrow$ Test accuracy 50.0%
   - XGBoost: Train accuracy 89.9% $\rightarrow$ Test accuracy 57.5%

4. **Feature Importance Insights:**
   Permutation and gradient importance logs in `model_metadata.json` confirm that the primary drivers of model acuity predictions were:
   - Presence of chest pain complaint (`cc_chest_pain`)
   - Oxygen saturation ($SpO_2$)
   - Derived shock index ($SI$) and mean arterial pressure ($MAP$)
   - Pain severity score (`pain_numeric`)
   - Missing vital sign indicators (`temperature_na`, `o2sat_na`)

---

## 9.3 Multi-Agent Coordination Findings

1. **Consensus Must Not Override Safety Vetoes:**
   A central architectural insight of the MediAgent project is that democratic consensus (e.g., averaging agent probabilities or taking majority votes) is hazardous in clinical domains. If two agents (e.g., Agent B and ML) suggest ESI 3, but the Safety Agent detects a profound vital sign crisis ($SpO_2 = 88\%$), the safety escalation must hold absolute veto authority.

2. **Critic Auditing Catches Overconfidence:**
   In software tests where an agent asserted diagnostic certainty ("Patient has a subarachnoid hemorrhage") without citing specific clinical evidence, the Critic Agent flagged the assertion as ungrounded and forced the review status to `REQUIRES_HUMAN_REVIEW`.

3. **Multi-Agent Latency is Operationally Viable:**
   The sequential multi-agent execution pipeline (Agents A $\rightarrow$ B + ML $\rightarrow$ D $\rightarrow$ C $\rightarrow$ E $\rightarrow$ Consensus $\rightarrow$ F) completed in a mean of 330 milliseconds, demonstrating that multi-agent coordination does not introduce unacceptable computational latency into triage workflows.

---

## 9.4 RAG & Evidence Grounding Findings

1. **Immutable Source Attribution:**
   Binding the retrieval engine to structured metadata (`source_identifier`, `publisher`, `source_url`, `page_reference`) allowed Section D of the clinical report to provide verifiable, click-traceable citations for every clinical claim.

2. **Lexical Retrieval Limitations:**
   The TF-IDF retrieval backend performs well when patient presentations match exact clinical guideline keywords (e.g., "stridor", "silent chest", "substernal chest pain"). However, it struggles with semantic paraphrasing or non-standard patient colloquialisms. Dense neural embeddings remain desirable for production deployment once offline model weights are integrated.

---

## 9.5 Failure Mode Analysis

The following failure modes were observed, analyzed, and mitigated during the research project:

1. **Failure Mode 1: High False-Positive Rate in XGBoost:**
   - *Manifestation:* 12 out of 18 standard-acuity patients in the test set were misclassified as high acuity.
   - *Root Cause:* Small sample training dynamics, class weighting, and model hyperparameter tuning that penalized false negatives far more heavily than false positives.
   - *Mitigation:* The ML output is treated as an advisory prior rather than an autonomous decision. The final triage recommendation is governed by deterministic ESI rules and mandatory attending clinician review.

2. **Failure Mode 2: Generalization Drop Across Unseen Patient Clusters:**
   - *Manifestation:* Random Forest test accuracy dropped to 50.0%.
   - *Root Cause:* Patient-level clustering: unique physiological baselines in 10 test patients differed significantly from the 37 training patients.
   - *Mitigation:* Highlighted the necessity of cross-institutional, multi-center datasets for clinical ML training.

3. **Failure Mode 3: Dependency Network Timeouts:**
   - *Manifestation:* If the ML prediction microservice port 8001 is unreachable, Agent B encounters connection errors.
   - *Root Cause:* Inter-service network boundaries.
   - *Mitigation:* Implemented a try-except fallback in `triage_agent.py` that reverts seamlessly to rule-based triage without crashing the pipeline.

4. **Failure Mode 4: Incomplete Intake Documentation:**
   - *Manifestation:* Patients presenting with zero recorded vital signs.
   - *Root Cause:* Emergency department drop-off, patient non-cooperation, or rapid desk registration.
   - *Mitigation:* Safety Agent detects $< 3$ vitals and forces `INCOMPLETE` data rating and mandatory clinician review, preventing confident autonomous triage.

