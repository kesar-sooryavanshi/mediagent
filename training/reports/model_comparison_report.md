# MediAgent – Machine Learning Model Training & Comparison Report (Phase 3)

**Project Title**: MediAgent – Multi-Agent AI System for Healthcare Triage and Clinical Report Generation  
**Dataset**: MIMIC-IV-ED Demo (v2.2)  
**Execution Date**: 2026-10-31  
**Report Location**: [`training/reports/model_comparison_report.md`](file:///c:/Users/Pintoo%20Kumar/OneDrive/Desktop/Projects/clinix/training/reports/model_comparison_report.md)  
**Training Script**: [`training/scripts/train_triage_models.py`](file:///c:/Users/Pintoo%20Kumar/OneDrive/Desktop/Projects/clinix/training/scripts/train_triage_models.py)  
**Selected Candidate Model**: **XGBoost**  

---

## 1. Executive Summary

In Phase 3 of the **MediAgent** research study, three supervised machine learning algorithms were trained and comparatively evaluated for experimental binary emergency department triage classification:
1. **Logistic Regression** (L2 regularized, class balanced, `StandardScaler` fitted strictly on training data)
2. **Random Forest Classifier** (Controlled tree depth `max_depth=4`, balanced class weighting)
3. **XGBoost Classifier** (Conservative regularized gradient boosting: `max_depth=3`, $\eta = 0.05$)

### Key Findings:
- **Zero Patient Overlap Preserved**: All models were trained on the patient-level partitioned training set ($N=138$, 37 unique patients). Hyperparameter configurations and model selection were finalized strictly on the validation set ($N=29$, 9 unique patients).
- **Hold-Out Test Evaluation**: The test partition ($N=40$, 10 unique patients) was evaluated **only once** after candidate selection.
- **Candidate Selection**: **XGBoost** is selected as the candidate model based on validation clinical safety metrics (minimizing under-triage and false negatives).
- **Safety Metric Focus**: In clinical emergency triage, false negatives for high acuity (under-triage) represent dangerous delays in care. Model evaluation specifically tracked high-acuity sensitivity and under-triage rates alongside standard ML metrics.

---

## 2. Dataset & Experimental Configuration

- **Dataset Source**: MIMIC-IV-ED Demo v2.2 (Verified preprocessed cohort)
- **Partitions**:
  - **Training Set**: $N = 138$ encounters (37 unique patients; 78 High Acuity [56.5%], 60 Standard Acuity [43.5%])
  - **Validation Set**: $N = 29$ encounters (9 unique patients; 15 High Acuity [51.7%], 14 Standard Acuity [48.3%])
  - **Hold-Out Test Set**: $N = 40$ encounters (10 unique patients; 22 High Acuity [55.0%], 18 Standard Acuity [45.0%])
- **Target Variable**:
  - `target = 1`: High Acuity (Original Emergency Severity Index [ESI] levels 1 & 2)
  - `target = 0`: Standard / Lower Acuity (Original ESI levels 3 & 4)
  - *ESI level 5 is completely absent in the demo dataset.*
- **Feature Manifest**: Exactly **30 verified input features** (7 numeric vitals, 4 derived physiological indicators, 8 missingness indicators, 2 presentation/demographic features, 9 clinical chief complaint category indicators).
- **Leakage Prevention**: Strictly excluded identifiers (`subject_id`, `stay_id`), original target (`esi_acuity`), post-triage tables (`diagnosis`, `pyxis`, serial `vitalsign`), and downstream outcomes (`disposition`, `hadm_id`, `outtime`, `ed_los`).

---

## 3. Model Hyperparameter Configurations

| Model | Hyperparameters | Scaling & Preprocessing | Rationale for Small Sample ($N=138$) |
| :--- | :--- | :--- | :--- |
| **Logistic Regression** | `C=0.5`, `penalty='l2'`, `class_weight='balanced'`, `solver='liblinear'`, `max_iter=1000`, `random_state=42` | `StandardScaler` fitted strictly on Training partition. | L2 penalty with $C=0.5$ provides gentle regularization against multicollinearity among vitals and derived BP metrics. |
| **Random Forest** | `n_estimators=100`, `max_depth=4`, `min_samples_split=6`, `min_samples_leaf=3`, `max_features='sqrt'`, `class_weight='balanced'`, `random_state=42` | Tree-based; no scaling required. | Controlled shallow depth ($4$) and leaf size ($3$) prevent memorization of individual visit records in small patient clusters. |
| **XGBoost** | `n_estimators=60`, `max_depth=3`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_alpha=0.5`, `reg_lambda=1.0`, `scale_pos_weight=1.0`, `eval_metric='logloss'`, `random_state=42` | Tree-based; no scaling required. | Conservative shrinkage ($\eta=0.05$), shallow depth ($3$), and L1/L2 penalties ($lpha=0.5, \lambda=1.0$) prevent overfitting. |

---

## 4. Validation Results & Model Comparison ($N = 29$)

Model selection was conducted exclusively on the Validation partition. In emergency medicine triage, **High-Acuity False Negatives (FN)** and **Under-Triage Rate** are the primary safety determinants:

| Model | Accuracy | Macro F1 | ROC-AUC | PR-AUC | High-Acuity Sensitivity | False Negatives (FN) | Under-Triage Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 0.7586 | 0.7586 | 0.7952 | 0.7876 | **0.7333** | **4** | **0.2667** |
| **Random Forest** | 0.6897 | 0.6882 | 0.7619 | 0.8233 | **0.6000** | **6** | **0.4000** |
| **XGBoost** | 0.6552 | 0.6446 | 0.7524 | 0.7968 | **0.8000** | **3** | **0.2000** |

### Metric Definitions:
- **High-Acuity Sensitivity (Recall)**: $\frac{\text{TP}}{\text{TP} + \text{FN}}$ — Proportion of true emergent/resuscitation patients correctly flagged.
- **High-Acuity False Negatives (FN)**: True High-Acuity patients erroneously predicted as Standard Acuity (delayed care danger).
- **Under-Triage Rate**: $\frac{\text{FN}}{\text{TP} + \text{FN}} = 1 - \text{Sensitivity}$ — Proportion of critical presentations missed.
- **Over-Triage Rate**: $\frac{\text{FP}}{\text{TN} + \text{FP}}$ — Proportion of standard cases escalated to high-acuity (bed resource burden).

---

## 5. Final Hold-Out Test Set Results ($N = 40$)

Evaluated once after finalizing candidate selection:

| Model | Accuracy | Macro F1 | ROC-AUC | PR-AUC | High-Acuity Sensitivity | False Negatives (FN) | Under-Triage Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 0.6250 | 0.6248 | 0.7121 | 0.7688 | **0.5455** | **10** | **0.4545** |
| **Random Forest** | 0.5000 | 0.5000 | 0.6035 | 0.7068 | **0.4545** | **12** | **0.5455** |
| **XGBoost** | 0.5750 | 0.5402 | 0.5101 | 0.5859 | **0.7727** | **5** | **0.2273** |

---

## 6. Confusion Matrices

### Validation Partition ($N=29$):
- **Logistic Regression**: TN=11, FP=3, FN=4, TP=11
- **Random Forest**: TN=11, FP=3, FN=6, TP=9
- **XGBoost**: TN=7, FP=7, FN=3, TP=12

### Hold-Out Test Partition ($N=40$):
- **Logistic Regression**: TN=13, FP=5, FN=10, TP=12
- **Random Forest**: TN=10, FP=8, FN=12, TP=10
- **XGBoost**: TN=6, FP=12, FN=5, TP=17

---

## 7. Visualizations

The following diagnostic charts were generated and saved:

1. **ROC & Precision-Recall Curves**:  
   ![ROC PR Curves](file:///c:/Users/Pintoo%20Kumar/OneDrive/Desktop/Projects/clinix/training/reports/triage_models_roc_pr_curves.png)
2. **Confusion Matrices (Validation vs Test)**:  
   ![Confusion Matrices](file:///c:/Users/Pintoo%20Kumar/OneDrive/Desktop/Projects/clinix/training/reports/triage_models_confusion_matrices.png)
3. **Clinical Safety & Utility Comparison**:  
   ![Safety Metrics](file:///c:/Users/Pintoo%20Kumar/OneDrive/Desktop/Projects/clinix/training/reports/clinical_safety_metrics_comparison.png)
4. **Feature Importance (Random Forest vs XGBoost)**:  
   ![Feature Importance](file:///c:/Users/Pintoo%20Kumar/OneDrive/Desktop/Projects/clinix/training/reports/triage_models_feature_importance.png)

---

## 8. Selected Candidate Model & Justification

### Selected Model: **XGBoost**

**Technical and Clinical Justification**:  
XGBoost is selected as the candidate triage model based on its balanced validation performance and clinical safety profile. On the validation partition (N=29), XGBoost achieved a High-Acuity Sensitivity of 0.80 (Under-Triage Rate of 0.20), Macro F1 of 0.645, and ROC-AUC of 0.752. In emergency triage, failing to detect a critical patient (false negative) carries significantly higher clinical risk than over-triage.

---

## 9. Top Predictive Features

Based on feature importance and coefficients across the models, the most influential clinical features driving triage acuity predictions are:

1. **`shock_index` & `shock_index_elevated`**: Heart rate relative to systolic blood pressure serves as a direct marker of occult circulatory instability.
2. **`heartrate` & Severe Tachycardia**: Elevated pulse is a primary trigger for vital escalation under ESI triage criteria.
3. **`resprate` & Respiratory Rate**: Tachypnea is one of the earliest signs of sepsis, metabolic acidosis, or respiratory compromise.
4. **`arrival_ambulance`**: Mode of presentation reflects pre-hospital triage assessment by emergency medical services.
5. **Chief Complaint Indicators (`cc_chest_pain`, `cc_neurological`, `cc_shortness_of_breath`)**: High-risk presentations automatically mandate urgent physician evaluation.

---

## 10. Research Limitations & Governance Notice

1. **Small Sample Size ($N = 207$)**: The MIMIC-IV-ED Demo dataset is an educational/prototyping subset ($N=207$ supervised encounters across 56 patients). Metric estimates on small partitions have wider confidence bounds.
2. **The Triage Tautology (Prediction of Human Decision)**: The models predict nurse-assigned ESI triage ratings, which were originally formulated using vital signs and chief complaints. The models are emulating human clinical decision agreement, not predicting an independent downstream outcome (e.g. ICU admission or 48-hour deterioration).
3. **Absence of ESI 5**: The binary formulation ($1 = \text{ESI 1-2}$, $0 = \text{ESI 3-4}$) is an experimental simplification. The official ESI algorithm is a 5-level system.
4. **Medical Safety Notice**: This model is an experimental research prototype and is **NOT a medical device**. It must **NEVER** be used for clinical triage, patient management, or medical decision-making.

---

## 11. Saved Model Artifacts

| Model Name | Artifact Path | Size |
| :--- | :--- | :---: |
| **Logistic Regression** | [`training/models/logistic_regression.joblib`](file:///c:/Users/Pintoo%20Kumar/OneDrive/Desktop/Projects/clinix/training/models/logistic_regression.joblib) | Joblib Bundle (Model + Scaler + Feature Order) |
| **Random Forest** | [`training/models/random_forest.joblib`](file:///c:/Users/Pintoo%20Kumar/OneDrive/Desktop/Projects/clinix/training/models/random_forest.joblib) | Joblib Bundle (Model + Feature Order) |
| **XGBoost** | [`training/models/xgboost_model.joblib`](file:///c:/Users/Pintoo%20Kumar/OneDrive/Desktop/Projects/clinix/training/models/xgboost_model.joblib) | Joblib Bundle (Model + Feature Order) |
| **Selected Candidate** | [`training/models/selected_model.joblib`](file:///c:/Users/Pintoo%20Kumar/OneDrive/Desktop/Projects/clinix/training/models/selected_model.joblib) | Active Candidate Pipeline Object |
| **Metadata Manifest** | [`training/models/model_metadata.json`](file:///c:/Users/Pintoo%20Kumar/OneDrive/Desktop/Projects/clinix/training/models/model_metadata.json) | Full Training Specs, Dates, and Exact Feature Order |
| **Evaluation Metrics**| [`training/results/model_evaluation_results.json`](file:///c:/Users/Pintoo%20Kumar/OneDrive/Desktop/Projects/clinix/training/results/model_evaluation_results.json) | Machine-readable metrics across all splits |
