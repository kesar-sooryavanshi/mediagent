# MediAgent Phase A — ML Retraining & Evaluation Report (v2)

- **Execution Timestamp (UTC):** 2026-12-08T14:48:26.371912+00:00
- **Random Seed:** `42`
- **Selected Model (by 5-fold Group CV ROC-AUC):** **Random Forest**
- **Legacy v1 Checkpoints:** Preserved untouched in `training/models/*.joblib`

## Test Set Comparison (Calibrated, Threshold = 0.50, Untouched Test N=40)

| Model | CV ROC-AUC | Test Acc (95% CI) | Macro Prec | Macro Rec | Macro F1 (95% CI) | Class 0/1 F1 | Sensitivity | Specificity | ROC-AUC (95% CI) | PR-AUC | Brier / ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 0.7482 | 0.7000 [0.5714, 0.8846] | 0.6979 | 0.6919 | 0.6931 [0.5713, 0.8463] | 0.6471 / 0.7391 | 0.7727 | 0.6111 | 0.7399 [0.6024, 0.9474] | 0.7537 | 0.2101 / 0.0256 |
| **Random Forest** | 0.7621 | 0.6750 [0.545, 0.8295] | 0.6714 | 0.6692 | 0.6698 [0.5158, 0.8057] | 0.6286 / 0.7111 | 0.7273 | 0.6111 | 0.6944 [0.5738, 0.8529] | 0.7560 | 0.2182 / 0.1028 |
| **XGBoost** | 0.7455 | 0.6500 [0.5455, 0.8287] | 0.6484 | 0.6364 | 0.6354 [0.5255, 0.7847] | 0.5625 / 0.7083 | 0.7727 | 0.5000 | 0.6338 [0.4917, 0.8521] | 0.6637 | 0.2314 / 0.1504 |

## Artifacts
- Checkpoints: `training/models/v2/`
- Evaluation JSON: `training/results/model_evaluation_results_v2.json`
- Training Log: `training/results/training_log_v2.txt`
- Visualizations: `training/reports/v2/confusion_matrices_v2.png`, `training/reports/v2/roc_and_calibration_v2.png`
