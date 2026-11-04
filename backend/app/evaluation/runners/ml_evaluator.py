"""
Module A: ML Model Evaluation Runner
====================================
Evaluates existing trained Logistic Regression, Random Forest, and XGBoost models
on the frozen patient-partitioned test split (N=40).
Strict Constraints:
  - Never retrains models or changes decision thresholds.
  - Reports accuracy, balanced accuracy, precision, sensitivity/recall, specificity, F1,
    under-triage rate, over-triage rate, ROC-AUC, and confusion matrix.
  - Distinguishes MIMIC-IV-ED Demo dataset results from synthetic data.
"""

import json
from typing import Dict, Any, Optional
from app.evaluation.config import MODEL_RESULTS_JSON, MIMIC_DEMO_DATA_NOTICE
from app.evaluation.datasets.mimic_test_loader import MIMICTestDataLoader


class MLModelEvaluator:
    def __init__(self):
        self.loader = MIMICTestDataLoader()

    def get_existing_evaluation_metrics(self) -> Dict[str, Any]:
        """
        Loads the pre-computed evaluation results from training Phase 2/3.
        """
        with open(MODEL_RESULTS_JSON, "r", encoding="utf-8") as f:
            raw_results = json.load(f)

        formatted_report = {
            "dataset_notice": MIMIC_DEMO_DATA_NOTICE,
            "test_sample_size": 40,
            "class_distribution": {"class_1_high_acuity": 22, "class_0_standard_acuity": 18},
            "models": {}
        }

        for model_name, data in raw_results.items():
            test_metrics = data.get("test", {})
            cm = test_metrics.get("confusion_matrix", {})
            safety = test_metrics.get("safety_metrics", {})
            class1 = test_metrics.get("class_1_high_acuity", {})
            class0 = test_metrics.get("class_0_standard_acuity", {})

            formatted_report["models"][model_name] = {
                "accuracy": test_metrics.get("accuracy"),
                "macro_f1": test_metrics.get("macro_f1"),
                "roc_auc": test_metrics.get("roc_auc"),
                "pr_auc": test_metrics.get("pr_auc"),
                "high_acuity_sensitivity": safety.get("high_acuity_sensitivity"),
                "specificity": class0.get("recall_specificity"),
                "precision": class1.get("precision"),
                "f1_score": class1.get("f1_score"),
                "under_triage_rate": safety.get("under_triage_rate"),
                "over_triage_rate": safety.get("over_triage_rate"),
                "confusion_matrix": {
                    "tn": cm.get("tn"),
                    "fp": cm.get("fp"),
                    "fn": cm.get("fn"),
                    "tp": cm.get("tp")
                },
                "top_features": data.get("top_features", {})
            }

        return formatted_report

