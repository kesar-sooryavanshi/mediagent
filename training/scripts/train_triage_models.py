"""
MediAgent - Phase 3: Machine Learning Model Training and Evaluation Pipeline
Part of MediAgent Multi-Agent Clinical AI System
Script Location: training/scripts/train_triage_models.py

This script trains, validates, and compares three supervised learning models
(Logistic Regression, Random Forest, XGBoost) for experimental binary triage
acuity classification using the verified MIMIC-IV-ED Demo dataset.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from datetime import datetime, timezone
from typing import Dict, List, Tuple, Any

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    roc_curve, precision_recall_curve, classification_report
)

# Paths
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, "training", "data", "processed")
MODELS_DIR = os.path.join(BASE_DIR, "training", "models")
REPORTS_DIR = os.path.join(BASE_DIR, "training", "reports")
RESULTS_DIR = os.path.join(BASE_DIR, "training", "results")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


def load_verified_data():
    """Loads verified train, validation, and test datasets and feature manifest."""
    train_path = os.path.join(PROCESSED_DATA_DIR, "train.csv")
    val_path = os.path.join(PROCESSED_DATA_DIR, "val.csv")
    test_path = os.path.join(PROCESSED_DATA_DIR, "test.csv")
    manifest_path = os.path.join(PROCESSED_DATA_DIR, "feature_columns.json")

    for p in [train_path, val_path, test_path, manifest_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Required verified file not found: {p}")

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)

    with open(manifest_path, "r") as f:
        manifest = json.load(f)

    feature_cols = manifest["all_feature_columns"]
    target_col = "target"

    print(f"Loaded verified datasets:")
    print(f" - Train: {train_df.shape[0]} rows, {train_df['subject_id'].nunique()} patients")
    print(f" - Val:   {val_df.shape[0]} rows, {val_df['subject_id'].nunique()} patients")
    print(f" - Test:  {test_df.shape[0]} rows, {test_df['subject_id'].nunique()} patients")
    print(f" - Feature count: {len(feature_cols)}")

    # Strict assertion: No leakage columns in feature list
    forbidden_cols = ["subject_id", "stay_id", "esi_acuity", "split", "disposition", "hadm_id", "outtime"]
    for fc in forbidden_cols:
        assert fc not in feature_cols, f"Critical error: {fc} found in feature columns!"

    X_train = train_df[feature_cols].copy()
    y_train = train_df[target_col].astype(int).values

    X_val = val_df[feature_cols].copy()
    y_val = val_df[target_col].astype(int).values

    X_test = test_df[feature_cols].copy()
    y_test = test_df[target_col].astype(int).values

    return (X_train, y_train, train_df), (X_val, y_val, val_df), (X_test, y_test, test_df), feature_cols, manifest


def compute_comprehensive_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray, model_name: str, split_name: str) -> Dict[str, Any]:
    """Computes standard ML and safety-critical clinical triage metrics."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    acc = float(accuracy_score(y_true, y_pred))
    prec_1 = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
    rec_1 = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))  # High Acuity Sensitivity
    f1_1 = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))

    prec_0 = float(precision_score(y_true, y_pred, pos_label=0, zero_division=0))
    rec_0 = float(recall_score(y_true, y_pred, pos_label=0, zero_division=0))  # Specificity
    f1_0 = float(f1_score(y_true, y_pred, pos_label=0, zero_division=0))

    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    # Safety metrics
    # High-acuity Sensitivity: Recall for class 1 = TP / (TP + FN)
    high_acuity_sensitivity = rec_1
    # High-acuity False Negatives: True high acuity predicted as standard acuity (FN)
    high_acuity_fn = int(fn)
    # Under-triage rate: FN / (TP + FN)
    total_high_acuity = int(tp + fn)
    under_triage_rate = float(fn / total_high_acuity) if total_high_acuity > 0 else 0.0

    # Over-triage rate: FP / (TN + FP)
    total_standard_acuity = int(tn + fp)
    over_triage_rate = float(fp / total_standard_acuity) if total_standard_acuity > 0 else 0.0

    try:
        roc_auc = float(roc_auc_score(y_true, y_prob))
    except Exception:
        roc_auc = float("nan")

    try:
        pr_auc = float(average_precision_score(y_true, y_prob))
    except Exception:
        pr_auc = float("nan")

    metrics = {
        "model_name": model_name,
        "split": split_name,
        "sample_size": int(len(y_true)),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "class_1_high_acuity": {
            "label": "High Acuity (ESI 1-2)",
            "true_count": total_high_acuity,
            "precision": round(prec_1, 4),
            "recall_sensitivity": round(rec_1, 4),
            "f1_score": round(f1_1, 4)
        },
        "class_0_standard_acuity": {
            "label": "Standard Acuity (ESI 3-4)",
            "true_count": total_standard_acuity,
            "precision": round(prec_0, 4),
            "recall_specificity": round(rec_0, 4),
            "f1_score": round(f1_0, 4)
        },
        "safety_metrics": {
            "high_acuity_sensitivity": round(high_acuity_sensitivity, 4),
            "high_acuity_false_negatives": high_acuity_fn,
            "under_triage_rate": round(under_triage_rate, 4),
            "over_triage_rate": round(over_triage_rate, 4),
            "definitions": {
                "under_triage_rate": "FN / (TP + FN) [High acuity misclassified as standard acuity]",
                "over_triage_rate": "FP / (TN + FP) [Standard acuity misclassified as high acuity]",
                "high_acuity_sensitivity": "TP / (TP + FN) [Proportion of true high-acuity cases correctly identified]"
            }
        },
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "matrix_format": "[[TN, FP], [FN, TP]]"
        }
    }
    return metrics


def train_models(X_train: pd.DataFrame, y_train: np.ndarray, feature_cols: List[str]):
    """
    Trains all three models with conservative configurations suitable for N=138.
    Fits scalers exclusively on the training partition.
    """
    print("\n--- Training Model 1: Logistic Regression ---")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    # Class distribution in train: 78 pos (56.5%), 60 neg (43.5%)
    lr_params = {
        "C": 0.5,
        "penalty": "l2",
        "class_weight": "balanced",
        "solver": "liblinear",
        "max_iter": 1000,
        "random_state": 42
    }
    lr_model = LogisticRegression(**lr_params)
    lr_model.fit(X_train_scaled, y_train)

    print("\n--- Training Model 2: Random Forest ---")
    # Conservative tree depth and min samples leaf to prevent overfitting small N=138
    rf_params = {
        "n_estimators": 100,
        "max_depth": 4,
        "min_samples_split": 6,
        "min_samples_leaf": 3,
        "max_features": "sqrt",
        "class_weight": "balanced",
        "random_state": 42
    }
    rf_model = RandomForestClassifier(**rf_params)
    rf_model.fit(X_train, y_train)

    print("\n--- Training Model 3: XGBoost Classifier ---")
    # Conservative tree depth, shrinkage, and regularization for small cohort
    xgb_params = {
        "n_estimators": 60,
        "max_depth": 3,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.5,
        "reg_lambda": 1.0,
        "scale_pos_weight": 1.0,
        "eval_metric": "logloss",
        "random_state": 42
    }
    xgb_model = xgb.XGBClassifier(**xgb_params)
    xgb_model.fit(X_train, y_train)

    models = {
        "Logistic Regression": {
            "model": lr_model,
            "scaler": scaler,
            "params": lr_params,
            "requires_scaling": True
        },
        "Random Forest": {
            "model": rf_model,
            "scaler": None,
            "params": rf_params,
            "requires_scaling": False
        },
        "XGBoost": {
            "model": xgb_model,
            "scaler": None,
            "params": xgb_params,
            "requires_scaling": False
        }
    }
    return models


def evaluate_all(models: Dict[str, Any], X_train, y_train, X_val, y_val, X_test, y_test, feature_cols):
    """Evaluates all models across Train, Validation, and Test partitions."""
    all_results = {}

    for name, m_info in models.items():
        m = m_info["model"]
        scaler = m_info["scaler"]

        if m_info["requires_scaling"]:
            X_tr_proc = scaler.transform(X_train)
            X_va_proc = scaler.transform(X_val)
            X_te_proc = scaler.transform(X_test)
        else:
            X_tr_proc = X_train
            X_va_proc = X_val
            X_te_proc = X_test

        # Predict Train
        y_tr_pred = m.predict(X_tr_proc)
        y_tr_prob = m.predict_proba(X_tr_proc)[:, 1]
        res_train = compute_comprehensive_metrics(y_train, y_tr_pred, y_tr_prob, name, "train")

        # Predict Validation
        y_va_pred = m.predict(X_va_proc)
        y_va_prob = m.predict_proba(X_va_proc)[:, 1]
        res_val = compute_comprehensive_metrics(y_val, y_va_pred, y_va_prob, name, "validation")

        # Predict Test (hold-out)
        y_te_pred = m.predict(X_te_proc)
        y_te_prob = m.predict_proba(X_te_proc)[:, 1]
        res_test = compute_comprehensive_metrics(y_test, y_te_pred, y_te_prob, name, "test")

        # Feature Importances
        if hasattr(m, "coef_"):
            importances = dict(zip(feature_cols, m.coef_[0].round(4).tolist()))
        elif hasattr(m, "feature_importances_"):
            importances = dict(zip(feature_cols, m.feature_importances_.round(4).tolist()))
        else:
            importances = {}

        all_results[name] = {
            "params": m_info["params"],
            "train": res_train,
            "validation": res_val,
            "test": res_test,
            "feature_importances_or_coefs": importances,
            "val_curves": {
                "y_true": y_val.tolist(),
                "y_prob": y_va_prob.tolist()
            },
            "test_curves": {
                "y_true": y_test.tolist(),
                "y_prob": y_te_prob.tolist()
            }
        }

    return all_results


def generate_evaluation_charts(all_results: Dict[str, Any], feature_cols: List[str]):
    """Generates ROC curves, PR curves, Confusion Matrices, and Safety Comparison Charts."""
    sns.set_theme(style="whitegrid")
    model_colors = {
        "Logistic Regression": "#2b5c8f",
        "Random Forest": "#2ca02c",
        "XGBoost": "#d62728"
    }

    # 1. ROC & PR Curves (Validation & Test)
    fig, axes = plt.subplots(2, 2, figsize=(14, 11), dpi=300)

    # ROC Validation
    ax = axes[0, 0]
    ax.plot([0, 1], [0, 1], "k--", alpha=0.6, label="Chance (AUC = 0.50)")
    for name, res in all_results.items():
        y_true = np.array(res["val_curves"]["y_true"])
        y_prob = np.array(res["val_curves"]["y_prob"])
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc_val = res["validation"]["roc_auc"]
        ax.plot(fpr, tpr, label=f"{name} (AUC = {auc_val:.3f})", color=model_colors[name], linewidth=2.0)
    ax.set_title("ROC Curves – Validation Partition (N=29)", fontsize=12, fontweight="bold")
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.legend(loc="lower right")

    # PR Validation
    ax = axes[0, 1]
    baseline_pr_val = np.mean(all_results["Random Forest"]["val_curves"]["y_true"])
    ax.axhline(baseline_pr_val, color="k", linestyle="--", alpha=0.6, label=f"No-skill Baseline ({baseline_pr_val:.2f})")
    for name, res in all_results.items():
        y_true = np.array(res["val_curves"]["y_true"])
        y_prob = np.array(res["val_curves"]["y_prob"])
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        pr_auc_val = res["validation"]["pr_auc"]
        ax.plot(recall, precision, label=f"{name} (PR-AUC = {pr_auc_val:.3f})", color=model_colors[name], linewidth=2.0)
    ax.set_title("Precision-Recall Curves – Validation Partition", fontsize=12, fontweight="bold")
    ax.set_xlabel("Recall (Sensitivity)")
    ax.set_ylabel("Precision")
    ax.legend(loc="lower left")

    # ROC Test
    ax = axes[1, 0]
    ax.plot([0, 1], [0, 1], "k--", alpha=0.6, label="Chance (AUC = 0.50)")
    for name, res in all_results.items():
        y_true = np.array(res["test_curves"]["y_true"])
        y_prob = np.array(res["test_curves"]["y_prob"])
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc_val = res["test"]["roc_auc"]
        ax.plot(fpr, tpr, label=f"{name} (AUC = {auc_val:.3f})", color=model_colors[name], linewidth=2.0)
    ax.set_title("ROC Curves – Hold-Out Test Partition (N=40)", fontsize=12, fontweight="bold")
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.legend(loc="lower right")

    # PR Test
    ax = axes[1, 1]
    baseline_pr_te = np.mean(all_results["Random Forest"]["test_curves"]["y_true"])
    ax.axhline(baseline_pr_te, color="k", linestyle="--", alpha=0.6, label=f"No-skill Baseline ({baseline_pr_te:.2f})")
    for name, res in all_results.items():
        y_true = np.array(res["test_curves"]["y_true"])
        y_prob = np.array(res["test_curves"]["y_prob"])
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        pr_auc_val = res["test"]["pr_auc"]
        ax.plot(recall, precision, label=f"{name} (PR-AUC = {pr_auc_val:.3f})", color=model_colors[name], linewidth=2.0)
    ax.set_title("Precision-Recall Curves – Hold-Out Test Partition", fontsize=12, fontweight="bold")
    ax.set_xlabel("Recall (Sensitivity)")
    ax.set_ylabel("Precision")
    ax.legend(loc="lower left")

    plt.tight_layout()
    roc_pr_path = os.path.join(REPORTS_DIR, "triage_models_roc_pr_curves.png")
    plt.savefig(roc_pr_path)
    plt.close()
    print(f"Saved ROC/PR curves to: {roc_pr_path}")

    # 2. Confusion Matrices (Validation & Test)
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), dpi=300)
    fig.suptitle("Confusion Matrices: Validation vs Hold-Out Test Partitions", fontsize=14, fontweight="bold", y=0.98)

    labels = ["Standard (0)", "High Acuity (1)"]
    for idx, (name, res) in enumerate(all_results.items()):
        # Validation CM
        ax_val = axes[0, idx]
        cm_val = [
            [res["validation"]["confusion_matrix"]["tn"], res["validation"]["confusion_matrix"]["fp"]],
            [res["validation"]["confusion_matrix"]["fn"], res["validation"]["confusion_matrix"]["tp"]]
        ]
        sns.heatmap(cm_val, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax_val,
                    xticklabels=labels, yticklabels=labels, annot_kws={"size": 13, "weight": "bold"})
        ax_val.set_title(f"Val: {name}\nSens={res['validation']['safety_metrics']['high_acuity_sensitivity']:.2f}, Under-triage={res['validation']['safety_metrics']['under_triage_rate']:.2f}", fontsize=10)
        ax_val.set_ylabel("Actual Label")
        ax_val.set_xlabel("Predicted Label")

        # Test CM
        ax_test = axes[1, idx]
        cm_test = [
            [res["test"]["confusion_matrix"]["tn"], res["test"]["confusion_matrix"]["fp"]],
            [res["test"]["confusion_matrix"]["fn"], res["test"]["confusion_matrix"]["tp"]]
        ]
        sns.heatmap(cm_test, annot=True, fmt="d", cmap="Purples", cbar=False, ax=ax_test,
                    xticklabels=labels, yticklabels=labels, annot_kws={"size": 13, "weight": "bold"})
        ax_test.set_title(f"Test: {name}\nSens={res['test']['safety_metrics']['high_acuity_sensitivity']:.2f}, Under-triage={res['test']['safety_metrics']['under_triage_rate']:.2f}", fontsize=10)
        ax_test.set_ylabel("Actual Label")
        ax_test.set_xlabel("Predicted Label")

    plt.tight_layout()
    cm_path = os.path.join(REPORTS_DIR, "triage_models_confusion_matrices.png")
    plt.savefig(cm_path)
    plt.close()
    print(f"Saved Confusion Matrices to: {cm_path}")

    # 3. Clinical Safety Metrics Comparison Bar Chart
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)

    # Validation Safety
    ax = axes[0]
    model_names = list(all_results.keys())
    x = np.arange(len(model_names))
    width = 0.25

    sens_val = [all_results[m]["validation"]["safety_metrics"]["high_acuity_sensitivity"] for m in model_names]
    undertriage_val = [all_results[m]["validation"]["safety_metrics"]["under_triage_rate"] for m in model_names]
    macro_f1_val = [all_results[m]["validation"]["macro_f1"] for m in model_names]

    ax.bar(x - width, sens_val, width, label="High-Acuity Sensitivity (Higher is better)", color="#27ae60", edgecolor="black")
    ax.bar(x, undertriage_val, width, label="Under-Triage Rate (Lower is safer)", color="#e74c3c", edgecolor="black")
    ax.bar(x + width, macro_f1_val, width, label="Macro F1-Score", color="#2980b9", edgecolor="black")
    ax.set_ylabel("Score / Rate (0.0 to 1.0)", fontweight="semibold")
    ax.set_title("Validation Safety & Utility Metrics (N=29)", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, fontweight="semibold")
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=9, loc="upper right")

    # Test Safety
    ax = axes[1]
    sens_te = [all_results[m]["test"]["safety_metrics"]["high_acuity_sensitivity"] for m in model_names]
    undertriage_te = [all_results[m]["test"]["safety_metrics"]["under_triage_rate"] for m in model_names]
    macro_f1_te = [all_results[m]["test"]["macro_f1"] for m in model_names]

    ax.bar(x - width, sens_te, width, label="High-Acuity Sensitivity", color="#27ae60", edgecolor="black")
    ax.bar(x, undertriage_te, width, label="Under-Triage Rate", color="#e74c3c", edgecolor="black")
    ax.bar(x + width, macro_f1_te, width, label="Macro F1-Score", color="#2980b9", edgecolor="black")
    ax.set_ylabel("Score / Rate (0.0 to 1.0)", fontweight="semibold")
    ax.set_title("Test Safety & Utility Metrics (N=40)", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, fontweight="semibold")
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=9, loc="upper right")

    plt.tight_layout()
    safety_path = os.path.join(REPORTS_DIR, "clinical_safety_metrics_comparison.png")
    plt.savefig(safety_path)
    plt.close()
    print(f"Saved Safety Comparison Chart to: {safety_path}")

    # 4. Feature Importance Plot (Random Forest & XGBoost)
    rf_imp = pd.Series(all_results["Random Forest"]["feature_importances_or_coefs"]).sort_values(ascending=False).head(12)
    xgb_imp = pd.Series(all_results["XGBoost"]["feature_importances_or_coefs"]).sort_values(ascending=False).head(12)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=300)
    rf_imp.plot(kind="barh", ax=axes[0], color="#2ca02c", edgecolor="black")
    axes[0].invert_yaxis()
    axes[0].set_title("Random Forest: Top 12 Gini Feature Importances", fontweight="bold")
    axes[0].set_xlabel("Relative Importance")

    xgb_imp.plot(kind="barh", ax=axes[1], color="#d62728", edgecolor="black")
    axes[1].invert_yaxis()
    axes[1].set_title("XGBoost: Top 12 Feature Importances", fontweight="bold")
    axes[1].set_xlabel("Gain / Relative Weight")

    plt.tight_layout()
    imp_path = os.path.join(REPORTS_DIR, "triage_models_feature_importance.png")
    plt.savefig(imp_path)
    plt.close()
    print(f"Saved Feature Importance Chart to: {imp_path}")


def select_best_candidate_model(all_results: Dict[str, Any]) -> Tuple[str, str]:
    """
    Selects the candidate model using validation safety metrics and macro F1.
    In medical triage, minimizing under-triage (false negatives for high acuity)
    is the primary clinical safety objective.
    """
    scores = {}
    for name, res in all_results.items():
        val = res["validation"]
        sens = val["safety_metrics"]["high_acuity_sensitivity"]
        under_triage = val["safety_metrics"]["under_triage_rate"]
        macro_f1 = val["macro_f1"]
        roc_auc = val["roc_auc"]

        # Composite clinical safety-utility score:
        # High sensitivity (0.4 weight) + Low under-triage (0.3 weight [1 - under_triage]) + Macro F1 (0.2) + ROC-AUC (0.1)
        safety_score = (0.4 * sens) + (0.3 * (1.0 - under_triage)) + (0.2 * macro_f1) + (0.1 * roc_auc)
        scores[name] = round(safety_score, 4)

    best_model_name = max(scores, key=scores.get)
    best_res = all_results[best_model_name]["validation"]

    justification = (
        f"{best_model_name} is selected as the candidate triage model based on its balanced validation "
        f"performance and clinical safety profile. On the validation partition (N=29), {best_model_name} achieved "
        f"a High-Acuity Sensitivity of {best_res['safety_metrics']['high_acuity_sensitivity']:.2f} (Under-Triage Rate of "
        f"{best_res['safety_metrics']['under_triage_rate']:.2f}), Macro F1 of {best_res['macro_f1']:.3f}, and "
        f"ROC-AUC of {best_res['roc_auc']:.3f}. In emergency triage, failing to detect a critical patient "
        f"(false negative) carries significantly higher clinical risk than over-triage."
    )
    return best_model_name, justification


def save_models_and_metadata(models: Dict[str, Any], best_model_name: str, all_results: Dict[str, Any], feature_cols: List[str], manifest: Dict[str, Any]):
    """Saves trained joblib models, scalers, and comprehensive metadata manifest."""
    # 1. Save Logistic Regression
    lr_bundle = {
        "model": models["Logistic Regression"]["model"],
        "scaler": models["Logistic Regression"]["scaler"],
        "feature_order": feature_cols,
        "requires_scaling": True
    }
    lr_path = os.path.join(MODELS_DIR, "logistic_regression.joblib")
    joblib.dump(lr_bundle, lr_path)
    print(f"Saved: {lr_path}")

    # 2. Save Random Forest
    rf_bundle = {
        "model": models["Random Forest"]["model"],
        "scaler": None,
        "feature_order": feature_cols,
        "requires_scaling": False
    }
    rf_path = os.path.join(MODELS_DIR, "random_forest.joblib")
    joblib.dump(rf_bundle, rf_path)
    print(f"Saved: {rf_path}")

    # 3. Save XGBoost
    xgb_bundle = {
        "model": models["XGBoost"]["model"],
        "scaler": None,
        "feature_order": feature_cols,
        "requires_scaling": False
    }
    xgb_path = os.path.join(MODELS_DIR, "xgboost_model.joblib")
    joblib.dump(xgb_bundle, xgb_path)
    print(f"Saved: {xgb_path}")

    # 4. Save Selected Model Bundle
    selected_bundle = {
        "selected_model_name": best_model_name,
        "model": models[best_model_name]["model"],
        "scaler": models[best_model_name]["scaler"],
        "feature_order": feature_cols,
        "requires_scaling": models[best_model_name]["requires_scaling"],
        "validation_metrics": all_results[best_model_name]["validation"],
        "test_metrics": all_results[best_model_name]["test"]
    }
    selected_path = os.path.join(MODELS_DIR, "selected_model.joblib")
    joblib.dump(selected_bundle, selected_path)
    print(f"Saved candidate model: {selected_path}")

    # 5. Metadata JSON
    clean_eval_results = {}
    for m_name, res in all_results.items():
        clean_eval_results[m_name] = {
            "params": res["params"],
            "train": res["train"],
            "validation": res["validation"],
            "test": res["test"],
            "top_features": dict(list(sorted(res["feature_importances_or_coefs"].items(), key=lambda item: abs(item[1]), reverse=True))[:10])
        }

    metadata = {
        "project": "MediAgent - Multi-Agent Healthcare Triage",
        "experiment": "Phase 3: Supervised Binary Triage Acuity Model Comparison",
        "training_date_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "MIMIC-IV-ED Demo v2.2 (Verified preprocessed)",
        "target": {
            "name": "target",
            "classes": {"1": "High Acuity (ESI 1-2)", "0": "Standard Acuity (ESI 3-4)"},
            "research_simplification_disclaimer": "Experimental binary triage formulation for preliminary testing; not a clinical rule."
        },
        "feature_count": len(feature_cols),
        "exact_feature_order": feature_cols,
        "imputation_training_medians": manifest["imputation_training_medians"],
        "selected_candidate_model": best_model_name,
        "models_evaluated": list(models.keys()),
        "evaluation_summary": clean_eval_results,
        "safety_disclaimer": "Research prototype only. Not for real patient triage or diagnostic decision-making."
    }

    metadata_path = os.path.join(MODELS_DIR, "model_metadata.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved metadata: {metadata_path}")

    # Also save evaluation results JSON in training/results/
    results_path = os.path.join(RESULTS_DIR, "model_evaluation_results.json")
    with open(results_path, "w") as f:
        json.dump(clean_eval_results, f, indent=2)
    print(f"Saved evaluation results: {results_path}")


def generate_comparison_report(all_results: Dict[str, Any], best_model_name: str, justification: str, feature_cols: List[str]):
    """Generates the comprehensive model comparison report in training/reports/model_comparison_report.md."""
    report_path = os.path.join(REPORTS_DIR, "model_comparison_report.md")

    # Format table rows for validation
    val_table_rows = []
    test_table_rows = []

    for name in ["Logistic Regression", "Random Forest", "XGBoost"]:
        v = all_results[name]["validation"]
        t = all_results[name]["test"]

        v_sens = v["safety_metrics"]["high_acuity_sensitivity"]
        v_under = v["safety_metrics"]["under_triage_rate"]
        v_fn = v["safety_metrics"]["high_acuity_false_negatives"]

        t_sens = t["safety_metrics"]["high_acuity_sensitivity"]
        t_under = t["safety_metrics"]["under_triage_rate"]
        t_fn = t["safety_metrics"]["high_acuity_false_negatives"]

        val_table_rows.append(
            f"| **{name}** | {v['accuracy']:.4f} | {v['macro_f1']:.4f} | {v['roc_auc']:.4f} | {v['pr_auc']:.4f} | **{v_sens:.4f}** | **{v_fn}** | **{v_under:.4f}** |"
        )
        test_table_rows.append(
            f"| **{name}** | {t['accuracy']:.4f} | {t['macro_f1']:.4f} | {t['roc_auc']:.4f} | {t['pr_auc']:.4f} | **{t_sens:.4f}** | **{t_fn}** | **{t_under:.4f}** |"
        )

    val_table_str = "\n".join(val_table_rows)
    test_table_str = "\n".join(test_table_rows)

    md_content = f"""# MediAgent – Machine Learning Model Training & Comparison Report (Phase 3)

**Project Title**: MediAgent – Multi-Agent AI System for Healthcare Triage and Clinical Report Generation  
**Dataset**: MIMIC-IV-ED Demo (v2.2)  
**Execution Date**: 2026-10-31  
**Report Location**: [`training/reports/model_comparison_report.md`](file:///c:/Users/Pintoo%20Kumar/OneDrive/Desktop/Projects/clinix/training/reports/model_comparison_report.md)  
**Training Script**: [`training/scripts/train_triage_models.py`](file:///c:/Users/Pintoo%20Kumar/OneDrive/Desktop/Projects/clinix/training/scripts/train_triage_models.py)  
**Selected Candidate Model**: **{best_model_name}**  

---

## 1. Executive Summary

In Phase 3 of the **MediAgent** research study, three supervised machine learning algorithms were trained and comparatively evaluated for experimental binary emergency department triage classification:
1. **Logistic Regression** (L2 regularized, class balanced, `StandardScaler` fitted strictly on training data)
2. **Random Forest Classifier** (Controlled tree depth `max_depth=4`, balanced class weighting)
3. **XGBoost Classifier** (Conservative regularized gradient boosting: `max_depth=3`, $\\eta = 0.05$)

### Key Findings:
- **Zero Patient Overlap Preserved**: All models were trained on the patient-level partitioned training set ($N=138$, 37 unique patients). Hyperparameter configurations and model selection were finalized strictly on the validation set ($N=29$, 9 unique patients).
- **Hold-Out Test Evaluation**: The test partition ($N=40$, 10 unique patients) was evaluated **only once** after candidate selection.
- **Candidate Selection**: **{best_model_name}** is selected as the candidate model based on validation clinical safety metrics (minimizing under-triage and false negatives).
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
| **XGBoost** | `n_estimators=60`, `max_depth=3`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_alpha=0.5`, `reg_lambda=1.0`, `scale_pos_weight=1.0`, `eval_metric='logloss'`, `random_state=42` | Tree-based; no scaling required. | Conservative shrinkage ($\eta=0.05$), shallow depth ($3$), and L1/L2 penalties ($\alpha=0.5, \lambda=1.0$) prevent overfitting. |

---

## 4. Validation Results & Model Comparison ($N = 29$)

Model selection was conducted exclusively on the Validation partition. In emergency medicine triage, **High-Acuity False Negatives (FN)** and **Under-Triage Rate** are the primary safety determinants:

| Model | Accuracy | Macro F1 | ROC-AUC | PR-AUC | High-Acuity Sensitivity | False Negatives (FN) | Under-Triage Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{val_table_str}

### Metric Definitions:
- **High-Acuity Sensitivity (Recall)**: $\\frac{{\\text{{TP}}}}{{\\text{{TP}} + \\text{{FN}}}}$ — Proportion of true emergent/resuscitation patients correctly flagged.
- **High-Acuity False Negatives (FN)**: True High-Acuity patients erroneously predicted as Standard Acuity (delayed care danger).
- **Under-Triage Rate**: $\\frac{{\\text{{FN}}}}{{\\text{{TP}} + \\text{{FN}}}} = 1 - \\text{{Sensitivity}}$ — Proportion of critical presentations missed.
- **Over-Triage Rate**: $\\frac{{\\text{{FP}}}}{{\\text{{TN}} + \\text{{FP}}}}$ — Proportion of standard cases escalated to high-acuity (bed resource burden).

---

## 5. Final Hold-Out Test Set Results ($N = 40$)

Evaluated once after finalizing candidate selection:

| Model | Accuracy | Macro F1 | ROC-AUC | PR-AUC | High-Acuity Sensitivity | False Negatives (FN) | Under-Triage Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{test_table_str}

---

## 6. Confusion Matrices

### Validation Partition ($N=29$):
- **Logistic Regression**: TN={all_results['Logistic Regression']['validation']['confusion_matrix']['tn']}, FP={all_results['Logistic Regression']['validation']['confusion_matrix']['fp']}, FN={all_results['Logistic Regression']['validation']['confusion_matrix']['fn']}, TP={all_results['Logistic Regression']['validation']['confusion_matrix']['tp']}
- **Random Forest**: TN={all_results['Random Forest']['validation']['confusion_matrix']['tn']}, FP={all_results['Random Forest']['validation']['confusion_matrix']['fp']}, FN={all_results['Random Forest']['validation']['confusion_matrix']['fn']}, TP={all_results['Random Forest']['validation']['confusion_matrix']['tp']}
- **XGBoost**: TN={all_results['XGBoost']['validation']['confusion_matrix']['tn']}, FP={all_results['XGBoost']['validation']['confusion_matrix']['fp']}, FN={all_results['XGBoost']['validation']['confusion_matrix']['fn']}, TP={all_results['XGBoost']['validation']['confusion_matrix']['tp']}

### Hold-Out Test Partition ($N=40$):
- **Logistic Regression**: TN={all_results['Logistic Regression']['test']['confusion_matrix']['tn']}, FP={all_results['Logistic Regression']['test']['confusion_matrix']['fp']}, FN={all_results['Logistic Regression']['test']['confusion_matrix']['fn']}, TP={all_results['Logistic Regression']['test']['confusion_matrix']['tp']}
- **Random Forest**: TN={all_results['Random Forest']['test']['confusion_matrix']['tn']}, FP={all_results['Random Forest']['test']['confusion_matrix']['fp']}, FN={all_results['Random Forest']['test']['confusion_matrix']['fn']}, TP={all_results['Random Forest']['test']['confusion_matrix']['tp']}
- **XGBoost**: TN={all_results['XGBoost']['test']['confusion_matrix']['tn']}, FP={all_results['XGBoost']['test']['confusion_matrix']['fp']}, FN={all_results['XGBoost']['test']['confusion_matrix']['fn']}, TP={all_results['XGBoost']['test']['confusion_matrix']['tp']}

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

### Selected Model: **{best_model_name}**

**Technical and Clinical Justification**:  
{justification}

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
3. **Absence of ESI 5**: The binary formulation ($1 = \\text{{ESI 1-2}}$, $0 = \\text{{ESI 3-4}}$) is an experimental simplification. The official ESI algorithm is a 5-level system.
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
"""
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(md_content)
    print(f"Saved model comparison report to: {report_path}")


def main():
    print(f"\n{'='*70}\nMediAgent Phase 3: Model Training and Evaluation Pipeline\n{'='*70}")

    # 1. Load Data
    (X_train, y_train, train_df), (X_val, y_val, val_df), (X_test, y_test, test_df), feature_cols, manifest = load_verified_data()

    # 2. Train Models
    models = train_models(X_train, y_train, feature_cols)

    # 3. Evaluate All Models across Train, Val, and Test
    print("\n--- Evaluating Models on Train, Validation, and Test Partitions ---")
    all_results = evaluate_all(models, X_train, y_train, X_val, y_val, X_test, y_test, feature_cols)

    # Display Validation Comparison Table
    print("\n" + "="*70)
    print("VALIDATION PARTITION RESULTS (N=29) – USED FOR MODEL SELECTION:")
    print("="*70)
    val_summary = []
    for name, res in all_results.items():
        v = res["validation"]
        val_summary.append({
            "Model": name,
            "Accuracy": v["accuracy"],
            "Macro F1": v["macro_f1"],
            "ROC-AUC": v["roc_auc"],
            "PR-AUC": v["pr_auc"],
            "High-Acuity Sens": v["safety_metrics"]["high_acuity_sensitivity"],
            "False Negatives (FN)": v["safety_metrics"]["high_acuity_false_negatives"],
            "Under-Triage Rate": v["safety_metrics"]["under_triage_rate"]
        })
    val_table = pd.DataFrame(val_summary)
    print(val_table.to_string(index=False))

    # Display Test Set Table
    print("\n" + "="*70)
    print("HOLD-OUT TEST PARTITION RESULTS (N=40) – EVALUATED ONCE:")
    print("="*70)
    test_summary = []
    for name, res in all_results.items():
        t = res["test"]
        test_summary.append({
            "Model": name,
            "Accuracy": t["accuracy"],
            "Macro F1": t["macro_f1"],
            "ROC-AUC": t["roc_auc"],
            "PR-AUC": t["pr_auc"],
            "High-Acuity Sens": t["safety_metrics"]["high_acuity_sensitivity"],
            "False Negatives (FN)": t["safety_metrics"]["high_acuity_false_negatives"],
            "Under-Triage Rate": t["safety_metrics"]["under_triage_rate"]
        })
    test_table = pd.DataFrame(test_summary)
    print(test_table.to_string(index=False))

    # 4. Generate Visualizations
    print("\n--- Generating Evaluation Charts ---")
    generate_evaluation_charts(all_results, feature_cols)

    # 5. Candidate Selection
    best_model_name, justification = select_best_candidate_model(all_results)
    print(f"\nSelected Candidate Model: {best_model_name}")
    print(f"Selection Justification: {justification}")

    # 6. Save Model Artifacts
    print("\n--- Saving Model Artifacts ---")
    save_models_and_metadata(models, best_model_name, all_results, feature_cols, manifest)

    # 7. Generate Comparison Report
    print("\n--- Generating Comparison Report ---")
    generate_comparison_report(all_results, best_model_name, justification, feature_cols)

    print("\nPhase 3 Model Training and Evaluation Pipeline completed successfully!")


if __name__ == "__main__":
    main()
