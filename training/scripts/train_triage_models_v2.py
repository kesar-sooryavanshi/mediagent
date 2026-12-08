"""
MediAgent - Phase A: ML Model Retraining, Cross-Validation, Calibration & Evaluation (v2)
Script Location: training/scripts/train_triage_models_v2.py

Requirements satisfied:
- Preserves all v1 checkpoints in training/models/*.joblib.
- Saves new v2 checkpoints in training/models/v2/.
- Uses StratifiedGroupKFold (5 folds, grouped by subject_id) strictly on dev.csv.
- Never touches test.csv during hyperparameter tuning or calibration.
- Fits imputation, scaling, and TF-IDF strictly inside sklearn Pipelines per CV fold.
- Evaluates Accuracy, Macro Precision/Recall/F1, Per-Class F1, Sensitivity, Specificity,
  ROC-AUC, PR-AUC, Confusion Matrix, Brier Score, ECE, and 1000x Bootstrap 95% CIs.
"""

import os
import json
import joblib
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timezone
from typing import Dict, Any, List, Tuple

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV, cross_val_predict
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    brier_score_loss, roc_curve, precision_recall_curve
)

SEED = 42
np.random.seed(SEED)

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_V2_DIR = os.path.join(BASE_DIR, "training", "data", "processed_v2")
MODELS_V2_DIR = os.path.join(BASE_DIR, "training", "models", "v2")
RESULTS_DIR = os.path.join(BASE_DIR, "training", "results")
REPORTS_V2_DIR = os.path.join(BASE_DIR, "training", "reports", "v2")

os.makedirs(MODELS_V2_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(REPORTS_V2_DIR, exist_ok=True)

LOG_PATH = os.path.join(RESULTS_DIR, "training_log_v2.txt")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_PATH, mode="w", encoding="utf-8"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("mediagent_phase_a_v2")


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 5) -> float:
    """Compute Expected Calibration Error (ECE)."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if mask.sum() > 0:
            acc_bin = y_true[mask].mean()
            conf_bin = y_prob[mask].mean()
            ece += (mask.sum() / n) * abs(acc_bin - conf_bin)
    return round(float(ece), 4)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, Any]:
    """Compute full classification, clinical safety, and calibration metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]

    acc = float(accuracy_score(y_true, y_pred))
    macro_prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    f1_0 = float(f1_score(y_true, y_pred, pos_label=0, zero_division=0))
    f1_1 = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
    prec_1 = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
    sens = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    spec = float(recall_score(y_true, y_pred, pos_label=0, zero_division=0))

    under_triage = float(fn / (tp + fn)) if (tp + fn) > 0 else 0.0
    over_triage = float(fp / (tn + fp)) if (tn + fp) > 0 else 0.0

    roc_auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else float("nan")
    pr_auc = float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else float("nan")
    brier = float(brier_score_loss(y_true, y_prob))
    ece = compute_ece(y_true, y_prob, n_bins=5)

    return {
        "threshold": round(float(threshold), 4),
        "sample_size": int(len(y_true)),
        "accuracy": round(acc, 4),
        "macro_precision": round(macro_prec, 4),
        "macro_recall": round(macro_rec, 4),
        "macro_f1": round(macro_f1, 4),
        "class_0_f1": round(f1_0, 4),
        "class_1_f1": round(f1_1, 4),
        "precision_high_acuity": round(prec_1, 4),
        "sensitivity": round(sens, 4),
        "specificity": round(spec, 4),
        "under_triage_rate": round(under_triage, 4),
        "over_triage_rate": round(over_triage, 4),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "brier_score": round(brier, 4),
        "ece": ece,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    groups: np.ndarray,
    threshold: float = 0.5,
    n_boot: int = 1000,
    seed: int = SEED
) -> Dict[str, List[float]]:
    """Patient-clustered bootstrap 95% confidence intervals."""
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(groups)
    metrics_boot: Dict[str, List[float]] = {
        "accuracy": [], "macro_f1": [], "roc_auc": [], "pr_auc": [], "sensitivity": [], "specificity": []
    }

    for _ in range(n_boot):
        sampled_groups = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        idx = np.concatenate([np.where(groups == g)[0] for g in sampled_groups])
        yt = y_true[idx]
        yp = y_prob[idx]
        if len(np.unique(yt)) < 2:
            continue
        m = compute_metrics(yt, yp, threshold=threshold)
        for k in metrics_boot:
            metrics_boot[k].append(m[k])

    cis: Dict[str, List[float]] = {}
    for k, vals in metrics_boot.items():
        if vals:
            cis[k] = [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]
        else:
            cis[k] = [float("nan"), float("nan")]
    return cis


def build_preprocessor(numeric_cols: List[str], text_col: str, scale_numeric: bool) -> ColumnTransformer:
    """Build leak-free ColumnTransformer for numeric vitals + chief complaint TF-IDF."""
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    num_pipe = Pipeline(num_steps)

    txt_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=25, ngram_range=(1, 2), min_df=2, stop_words="english"))
    ])

    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, numeric_cols),
            ("txt", txt_pipe, text_col),
        ],
        remainder="drop"
    )


def select_clinical_threshold(y_true: np.ndarray, y_oof_prob: np.ndarray, min_sens: float = 0.80) -> float:
    """Select threshold on OOF Dev probabilities maximizing Youden's J subject to min sensitivity."""
    best_t = 0.50
    best_j = -1.0
    for t in np.linspace(0.20, 0.80, 61):
        y_pred = (y_oof_prob >= t).astype(int)
        sens = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
        spec = recall_score(y_true, y_pred, pos_label=0, zero_division=0)
        if sens >= min_sens:
            j = sens + spec - 1.0
            if j > best_j:
                best_j = j
                best_t = float(t)
    return round(best_t, 2)


def main():
    logger.info("=== MediAgent Phase A: ML Model Retraining (v2) Started ===")
    dev_df = pd.read_csv(os.path.join(DATA_V2_DIR, "dev.csv"))
    test_df = pd.read_csv(os.path.join(DATA_V2_DIR, "test.csv"))
    with open(os.path.join(DATA_V2_DIR, "feature_columns_v2.json"), "r", encoding="utf-8") as f:
        manifest = json.load(f)

    numeric_cols = manifest["numeric_features"]
    text_col = manifest["text_feature"]
    dev_df[text_col] = dev_df[text_col].fillna("")
    test_df[text_col] = test_df[text_col].fillna("")

    X_dev = dev_df[numeric_cols + [text_col]]
    y_dev = dev_df["target"].astype(int).values
    groups_dev = dev_df["subject_id"].values

    X_test = test_df[numeric_cols + [text_col]]
    y_test = test_df["target"].astype(int).values
    groups_test = test_df["subject_id"].values

    pos_count = int((y_dev == 1).sum())
    neg_count = int((y_dev == 0).sum())
    spw = round(neg_count / max(pos_count, 1), 3)

    logger.info(f"Loaded Dev N={len(dev_df)} ({dev_df['subject_id'].nunique()} patients), Test N={len(test_df)} ({test_df['subject_id'].nunique()} patients)")
    logger.info(f"Dev class balance: Pos={pos_count}, Neg={neg_count}, scale_pos_weight={spw}")

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)

    model_specs = {
        "Logistic Regression": {
            "pipeline": Pipeline([
                ("prep", build_preprocessor(numeric_cols, text_col, scale_numeric=True)),
                ("clf", LogisticRegression(class_weight="balanced", solver="liblinear", max_iter=2000, random_state=SEED))
            ]),
            "param_grid": {
                "clf__C": [0.05, 0.1, 0.25, 0.5, 1.0],
                "clf__penalty": ["l1", "l2"],
            },
            "cal_method": "sigmoid",
        },
        "Random Forest": {
            "pipeline": Pipeline([
                ("prep", build_preprocessor(numeric_cols, text_col, scale_numeric=False)),
                ("clf", RandomForestClassifier(class_weight="balanced", random_state=SEED, n_jobs=1))
            ]),
            "param_grid": {
                "clf__n_estimators": [100, 200],
                "clf__max_depth": [3, 4, 6],
                "clf__min_samples_leaf": [3, 5, 8],
                "clf__max_features": ["sqrt", 0.3],
            },
            "cal_method": "sigmoid",
        },
        "XGBoost": {
            "pipeline": Pipeline([
                ("prep", build_preprocessor(numeric_cols, text_col, scale_numeric=False)),
                ("clf", xgb.XGBClassifier(eval_metric="logloss", random_state=SEED, n_jobs=1))
            ]),
            "param_grid": {
                "clf__n_estimators": [40, 80, 120],
                "clf__max_depth": [2, 3],
                "clf__learning_rate": [0.03, 0.05, 0.1],
                "clf__subsample": [0.8],
                "clf__colsample_bytree": [0.7, 0.9],
                "clf__reg_alpha": [0.5, 1.5],
                "clf__reg_lambda": [1.0, 3.0],
                "clf__scale_pos_weight": [1.0, spw],
            },
            "cal_method": "sigmoid",
        },
    }

    results: Dict[str, Any] = {}
    test_curves: Dict[str, Dict[str, Any]] = {}

    for name, spec in model_specs.items():
        logger.info(f"--- Tuning {name} via 5-fold StratifiedGroupKFold (scoring=roc_auc) ---")
        grid = GridSearchCV(
            estimator=spec["pipeline"],
            param_grid=spec["param_grid"],
            scoring="roc_auc",
            cv=cv,
            n_jobs=1,
            refit=True,
        )
        grid.fit(X_dev, y_dev, groups=groups_dev)
        best_pipe = grid.best_estimator_
        best_cv_auc = round(float(grid.best_score_), 4)
        logger.info(f"{name} best params: {grid.best_params_} | Mean CV ROC-AUC: {best_cv_auc}")

        # Out-of-fold probabilities on Dev (uncalibrated)
        oof_raw = cross_val_predict(best_pipe, X_dev, y_dev, cv=cv, groups=groups_dev, method="predict_proba")[:, 1]
        cv_raw_metrics = compute_metrics(y_dev, oof_raw, threshold=0.5)

        # Calibrated classifier fitted on Dev using 5-fold StratifiedGroupKFold
        cal_cv = list(cv.split(X_dev, y_dev, groups_dev))
        cal_model = CalibratedClassifierCV(estimator=best_pipe, method=spec["cal_method"], cv=cal_cv)
        cal_model.fit(X_dev, y_dev)

        oof_cal = cross_val_predict(
            CalibratedClassifierCV(estimator=best_pipe, method=spec["cal_method"], cv=3),
            X_dev, y_dev, cv=cv, groups=groups_dev, method="predict_proba"
        )[:, 1]
        cv_cal_metrics = compute_metrics(y_dev, oof_cal, threshold=0.5)
        opt_thresh = select_clinical_threshold(y_dev, oof_cal, min_sens=0.80)

        # Single-pass evaluation on untouched hold-out Test set
        test_prob_raw = best_pipe.predict_proba(X_test)[:, 1]
        test_prob_cal = cal_model.predict_proba(X_test)[:, 1]

        test_metrics_default = compute_metrics(y_test, test_prob_cal, threshold=0.50)
        test_metrics_tuned = compute_metrics(y_test, test_prob_cal, threshold=opt_thresh)
        test_ci_default = bootstrap_ci(y_test, test_prob_cal, groups_test, threshold=0.50, n_boot=1000, seed=SEED)
        test_ci_tuned = bootstrap_ci(y_test, test_prob_cal, groups_test, threshold=opt_thresh, n_boot=1000, seed=SEED)

        logger.info(
            f"{name} Test (t=0.50): Acc={test_metrics_default['accuracy']}, "
            f"MacroF1={test_metrics_default['macro_f1']}, AUC={test_metrics_default['roc_auc']}, "
            f"Sens={test_metrics_default['sensitivity']}, Spec={test_metrics_default['specificity']}, "
            f"Brier={test_metrics_default['brier_score']}"
        )

        # Save v2 checkpoint (both calibrated model + metadata)
        slug = name.lower().replace(" ", "_")
        ckpt_path = os.path.join(MODELS_V2_DIR, f"{slug}_v2.joblib")
        joblib.dump({
            "model_name": name,
            "calibrated_model": cal_model,
            "uncalibrated_pipeline": best_pipe,
            "optimal_threshold": opt_thresh,
            "numeric_features": numeric_cols,
            "text_feature": text_col,
            "seed": SEED,
        }, ckpt_path)

        results[name] = {
            "best_params": grid.best_params_,
            "cv_mean_roc_auc": best_cv_auc,
            "cv_oof_uncalibrated": cv_raw_metrics,
            "cv_oof_calibrated": cv_cal_metrics,
            "optimal_clinical_threshold": opt_thresh,
            "test_uncalibrated_brier": round(float(brier_score_loss(y_test, test_prob_raw)), 4),
            "test_calibrated_t050": test_metrics_default,
            "test_calibrated_t050_ci95": test_ci_default,
            "test_calibrated_tuned": test_metrics_tuned,
            "test_calibrated_tuned_ci95": test_ci_tuned,
            "checkpoint_path": ckpt_path,
        }
        test_curves[name] = {"y_prob_cal": test_prob_cal, "y_prob_raw": test_prob_raw}

    # Select best model on CV ROC-AUC + CV Macro-F1 (strictly without peeking at test set!)
    selected_name = max(results.keys(), key=lambda k: (results[k]["cv_mean_roc_auc"], results[k]["cv_oof_calibrated"]["macro_f1"]))
    selected_src = os.path.join(MODELS_V2_DIR, f"{selected_name.lower().replace(' ', '_')}_v2.joblib")
    selected_dst = os.path.join(MODELS_V2_DIR, "selected_model_v2.joblib")
    joblib.dump(joblib.load(selected_src), selected_dst)
    logger.info(f"Selected best model (by 5-fold CV ROC-AUC): {selected_name} -> {selected_dst}")

    # Visualizations: Confusion Matrices + ROC/PR + Calibration Curve
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=250)
    for ax, (name, res) in zip(axes, results.items()):
        cm_d = res["test_calibrated_t050"]["confusion_matrix"]
        mat = np.array([[cm_d["tn"], cm_d["fp"]], [cm_d["fn"], cm_d["tp"]]])
        sns.heatmap(mat, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["Std (0)", "High (1)"], yticklabels=["Std (0)", "High (1)"])
        ax.set_title(f"{name} (Test t=0.50)\nAUC={res['test_calibrated_t050']['roc_auc']} | F1={res['test_calibrated_t050']['macro_f1']}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    plt.tight_layout()
    cm_fig_path = os.path.join(REPORTS_V2_DIR, "confusion_matrices_v2.png")
    plt.savefig(cm_fig_path)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=250)
    for name, cdata in test_curves.items():
        fpr, tpr, _ = roc_curve(y_test, cdata["y_prob_cal"])
        axes[0].plot(fpr, tpr, lw=2, label=f"{name} (AUC={results[name]['test_calibrated_t050']['roc_auc']})")
        frac_pos, mean_pred = calibration_curve(y_test, cdata["y_prob_cal"], n_bins=5, strategy="quantile")
        axes[1].plot(mean_pred, frac_pos, marker="o", lw=2, label=f"{name} (Brier={results[name]['test_calibrated_t050']['brier_score']})")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_title("Test Set ROC Curves (v2 Calibrated)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right")
    axes[1].plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect Calibration")
    axes[1].set_title("Test Set Calibration Reliability (v2)")
    axes[1].set_xlabel("Mean Predicted Probability")
    axes[1].set_ylabel("Observed High-Acuity Fraction")
    axes[1].legend(loc="upper left")
    plt.tight_layout()
    roc_cal_path = os.path.join(REPORTS_V2_DIR, "roc_and_calibration_v2.png")
    plt.savefig(roc_cal_path)
    plt.close()

    # Save JSON results & metadata
    output_json = {
        "experiment": "Phase A: MediAgent ML Retraining (v2)",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "selected_model_by_cv": selected_name,
        "dev_samples": int(len(dev_df)),
        "test_samples": int(len(test_df)),
        "models": results,
    }
    eval_json_path = os.path.join(RESULTS_DIR, "model_evaluation_results_v2.json")
    with open(eval_json_path, "w", encoding="utf-8") as f:
        json.dump(output_json, f, indent=2)

    meta_v2_path = os.path.join(MODELS_V2_DIR, "model_metadata_v2.json")
    with open(meta_v2_path, "w", encoding="utf-8") as f:
        json.dump({
            "version": "v2",
            "seed": SEED,
            "selected_model": selected_name,
            "numeric_features": numeric_cols,
            "text_feature": text_col,
            "legacy_v1_preserved": True,
        }, f, indent=2)

    # Generate Markdown comparison report
    rows = []
    for name, r in results.items():
        t = r["test_calibrated_t050"]
        ci = r["test_calibrated_t050_ci95"]
        rows.append(
            f"| **{name}** | {r['cv_mean_roc_auc']:.4f} | {t['accuracy']:.4f} {ci['accuracy']} | "
            f"{t['macro_precision']:.4f} | {t['macro_recall']:.4f} | {t['macro_f1']:.4f} {ci['macro_f1']} | "
            f"{t['class_0_f1']:.4f} / {t['class_1_f1']:.4f} | {t['sensitivity']:.4f} | {t['specificity']:.4f} | "
            f"{t['roc_auc']:.4f} {ci['roc_auc']} | {t['pr_auc']:.4f} | {t['brier_score']:.4f} / {t['ece']:.4f} |"
        )

    report_md = f"""# MediAgent Phase A — ML Retraining & Evaluation Report (v2)

- **Execution Timestamp (UTC):** {output_json['timestamp_utc']}
- **Random Seed:** `{SEED}`
- **Selected Model (by 5-fold Group CV ROC-AUC):** **{selected_name}**
- **Legacy v1 Checkpoints:** Preserved untouched in `training/models/*.joblib`

## Test Set Comparison (Calibrated, Threshold = 0.50, Untouched Test N={len(test_df)})

| Model | CV ROC-AUC | Test Acc (95% CI) | Macro Prec | Macro Rec | Macro F1 (95% CI) | Class 0/1 F1 | Sensitivity | Specificity | ROC-AUC (95% CI) | PR-AUC | Brier / ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(rows)}

## Artifacts
- Checkpoints: `training/models/v2/`
- Evaluation JSON: `training/results/model_evaluation_results_v2.json`
- Training Log: `training/results/training_log_v2.txt`
- Visualizations: `training/reports/v2/confusion_matrices_v2.png`, `training/reports/v2/roc_and_calibration_v2.png`
"""
    with open(os.path.join(REPORTS_V2_DIR, "model_comparison_report_v2.md"), "w", encoding="utf-8") as f:
        f.write(report_md)

    logger.info("=== Phase A Training & Evaluation Completed Successfully ===")


if __name__ == "__main__":
    main()
