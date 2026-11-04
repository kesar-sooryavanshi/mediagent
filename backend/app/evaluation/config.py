"""
Phase 9 Evaluation Framework — Configuration & Global Research Constants
========================================================================
Project Research Title:
"A Safety-Aware Multi-Agent Framework for Reliable Healthcare Triage and Evidence-Grounded Medical Report Generation"

Research Protocol:
- Research prototype evaluation only (NOT for clinical diagnosis or prescription).
- Strictly preserves existing ML models, training splits, and decision thresholds.
- Separates MIMIC-IV-ED Demo test split results from synthetic software stress tests.
- Zero fabrication of citations, metrics, or experimental results.
"""

from pathlib import Path
from typing import Dict, Any

# Root Paths
EVALUATION_DIR = Path(__file__).resolve().parent
BACKEND_DIR = EVALUATION_DIR.parent.parent
PROJECT_ROOT = BACKEND_DIR.parent

# Dataset Paths
TRAINING_DIR = PROJECT_ROOT / "training"
PROCESSED_DATA_DIR = TRAINING_DIR / "data" / "processed"
MIMIC_TEST_CSV = PROCESSED_DATA_DIR / "test.csv"
MIMIC_TRAIN_CSV = PROCESSED_DATA_DIR / "train.csv"
MIMIC_VAL_CSV = PROCESSED_DATA_DIR / "val.csv"
FEATURE_COLUMNS_JSON = PROCESSED_DATA_DIR / "feature_columns.json"

# Model Paths
MODELS_DIR = TRAINING_DIR / "models"
XGBOOST_MODEL_PATH = MODELS_DIR / "xgboost_model.joblib"
LOGISTIC_REGRESSION_MODEL_PATH = MODELS_DIR / "logistic_regression.joblib"
RANDOM_FOREST_MODEL_PATH = MODELS_DIR / "random_forest.joblib"
SELECTED_MODEL_PATH = MODELS_DIR / "selected_model.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"
MODEL_RESULTS_JSON = TRAINING_DIR / "results" / "model_evaluation_results.json"

# Output Paths for Phase 9 Experiments
RESULTS_OUTPUT_DIR = EVALUATION_DIR / "results"
RESULTS_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Standard Research Disclaimers
RESEARCH_DISCLAIMER = (
    "RESEARCH PROTOTYPE EVALUATION NOTICE: The evaluation framework, metrics, and benchmarks "
    "are intended exclusively for academic research into multi-agent systems and clinical decision support. "
    "This system is not cleared or certified for medical diagnosis, clinical triage, or patient management."
)

SYNTHETIC_DATA_NOTICE = (
    "DATA PROVENANCE NOTICE: Synthetic test vignettes are engineered specifically for software reliability, "
    "adversarial boundary verification, and safety rule validation. They do not represent real-world clinical validation."
)

MIMIC_DEMO_DATA_NOTICE = (
    "DATASET NOTICE: Model evaluation is based on the MIMIC-IV-ED Demo v2.2 dataset (test split N=40). "
    "Sample size limitations apply. Results should be interpreted as proof-of-concept research metrics."
)

