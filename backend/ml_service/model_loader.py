"""
Model Loader for MediAgent Standalone ML Prediction Service
Location: backend/ml_service/model_loader.py
"""

import os
import json
import joblib
from typing import Dict, Any, List, Optional


class ModelLoader:
    """
    Manages loading, verification, and caching of the trained XGBoost model bundle
    and training metadata.
    """
    _instance = None

    def __init__(self, models_dir: Optional[str] = None):
        if models_dir is None:
            # Resolve relative to project root
            base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
            models_dir = os.path.join(base_dir, "training", "models")

        self.models_dir = models_dir
        self.model_bundle_path = os.path.join(models_dir, "selected_model.joblib")
        self.metadata_path = os.path.join(models_dir, "model_metadata.json")

        self.model = None
        self.scaler = None
        self.feature_order: List[str] = []
        self.metadata: Dict[str, Any] = {}
        self.imputation_medians: Dict[str, float] = {}
        self.is_loaded = False
        self.load_error: Optional[str] = None

        self.load()

    def load(self):
        """Loads and validates model bundle and metadata."""
        try:
            if not os.path.exists(self.model_bundle_path):
                raise FileNotFoundError(f"Model bundle not found at {self.model_bundle_path}")

            if not os.path.exists(self.metadata_path):
                raise FileNotFoundError(f"Metadata not found at {self.metadata_path}")

            # Load Metadata
            with open(self.metadata_path, "r", encoding="utf-8") as f:
                self.metadata = json.load(f)

            self.imputation_medians = self.metadata.get("imputation_training_medians", {})

            # Load Model Bundle
            bundle = joblib.load(self.model_bundle_path)
            self.model = bundle.get("model")
            self.scaler = bundle.get("scaler")
            self.feature_order = bundle.get("feature_order", [])

            # Verification assertions
            if self.model is None:
                raise ValueError("Model object inside joblib bundle is None!")

            if not hasattr(self.model, "predict"):
                raise AttributeError("Loaded model object lacks 'predict' method!")

            if not hasattr(self.model, "predict_proba"):
                raise AttributeError("Loaded model object lacks 'predict_proba' method!")

            if len(self.feature_order) != 30:
                raise ValueError(f"Expected 30 features in feature order, found {len(self.feature_order)}")

            self.is_loaded = True
            self.load_error = None
            print(f"[ModelLoader] Successfully loaded {self.metadata.get('selected_candidate_model')} "
                  f"with {len(self.feature_order)} features from {self.model_bundle_path}")

        except Exception as e:
            self.is_loaded = False
            self.load_error = str(e)
            print(f"[ModelLoader] Error loading model: {e}")

    def get_info(self) -> Dict[str, Any]:
        """Returns structured metadata for GET /model-info."""
        return {
            "model_name": self.metadata.get("selected_candidate_model", "XGBoost"),
            "model_version": "1.0.0-mimic-demo",
            "training_date_utc": self.metadata.get("training_date_utc", "Unknown"),
            "dataset": self.metadata.get("dataset", "MIMIC-IV-ED Demo v2.2"),
            "target_definition": {
                "1": "High Acuity (ESI 1-2)",
                "0": "Standard Acuity (ESI 3-4)"
            },
            "expected_feature_count": len(self.feature_order),
            "exact_feature_order": self.feature_order,
            "imputation_training_medians": self.imputation_medians,
            "clinical_safety_notice": "High-acuity sensitivity prioritized over accuracy to reduce under-triage in emergency triage.",
            "research_only_disclaimer": "Experimental academic prototype only. Not approved for clinical diagnostics or patient triage."
        }


# Global singleton instance
model_loader = ModelLoader()
