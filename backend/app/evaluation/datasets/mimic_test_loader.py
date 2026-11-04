"""
Phase 9 — MIMIC-IV-ED Demo Test Split Loader
============================================
Strictly loads the frozen test split (N=40) preserved from Phase 2/3.
Rules:
  - Read-only: Never retrains models or alters splits.
  - Preserves patient separation (subject_id grouping).
  - Supplies features and ground-truth targets (Class 1 High Acuity vs Class 0 Standard).
"""

import pandas as pd
from typing import Dict, Any, Tuple
from app.evaluation.config import MIMIC_TEST_CSV, FEATURE_COLUMNS_JSON


class MIMICTestDataLoader:
    def __init__(self):
        self.test_csv_path = MIMIC_TEST_CSV

    def load_test_split(self) -> pd.DataFrame:
        if not self.test_csv_path.exists():
            raise FileNotFoundError(f"MIMIC-IV-ED test split not found at: {self.test_csv_path}")
        return pd.read_csv(self.test_csv_path)

    def get_test_features_and_labels(self) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
        """
        Returns:
          - X_test: 30 numeric feature columns
          - y_test: Ground truth binary target (1 = High Acuity ESI 1-2, 0 = Standard ESI 3-4)
          - metadata_df: Patient subject_id, stay_id, ESI acuity, chief complaint
        """
        df = self.load_test_split()
        import json
        with open(FEATURE_COLUMNS_JSON, "r", encoding="utf-8") as f:
            feat_info = json.load(f)
        feature_cols = feat_info["all_feature_columns"]

        X_test = df[feature_cols].copy()
        y_test = df["target"].copy()
        metadata_cols = ["subject_id", "stay_id", "esi_acuity", "chiefcomplaint", "gender", "arrival_transport"]
        metadata_df = df[[c for c in metadata_cols if c in df.columns]].copy()

        return X_test, y_test, metadata_df

    def get_dataset_summary(self) -> Dict[str, Any]:
        df = self.load_test_split()
        return {
            "total_test_samples": len(df),
            "unique_patients": df["subject_id"].nunique() if "subject_id" in df.columns else len(df),
            "class_1_high_acuity_count": int((df["target"] == 1).sum()),
            "class_0_standard_acuity_count": int((df["target"] == 0).sum()),
            "dataset_origin": "MIMIC-IV-ED Demo v2.2 (PhysioNet)",
            "split_type": "Patient-partitioned frozen test split"
        }

