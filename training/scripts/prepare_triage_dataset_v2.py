"""
MediAgent - Phase A: Improved Data Preprocessing & Feature Engineering Pipeline (v2)
Script Location: training/scripts/prepare_triage_dataset_v2.py

Key improvements over v1:
- Configurable --raw-dir defaulting to the actual on-disk MIMIC-IV-ED Demo v2.2 directory.
- Zero-leakage design: leaves continuous NaNs un-imputed in dev.csv / test.csv so
  SimpleImputer(strategy="median") is fitted strictly inside each CV fold Pipeline.
- Preserves chiefcomplaint_clean for inside-CV TF-IDF feature extraction.
- Adds derived physiological risk features (modified_shock_index, spo2_deficit, vital_missing_count).
- Supports ESI 1-5 (including ESI 5 when present) and binary High-Acuity target (ESI 1-2 vs 3-5).
- Uses patient-level StratifiedGroupKFold (80% Dev / 20% Untouched Test) with zero subject_id overlap.
- Saves all outputs to training/data/processed_v2/ without modifying v1 files.
"""

import os
import re
import json
import argparse
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any
from sklearn.model_selection import StratifiedGroupKFold

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_RAW_DIR = os.path.join(BASE_DIR, "mimic-iv-ed-demo-2.2", "mediagent-taining", "ed")
PROCESSED_V2_DIR = os.path.join(BASE_DIR, "training", "data", "processed_v2")


def load_raw_tables(raw_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load pre-triage tables only (triage.csv.gz and edstays.csv.gz)."""
    triage_path = os.path.join(raw_dir, "triage.csv.gz")
    edstays_path = os.path.join(raw_dir, "edstays.csv.gz")
    for p in (triage_path, edstays_path):
        if not os.path.exists(p):
            raise FileNotFoundError(f"Required raw dataset file not found: {p}")
    triage_df = pd.read_csv(triage_path, compression="gzip")
    edstays_df = pd.read_csv(edstays_path, compression="gzip")
    return triage_df, edstays_df


def clean_vital_signs(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    """Sanitize physiological vitals and record missingness indicators without imputing."""
    anomalies: List[Dict[str, Any]] = []
    cleaned = df.copy()

    vital_cols = ["temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp"]
    for col in vital_cols:
        cleaned[f"{col}_na"] = cleaned[col].isnull().astype(int)

    # Temperature: values < 50.0 are Celsius -> convert to Fahrenheit
    celsius_mask = cleaned["temperature"] < 50.0
    for idx, row in cleaned[celsius_mask].iterrows():
        c_val = float(row["temperature"])
        f_val = round((c_val * 9.0 / 5.0) + 32.0, 2)
        anomalies.append({
            "stay_id": int(row["stay_id"]),
            "feature": "temperature",
            "raw_value": c_val,
            "action": "Converted Celsius to Fahrenheit",
            "cleaned_value": f_val,
        })
        cleaned.loc[idx, "temperature"] = f_val

    temp_extreme = (cleaned["temperature"] < 85.0) | (cleaned["temperature"] > 110.0)
    for idx, row in cleaned[temp_extreme].iterrows():
        anomalies.append({
            "stay_id": int(row["stay_id"]),
            "feature": "temperature",
            "raw_value": float(row["temperature"]),
            "action": "Set to NaN (out of physiological bounds)",
            "cleaned_value": None,
        })
        cleaned.loc[idx, "temperature"] = np.nan
        cleaned.loc[idx, "temperature_na"] = 1

    # Blood pressure bounds & inversion check
    for idx, row in cleaned.iterrows():
        sbp, dbp = row["sbp"], row["dbp"]
        if pd.notnull(dbp) and (dbp > 180.0 or dbp < 25.0):
            anomalies.append({
                "stay_id": int(row["stay_id"]),
                "feature": "dbp",
                "raw_value": float(dbp),
                "action": "Set to NaN (impossible DBP)",
                "cleaned_value": None,
            })
            cleaned.loc[idx, "dbp"] = np.nan
            cleaned.loc[idx, "dbp_na"] = 1

        if pd.notnull(sbp) and (sbp > 280.0 or sbp < 40.0):
            anomalies.append({
                "stay_id": int(row["stay_id"]),
                "feature": "sbp",
                "raw_value": float(sbp),
                "action": "Set to NaN (impossible SBP)",
                "cleaned_value": None,
            })
            cleaned.loc[idx, "sbp"] = np.nan
            cleaned.loc[idx, "sbp_na"] = 1

        curr_sbp, curr_dbp = cleaned.loc[idx, "sbp"], cleaned.loc[idx, "dbp"]
        if pd.notnull(curr_sbp) and pd.notnull(curr_dbp) and curr_sbp <= curr_dbp:
            anomalies.append({
                "stay_id": int(row["stay_id"]),
                "feature": "dbp",
                "raw_value": f"SBP={curr_sbp}, DBP={curr_dbp}",
                "action": "Set DBP to NaN (SBP <= DBP)",
                "cleaned_value": None,
            })
            cleaned.loc[idx, "dbp"] = np.nan
            cleaned.loc[idx, "dbp_na"] = 1

    # HR, RR, SpO2 bounds
    bounds = {
        "heartrate": (25.0, 250.0),
        "resprate": (4.0, 60.0),
        "o2sat": (50.0, 100.0),
    }
    for col, (lo, hi) in bounds.items():
        mask = (cleaned[col] < lo) | (cleaned[col] > hi)
        for idx, row in cleaned[mask].iterrows():
            anomalies.append({
                "stay_id": int(row["stay_id"]),
                "feature": col,
                "raw_value": float(row[col]),
                "action": f"Set to NaN (outside {lo}-{hi})",
                "cleaned_value": None,
            })
            cleaned.loc[idx, col] = np.nan
            cleaned.loc[idx, f"{col}_na"] = 1

    return cleaned, anomalies


def clean_pain_score(df: pd.DataFrame) -> pd.DataFrame:
    """Parse numeric 0-10 pain score and preserve unable-to-assess flag."""
    cleaned = df.copy()
    cleaned["pain_numeric"] = np.nan
    cleaned["pain_na"] = 0
    cleaned["pain_unable_to_assess"] = 0

    unable_tokens = {"unable", "ua", "u/a", "critical", "ett", "sedated", "intubated", "nonverbal", "n/a", "na"}
    for idx, row in cleaned.iterrows():
        raw = row["pain"]
        if pd.isnull(raw):
            cleaned.loc[idx, "pain_na"] = 1
            continue
        s = str(raw).strip().lower()
        if s in unable_tokens:
            cleaned.loc[idx, "pain_na"] = 1
            cleaned.loc[idx, "pain_unable_to_assess"] = 1
        elif s == "o":
            cleaned.loc[idx, "pain_numeric"] = 0.0
        else:
            nums = re.findall(r"\d+\.?\d*", s)
            if nums:
                val = min(10.0, max(0.0, float(nums[0])))
                cleaned.loc[idx, "pain_numeric"] = val
            else:
                cleaned.loc[idx, "pain_na"] = 1
    return cleaned


def engineer_features(triage_df: pd.DataFrame, edstays_df: pd.DataFrame) -> pd.DataFrame:
    """Engineer pre-triage clinical, derived physiological, and chief-complaint features."""
    ed_sub = edstays_df[["stay_id", "gender", "arrival_transport", "race"]].copy()
    df = pd.merge(triage_df, ed_sub, on="stay_id", how="left")

    df["gender_male"] = (df["gender"] == "M").astype(int)
    df["arrival_ambulance"] = (df["arrival_transport"].fillna("").str.upper() == "AMBULANCE").astype(int)

    # Derived physiological features (kept NaN when inputs are NaN -> imputed inside CV)
    sbp_safe = df["sbp"].where(df["sbp"] > 1.0, np.nan)
    df["shock_index"] = (df["heartrate"] / sbp_safe).round(3)
    df["pulse_pressure"] = (df["sbp"] - df["dbp"]).round(2)
    df["mean_arterial_pressure"] = (df["dbp"] + (df["sbp"] - df["dbp"]) / 3.0).round(2)
    df["modified_shock_index"] = (df["heartrate"] / df["mean_arterial_pressure"].where(df["mean_arterial_pressure"] > 1.0, np.nan)).round(3)
    df["spo2_deficit"] = (95.0 - df["o2sat"]).clip(lower=0.0).round(2)
    df["shock_index_elevated"] = (df["shock_index"] > 0.9).fillna(False).astype(int)

    na_cols = ["temperature_na", "heartrate_na", "resprate_na", "o2sat_na", "sbp_na", "dbp_na", "pain_na"]
    df["vital_missing_count"] = df[na_cols].sum(axis=1)

    raw_cc = df["chiefcomplaint"].fillna("").astype(str).str.lower()
    df["chiefcomplaint_clean"] = raw_cc.str.replace(r"[^a-z0-9\s/]+", " ", regex=True).str.replace(r"\s+", " ", regex=True).str.strip()

    cc_patterns = {
        "cc_chest_pain": ["chest pain", "cp", "pressure", "angina", "cardiac"],
        "cc_shortness_of_breath": ["dyspnea", "sob", "shortness of breath", "breath", "hypoxia", "wheezing"],
        "cc_abdominal_pain": ["abd", "abdominal", "epigastric", "stomach", "flank", "n/v", "vomiting", "nausea"],
        "cc_altered_mental": ["altered", "confusion", "unresponsive", "lethargic", "ams", "hallucination", "psych"],
        "cc_neurological": ["facial droop", "stroke", "numbness", "weakness", "headache", "dizziness", "seizure"],
        "cc_trauma": ["trauma", "fall", "mvc", "accident", "mva", "fracture", "injury", "sw", "stab", "laceration"],
        "cc_fever_infection": ["fever", "chills", "cough", "infection", "septic", "uti", "cellulitis"],
        "cc_cardiac_arrest_or_syncope": ["arrest", "syncope", "pass out", "collapse", "hypotension"],
        "cc_hemorrhage": ["bleed", "hemorrhage", "brbpr", "hematemesis", "melena", "gi bleed"],
    }
    for col, terms in cc_patterns.items():
        df[col] = raw_cc.apply(lambda x, t=terms: int(any(w in x for w in t)))

    return df


def main():
    parser = argparse.ArgumentParser(description="Prepare MediAgent v2 triage dataset.")
    parser.add_argument("--raw-dir", default=DEFAULT_RAW_DIR, help="Path to raw MIMIC-IV-ED ed/ directory.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for patient-level split.")
    args = parser.parse_args()

    os.makedirs(PROCESSED_V2_DIR, exist_ok=True)
    triage_df, edstays_df = load_raw_tables(args.raw_dir)
    triage_df, anomalies = clean_vital_signs(triage_df)
    triage_df = clean_pain_score(triage_df)
    full_df = engineer_features(triage_df, edstays_df)

    full_df["esi_acuity"] = full_df["acuity"]
    labeled_mask = full_df["esi_acuity"].notnull()
    supervised_df = full_df[labeled_mask].copy().reset_index(drop=True)
    missing_df = full_df[~labeled_mask].copy().reset_index(drop=True)

    # Binary target: ESI 1-2 = High Acuity (1), ESI 3-5 = Standard/Low Acuity (0)
    supervised_df["target"] = supervised_df["esi_acuity"].isin([1.0, 2.0]).astype(int)

    # Patient-level 80/20 split using StratifiedGroupKFold on subject_id
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=args.seed)
    dev_idx, test_idx = next(sgkf.split(supervised_df, supervised_df["target"], supervised_df["subject_id"]))
    dev_df = supervised_df.iloc[dev_idx].copy().reset_index(drop=True)
    test_df = supervised_df.iloc[test_idx].copy().reset_index(drop=True)

    overlap = set(dev_df["subject_id"]).intersection(set(test_df["subject_id"]))
    assert len(overlap) == 0, f"Patient overlap detected: {overlap}"

    numeric_features = [
        "temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp", "pain_numeric",
        "shock_index", "pulse_pressure", "mean_arterial_pressure", "modified_shock_index", "spo2_deficit",
        "shock_index_elevated", "vital_missing_count",
        "temperature_na", "heartrate_na", "resprate_na", "o2sat_na", "sbp_na", "dbp_na", "pain_na", "pain_unable_to_assess",
        "gender_male", "arrival_ambulance",
        "cc_chest_pain", "cc_shortness_of_breath", "cc_abdominal_pain", "cc_altered_mental",
        "cc_neurological", "cc_trauma", "cc_fever_infection", "cc_cardiac_arrest_or_syncope", "cc_hemorrhage",
    ]
    text_feature = "chiefcomplaint_clean"

    dev_df.to_csv(os.path.join(PROCESSED_V2_DIR, "dev.csv"), index=False)
    test_df.to_csv(os.path.join(PROCESSED_V2_DIR, "test.csv"), index=False)
    missing_df.to_csv(os.path.join(PROCESSED_V2_DIR, "missing_acuity_records.csv"), index=False)

    esi_dist = {str(float(k)): int((supervised_df["esi_acuity"] == k).sum()) for k in [1.0, 2.0, 3.0, 4.0, 5.0]}
    target_summary = {
        "raw_dir": args.raw_dir,
        "total_encounters": int(len(full_df)),
        "supervised_encounters": int(len(supervised_df)),
        "excluded_unassigned_encounters": int(len(missing_df)),
        "unique_patients_supervised": int(supervised_df["subject_id"].nunique()),
        "esi_class_distribution_1_to_5": esi_dist,
        "binary_target_distribution": {
            "0_standard_or_low_acuity_esi_3_5": int((supervised_df["target"] == 0).sum()),
            "1_high_acuity_esi_1_2": int((supervised_df["target"] == 1).sum()),
            "high_acuity_prevalence": round(float(supervised_df["target"].mean()), 4),
        },
    }
    split_summary = {
        "strategy": "StratifiedGroupKFold(n_splits=5) on subject_id (80% Dev / 20% Hold-Out Test)",
        "random_state": args.seed,
        "dev": {
            "encounters": int(len(dev_df)),
            "unique_patients": int(dev_df["subject_id"].nunique()),
            "class_0": int((dev_df["target"] == 0).sum()),
            "class_1": int((dev_df["target"] == 1).sum()),
        },
        "test": {
            "encounters": int(len(test_df)),
            "unique_patients": int(test_df["subject_id"].nunique()),
            "class_0": int((test_df["target"] == 0).sum()),
            "class_1": int((test_df["target"] == 1).sum()),
        },
        "patient_overlap": 0,
    }
    feature_manifest = {
        "numeric_features": numeric_features,
        "numeric_feature_count": len(numeric_features),
        "text_feature": text_feature,
        "imputation_policy": "Deferred to sklearn Pipeline inside each CV fold (zero leakage)",
    }

    with open(os.path.join(PROCESSED_V2_DIR, "target_summary_v2.json"), "w", encoding="utf-8") as f:
        json.dump(target_summary, f, indent=2)
    with open(os.path.join(PROCESSED_V2_DIR, "split_summary_v2.json"), "w", encoding="utf-8") as f:
        json.dump(split_summary, f, indent=2)
    with open(os.path.join(PROCESSED_V2_DIR, "feature_columns_v2.json"), "w", encoding="utf-8") as f:
        json.dump(feature_manifest, f, indent=2)

    report_md = f"""# MediAgent Phase A — Processed Dataset Documentation (v2)

- **Raw Source:** `{args.raw_dir}`
- **Total Encounters:** {target_summary['total_encounters']} ({target_summary['supervised_encounters']} labeled, {target_summary['excluded_unassigned_encounters']} unassigned ESI quarantined)
- **Unique Patients (Supervised):** {target_summary['unique_patients_supervised']}
- **ESI Distribution (1–5):**
  - ESI 1: {esi_dist['1.0']}
  - ESI 2: {esi_dist['2.0']}
  - ESI 3: {esi_dist['3.0']}
  - ESI 4: {esi_dist['4.0']}
  - ESI 5: {esi_dist['5.0']}
- **Binary Target:** Class 1 (ESI 1–2) = {target_summary['binary_target_distribution']['1_high_acuity_esi_1_2']} | Class 0 (ESI 3–5) = {target_summary['binary_target_distribution']['0_standard_or_low_acuity_esi_3_5']}
- **Patient-Level Split (`random_state={args.seed}`):**
  - Dev (80%): {split_summary['dev']['encounters']} encounters, {split_summary['dev']['unique_patients']} unique patients
  - Hold-Out Test (20%): {split_summary['test']['encounters']} encounters, {split_summary['test']['unique_patients']} unique patients
  - Patient Overlap: **0**
- **Anomalies Sanitized:** {len(anomalies)} physiological/pain anomalies logged and converted to `NaN` for inside-CV median imputation.
"""
    with open(os.path.join(PROCESSED_V2_DIR, "preprocessing_report_v2.md"), "w", encoding="utf-8") as f:
        f.write(report_md)

    print(f"Saved v2 dataset to {PROCESSED_V2_DIR}")
    print(f"ESI 1-5 counts: {esi_dist}")
    print(f"Dev: {split_summary['dev']} | Test: {split_summary['test']} | Overlap: 0")


if __name__ == "__main__":
    main()
