"""
MIMIC-IV-ED Demo Dataset Inspection Script
Part of MediAgent Research Project
Location: training/scripts/inspect_mimic_dataset.py
"""

import os
import glob
import json
import gzip
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

def find_dataset_files(base_dir="dataset"):
    patterns = [
        os.path.join(base_dir, "**", "*.csv"),
        os.path.join(base_dir, "**", "*.csv.gz")
    ]
    files = []
    for p in patterns:
        files.extend(glob.glob(p, recursive=True))
    files = sorted(list(set(files)))
    return files

def inspect_single_file(file_path):
    print(f"\n{'='*70}\nInspecting: {file_path}\n{'='*70}")
    # Read file
    if file_path.endswith(".gz"):
        df = pd.read_csv(file_path, compression="gzip")
    else:
        df = pd.read_csv(file_path)
    
    rows, cols = df.shape
    file_size_kb = os.path.getsize(file_path) / 1024.0
    
    print(f"File size: {file_size_kb:.2f} KB")
    print(f"Dimensions: {rows} rows, {cols} columns")
    print("\n--- Column Info & Data Types ---")
    dtypes_df = pd.DataFrame({
        "Column": df.columns,
        "Dtype": [str(t) for t in df.dtypes],
        "Non-Null Count": df.notnull().sum().values,
        "Null Count": df.isnull().sum().values,
        "Null %": (df.isnull().sum().values / rows * 100).round(2),
        "Unique Values": [df[c].nunique(dropna=True) for c in df.columns]
    })
    print(dtypes_df.to_string(index=False))
    
    duplicates = df.duplicated().sum()
    print(f"\nDuplicate rows: {duplicates} ({(duplicates/rows*100):.2f}%)")
    
    print("\n--- First 5 Records ---")
    print(df.head().to_string())
    
    summary = {
        "file_name": os.path.basename(file_path),
        "file_path": file_path,
        "file_size_kb": round(file_size_kb, 2),
        "rows": int(rows),
        "columns": int(cols),
        "duplicates": int(duplicates),
        "column_details": dtypes_df.to_dict(orient="records"),
        "head": df.head(5).to_dict(orient="records")
    }
    return df, summary

def main():
    base_dir = "dataset"
    if not os.path.exists(base_dir):
        # Fallback to mimic-iv-ed-demo-2.2
        base_dir = os.path.join("mimic-iv-ed-demo-2.2", "mediagent-taining")
    
    print(f"Base dataset directory: {base_dir}")
    files = find_dataset_files(base_dir)
    print(f"Found {len(files)} dataset files:")
    for f in files:
        print(f" - {f}")
        
    all_summaries = {}
    dfs = {}
    
    for f in files:
        fname = os.path.basename(f)
        df, summary = inspect_single_file(f)
        dfs[fname] = df
        all_summaries[fname] = summary
        
    # Specific deep-dive on triage.csv.gz
    triage_fname = [k for k in dfs.keys() if "triage" in k.lower()]
    if triage_fname:
        t_key = triage_fname[0]
        triage_df = dfs[t_key]
        print(f"\n{'='*70}\nDEEP DIVE: TRIAGE DATASET ({t_key})\n{'='*70}")
        print("\nSummary Statistics of Numeric Columns in Triage:")
        numeric_cols = triage_df.select_dtypes(include=[np.number]).columns.tolist()
        print(triage_df[numeric_cols].describe().T.to_string())
        
        # Acuity analysis
        if "acuity" in triage_df.columns:
            print("\n--- Triage Acuity Distribution ---")
            acuity_counts = triage_df["acuity"].value_counts(dropna=False).sort_index()
            acuity_pct = (triage_df["acuity"].value_counts(normalize=True, dropna=False).sort_index() * 100).round(2)
            acuity_dist = pd.DataFrame({
                "Count": acuity_counts,
                "Percentage (%)": acuity_pct
            })
            print(acuity_dist.to_string())
            
            # Create Acuity Chart
            reports_dir = os.path.join("training", "reports")
            os.makedirs(reports_dir, exist_ok=True)
            chart_path = os.path.join(reports_dir, "triage_acuity_distribution.png")
            
            plt.figure(figsize=(9, 5.5), dpi=300)
            sns.set_theme(style="whitegrid", palette="muted")
            
            # Palette representing clinical urgency: Red (1), Orange (2), Yellow/Amber (3), Green (4), Blue (5)
            urgency_colors = {
                1: "#d32f2f", # Resuscitation - Red
                2: "#f57c00", # Emergent - Dark Orange
                3: "#fbc02d", # Urgent - Amber
                4: "#388e3c", # Less Urgent - Green
                5: "#1976d2", # Non-urgent - Blue
                np.nan: "#9e9e9e"
            }
            
            counts = triage_df["acuity"].value_counts(dropna=False).sort_index()
            labels = []
            colors = []
            for k in counts.index:
                if pd.isna(k):
                    labels.append("Missing / Unassigned")
                    colors.append("#9e9e9e")
                else:
                    esi_level = int(k)
                    esi_names = {
                        1: "ESI 1 (Resuscitation)",
                        2: "ESI 2 (Emergent)",
                        3: "ESI 3 (Urgent)",
                        4: "ESI 4 (Less Urgent)",
                        5: "ESI 5 (Non-urgent)"
                    }
                    labels.append(esi_names.get(esi_level, f"ESI {esi_level}"))
                    colors.append(urgency_colors.get(esi_level, "#607d8b"))
            
            bars = plt.bar(labels, counts.values, color=colors, edgecolor="#2c3e50", linewidth=1.2, width=0.55)
            plt.title("MIMIC-IV-ED Demo: Triage Acuity (ESI Level) Distribution", fontsize=14, fontweight='bold', pad=15)
            plt.xlabel("Emergency Severity Index (ESI) Acuity Level", fontsize=11, fontweight='semibold')
            plt.ylabel("Encounter Count", fontsize=11, fontweight='semibold')
            plt.xticks(rotation=15, ha='right', fontsize=10)
            
            # Annotate bars
            total_n = len(triage_df)
            for bar in bars:
                height = bar.get_height()
                pct = (height / total_n) * 100
                plt.text(
                    bar.get_x() + bar.get_width()/2.,
                    height + max(1, total_n * 0.015),
                    f"{int(height)}\n({pct:.1f}%)",
                    ha='center', va='bottom', fontsize=9, fontweight='bold'
                )
            
            plt.ylim(0, max(counts.values) * 1.22)
            plt.tight_layout()
            plt.savefig(chart_path)
            plt.close()
            print(f"\nSaved Acuity Distribution Chart to: {chart_path}")
            
            # Multi-panel clinical vital signs & pain distribution chart
            clinical_chart_path = os.path.join(reports_dir, "triage_clinical_features_distribution.png")
            fig, axes = plt.subplots(2, 3, figsize=(14, 8), dpi=300)
            fig.suptitle("MIMIC-IV-ED Demo: Triage Clinical Features & Vital Signs", fontsize=14, fontweight='bold')
            
            vitals_to_plot = [
                ("temperature", "Temperature (°F)", "#e74c3c", (94, 105)),
                ("heartrate", "Heart Rate (bpm)", "#e67e22", (40, 180)),
                ("resprate", "Respiratory Rate (bpm)", "#9b59b6", (8, 40)),
                ("o2sat", "O2 Saturation (%)", "#2980b9", (75, 100)),
                ("sbp", "Systolic BP (mmHg)", "#27ae60", (70, 220)),
                ("pain", "Pain Score (0-10)", "#d35400", None)
            ]
            
            for idx, (col, title, color, val_range) in enumerate(vitals_to_plot):
                ax = axes[idx // 3, idx % 3]
                if col in triage_df.columns:
                    # Parse pain score if string/mixed
                    s = triage_df[col].copy()
                    if col == "pain":
                        s = pd.to_numeric(s.astype(str).str.extract(r'(\d+)')[0], errors='coerce')
                    else:
                        s = pd.to_numeric(s, errors='coerce')
                    
                    clean_s = s.dropna()
                    if val_range:
                        clean_s = clean_s[(clean_s >= val_range[0]) & (clean_s <= val_range[1])]
                    
                    if len(clean_s) > 0:
                        ax.hist(clean_s, bins=15, color=color, edgecolor='black', alpha=0.75)
                        mean_val = clean_s.mean()
                        median_val = clean_s.median()
                        ax.axvline(mean_val, color='blue', linestyle='--', linewidth=1.5, label=f"Mean: {mean_val:.1f}")
                        ax.axvline(median_val, color='red', linestyle=':', linewidth=1.5, label=f"Med: {median_val:.1f}")
                        ax.legend(fontsize=8)
                    ax.set_title(f"{title} (N={len(clean_s)}, Miss={s.isnull().sum()})", fontsize=10, fontweight='bold')
                    ax.set_xlabel(title, fontsize=9)
                    ax.set_ylabel("Count", fontsize=9)
                else:
                    ax.text(0.5, 0.5, f"{col} Not Found", ha='center', va='center')
                    
            plt.tight_layout()
            plt.savefig(clinical_chart_path)
            plt.close()
            print(f"Saved Clinical Features Chart to: {clinical_chart_path}")
            
        # Chief complaint inspection
        if "chiefcomplaint" in triage_df.columns:
            print("\n--- Chief Complaint Inspection in Triage ---")
            cc = triage_df["chiefcomplaint"].dropna()
            print(f"Total non-null complaints: {len(cc)} / {len(triage_df)}")
            print(f"Unique complaints: {cc.nunique()}")
            print("\nTop 15 Most Frequent Chief Complaints:")
            print(cc.value_counts().head(15).to_string())

    # Patient & Encounter Linking Analysis
    print(f"\n{'='*70}\nPATIENT & ENCOUNTER IDENTIFIER LINKAGE\n{'='*70}")
    edstays_fname = [k for k in dfs.keys() if "edstays" in k.lower()]
    if edstays_fname and triage_fname:
        ed_df = dfs[edstays_fname[0]]
        tr_df = dfs[triage_fname[0]]
        print(f"ED Stays shape: {ed_df.shape}")
        print(f"Triage shape: {tr_df.shape}")
        
        unique_pts_ed = ed_df["subject_id"].nunique()
        unique_stays_ed = ed_df["stay_id"].nunique()
        unique_pts_tr = tr_df["subject_id"].nunique()
        unique_stays_tr = tr_df["stay_id"].nunique()
        
        print(f"edstays: {unique_pts_ed} unique subjects, {unique_stays_ed} unique stay_ids")
        print(f"triage:  {unique_pts_tr} unique subjects, {unique_stays_tr} unique stay_ids")
        
        overlap_stays = len(set(ed_df["stay_id"]).intersection(set(tr_df["stay_id"])))
        print(f"Overlap stay_ids between edstays and triage: {overlap_stays}")
        
        # Check repeated stays per patient
        stays_per_pt = ed_df.groupby("subject_id")["stay_id"].count()
        print(f"Patients with multiple ED stays: {(stays_per_pt > 1).sum()} / {len(stays_per_pt)}")
        if (stays_per_pt > 1).sum() > 0:
            print(f"Max stays for a single patient: {stays_per_pt.max()}")
            print("CRITICAL: Patient-level splitting is required to prevent data leakage across multiple visits.")
            
    # Save structured summary to json for report generation
    summary_out_path = os.path.join("training", "reports", "inspection_summary.json")
    # Clean numpy types for JSON serialization
    def clean_obj(obj):
        if isinstance(obj, (np.integer, np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64, np.float32)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: clean_obj(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [clean_obj(v) for v in obj]
        return obj

    with open(summary_out_path, "w") as f:
        json.dump(clean_obj(all_summaries), f, indent=2)
    print(f"\nWrote full machine-readable inspection summary to: {summary_out_path}")

if __name__ == "__main__":
    main()
