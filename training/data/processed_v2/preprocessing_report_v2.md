# MediAgent Phase A — Processed Dataset Documentation (v2)

- **Raw Source:** `C:\Users\Pintoo Kumar\OneDrive\Desktop\Projects\mediagent\mimic-iv-ed-demo-2.2\mediagent-taining\ed`
- **Total Encounters:** 222 (207 labeled, 15 unassigned ESI quarantined)
- **Unique Patients (Supervised):** 56
- **ESI Distribution (1–5):**
  - ESI 1: 18
  - ESI 2: 97
  - ESI 3: 90
  - ESI 4: 2
  - ESI 5: 0
- **Binary Target:** Class 1 (ESI 1–2) = 115 | Class 0 (ESI 3–5) = 92
- **Patient-Level Split (`random_state=42`):**
  - Dev (80%): 167 encounters, 46 unique patients
  - Hold-Out Test (20%): 40 encounters, 10 unique patients
  - Patient Overlap: **0**
- **Anomalies Sanitized:** 2 physiological/pain anomalies logged and converted to `NaN` for inside-CV median imputation.
