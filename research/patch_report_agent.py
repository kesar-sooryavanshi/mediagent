from pathlib import Path

path = Path("backend/app/agents/report_agent.py")
text = path.read_text(encoding="utf-8")

lines = text.splitlines(keepends=True)
start_line = None
end_line = None

for i, l in enumerate(lines):
    if "missing_vitals_count = len(safety_output.get(\"missing_clinical_info\"" in l:
        start_line = i
    if start_line is not None and "else:" in l and "PARTIAL" in lines[i+1]:
        end_line = i + 2
        break

if start_line is not None and end_line is not None:
    new_block = [
        "        raw_age = case_data.get(\"patient_age\") or case_data.get(\"age\")\n",
        "        raw_gender = case_data.get(\"patient_gender\") or case_data.get(\"sex\")\n",
        "        has_age = bool(raw_age) and str(raw_age).strip().lower() not in [\"not recorded\", \"n/a\", \"none\", \"unknown\", \"\"]\n",
        "        has_gender = bool(raw_gender) and str(raw_gender).strip().lower() not in [\"not recorded\", \"n/a\", \"none\", \"unknown\", \"\"]\n",
        "        missing_vitals_count = len(safety_output.get(\"missing_clinical_info\", []))\n",
        "        if not vitals or missing_vitals_count >= 3:\n",
        "            completeness = \"INCOMPLETE - Critical Vital Signs Missing\"\n",
        "        elif not has_age or not has_gender or len(intake_output.get(\"missing_facts\", [])) > 0 or missing_vitals_count > 0:\n",
        "            omissions = []\n",
        "            if not has_age:\n",
        "                omissions.append(\"Age not provided\")\n",
        "            if not has_gender:\n",
        "                omissions.append(\"Gender not provided\")\n",
        "            if missing_vitals_count > 0:\n",
        "                omissions.append(\"Vital signs incomplete\")\n",
        "            if intake_output.get(\"missing_facts\"):\n",
        "                omissions.append(\"Intake facts omitted\")\n",
        "            completeness = f\"PARTIAL - {', '.join(omissions)}\" if omissions else \"PARTIAL - Clinical Parameters Omitted\"\n",
        "        else:\n",
        "            completeness = \"COMPLETE\"\n"
    ]
    lines[start_line:end_line] = new_block
    path.write_text("".join(lines), encoding="utf-8")
    print(f"[OK] Patched report_agent.py from line {start_line} to {end_line}")
else:
    print(f"Could not find target lines: start_line={start_line}, end_line={end_line}")

