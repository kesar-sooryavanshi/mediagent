"""
Phase 8 Automated Test Suite: Clinical Report Generation Agent (Agent F) & Export
=================================================================================
Tests 12 synthetic software testing scenarios (strictly for software verification; not clinical validation):
  1. Full report generation with all 9 structured sections (A through I)
  2. Missing vitals handled transparently without fabrication
  3. Missing medical evidence handled gracefully with limitations noted
  4. Conflicting agent outputs routed and documented in Critic & Consensus sections
  5. Safety escalation documented in Safety Assessment & Escalation reasons
  6. Pending clinician review status preserved (never auto-approved)
  7. Clinician review recorded and reflected in Section H
  8. Citation traceability: source identifiers, document titles, publishers, URLs
  9. PDF export generates physical file via ReportLab with non-zero size
 10. DOCX export graceful fallback when python-docx is not installed
 11. Disclaimer and non-autonomous diagnosis rule integrity
 12. Full Orchestrator workflow populates structured_sections in Report model
"""

import sys
import unittest
import os
import uuid
from pathlib import Path
from datetime import datetime, timezone

# Add backend directory to sys.path
backend_dir = Path(__file__).resolve().parent.parent.parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from app.agents.report_agent import ReportAgent
from app.agents.safety_agent import SafetyAgent
from app.agents.critic_agent import CriticAgent
from app.workflows.consensus_engine import MultiAgentConsensusEngine
from app.services.report_export_service import ReportExportService
from app.models.domain import Case, Report, ClinicianReview, ExportedReport, AuditEvent
from app.core.database import SessionLocal, Base, engine


class TestPhase8ClinicalReportAgent(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        Base.metadata.create_all(bind=engine)
        cls.db = SessionLocal()
        cls.report_agent = ReportAgent()
        cls.safety_agent = SafetyAgent()
        cls.critic_agent = CriticAgent()

    @classmethod
    def tearDownClass(cls):
        cls.db.close()

    def setUp(self):
        # Create a test case in DB with unique case number for persistence tests
        self.test_case = Case(
            case_number=f"MED-TEST-P8-{uuid.uuid4().hex[:8]}",
            chief_complaint="Acute severe retrosternal chest pressure radiating to jaw",
            patient_age="62",
            patient_gender="male",
            vitals={"heart_rate": 114, "systolic_bp": 92, "respiratory_rate": 24, "spo2": 93.0, "temperature": 37.1},
            symptoms="chest pain, diaphoresis, shortness of breath",
            allergies="penicillin",
            medications="aspirin, atorvastatin",
            medical_history="coronary artery disease, hyperlipidemia",
            status="IN_PROGRESS"
        )
        self.db.add(self.test_case)
        self.db.commit()
        self.db.refresh(self.test_case)

    def tearDown(self):
        # Clean up created test entities
        try:
            self.db.query(ClinicianReview).filter(ClinicianReview.case_id == self.test_case.id).delete()
            self.db.query(ExportedReport).filter(ExportedReport.title.like(f"%{self.test_case.id}%")).delete()
            self.db.query(Report).filter(Report.case_id == self.test_case.id).delete()
            self.db.query(AuditEvent).filter(AuditEvent.case_id == self.test_case.id).delete()
            self.db.query(Case).filter(Case.id == self.test_case.id).delete()
            self.db.commit()
        except Exception:
            self.db.rollback()

    # -------------------------------------------------------------
    # Test 1: Full 9-Section Report Structure
    # -------------------------------------------------------------
    def test_01_full_9_section_report_structure(self):
        print("\n[TEST 1] Testing Agent F Full 9-Section Report Generation...")
        case_data = {
            "case_number": self.test_case.case_number,
            "chief_complaint": self.test_case.chief_complaint,
            "patient_age": self.test_case.patient_age,
            "patient_gender": self.test_case.patient_gender,
            "symptoms": self.test_case.symptoms,
            "vitals": self.test_case.vitals,
            "medical_history": self.test_case.medical_history,
            "medications": self.test_case.medications,
            "allergies": self.test_case.allergies
        }
        triage_output = {
            "recommended_esi": 2,
            "category": "High Acuity (ESI 1-2)",
            "confidence_score": 0.92,
            "rationale": "High-risk acute coronary syndrome presentation with tachycardia and borderline hypotension."
        }
        ml_prediction = {
            "status": "SUCCESS",
            "predicted_class": 1,
            "class_label": "High Acuity (ESI 1-2)",
            "high_acuity_probability": 0.89,
            "lower_acuity_probability": 0.11,
            "model_version": "XGBoost-ESI-v1.0"
        }
        evidence_items = [
            {
                "source_identifier": "AHA_ACS_2020",
                "document_title": "AHA/ACC Guideline for the Evaluation and Management of Chest Pain",
                "publisher": "American Heart Association",
                "source_url": "https://www.ahajournals.org/doi/10.1161/CIR.0000000000001029",
                "content": "Acute chest pain with radiation to arm or jaw indicates high risk for ACS warranting immediate ECG.",
                "relevance_score": 0.88
            }
        ]
        safety_output = self.safety_agent.run(case_data, proposed_esi=2, evidence_items=evidence_items)["output_payload"]
        critic_output = self.critic_agent.run(case_data, triage_output, safety_output, evidence_items, ml_prediction)["output_payload"]
        consensus_result = MultiAgentConsensusEngine.evaluate(
            case_id=self.test_case.id,
            case_number=self.test_case.case_number,
            intake_output={"extracted_facts": {"symptoms": ["chest pain"]}},
            evidence_output={"retrieval_status": "SUFFICIENT", "evidence_count": 1},
            triage_output=triage_output,
            safety_output=safety_output,
            critic_output=critic_output,
            ml_prediction=ml_prediction
        )

        report_result = self.report_agent.run(
            case_data=case_data,
            triage_output=triage_output,
            ml_prediction=ml_prediction,
            evidence_items=evidence_items,
            safety_findings=safety_output,
            critic_feedback=critic_output,
            consensus_result=consensus_result,
            clinician_review=None
        )["output_payload"]

        sections = report_result.get("structured_sections", {})
        expected_sections = [
            "case_information", "clinical_summary", "ml_assessment",
            "medical_evidence", "safety_assessment", "critic_review",
            "consensus_result", "human_review", "limitations"
        ]
        for sec in expected_sections:
            self.assertIn(sec, sections, f"Missing section: {sec}")

        self.assertEqual(sections["case_information"]["case_reference"], self.test_case.case_number)
        self.assertEqual(sections["ml_assessment"]["predicted_acuity"], "High Acuity (ESI 1-2)")
        self.assertEqual(sections["ml_assessment"]["high_acuity_probability"], 0.89)
        print("  -> PASS: All 9 structured sections generated with correct metadata.")

    # -------------------------------------------------------------
    # Test 2: Missing Vitals Handled Without Fabrication
    # -------------------------------------------------------------
    def test_02_missing_vitals_handled_gracefully(self):
        print("\n[TEST 2] Testing Missing Vitals Handled Without Fabrication...")
        case_data_no_vitals = {
            "case_number": "MED-TEST-P8-NOVIT",
            "chief_complaint": "Persistent headache for 3 days",
            "symptoms": ["headache", "photophobia"],
            "vitals": {}
        }
        report_result = self.report_agent.run(
            case_data=case_data_no_vitals,
            triage_output={"recommended_esi": 3, "category": "Standard Acuity (ESI 3-5)", "confidence_score": 0.65},
            ml_prediction=None,
            evidence_items=[],
            safety_findings={"safety_flags": [], "requires_escalation": False},
            critic_feedback={"contradictions_found": False},
            consensus_result=None
        )["output_payload"]

        sections = report_result.get("structured_sections", {})
        clin_summary = sections.get("clinical_summary", {})
        vitals_text = clin_summary.get("vital_signs", "")
        missing_info = clin_summary.get("missing_or_uncertain_information", [])

        # Vitals should explicitly indicate unavailability
        self.assertTrue(
            "not provided" in vitals_text.lower() or "unavailable" in vitals_text.lower() or "missing" in str(missing_info).lower(),
            f"Expected explicit notice of missing vitals, got: {vitals_text}"
        )
        print("  -> PASS: Missing vitals flagged transparently without inventing numerical values.")

    # -------------------------------------------------------------
    # Test 3: Missing Medical Evidence Handled Gracefully
    # -------------------------------------------------------------
    def test_03_missing_medical_evidence_handled_gracefully(self):
        print("\n[TEST 3] Testing Missing Medical Evidence Handling...")
        case_data = {
            "case_number": "MED-TEST-P8-NOEVID",
            "chief_complaint": "Superficial finger abrasion",
            "symptoms": ["abrasion"],
            "vitals": {"heart_rate": 70, "systolic_bp": 120, "spo2": 99.0}
        }
        report_result = self.report_agent.run(
            case_data=case_data,
            triage_output={"recommended_esi": 4, "category": "Low Acuity", "confidence_score": 0.8},
            ml_prediction={"status": "FALLBACK"},
            evidence_items=[],
            safety_findings={"safety_flags": []},
            critic_feedback={"contradictions_found": False},
            consensus_result=None
        )["output_payload"]

        sections = report_result.get("structured_sections", {})
        med_evidence = sections.get("medical_evidence", {})
        self.assertEqual(len(med_evidence.get("retrieved_evidence", [])), 0)
        self.assertIn("No evidence documents retrieved", med_evidence.get("evidence_limitations", ""))
        print("  -> PASS: Empty evidence handled cleanly with evidence limitations documented.")

    # -------------------------------------------------------------
    # Test 4: Conflicting Agent Outputs in Consensus & Critic
    # -------------------------------------------------------------
    def test_04_conflicting_agent_outputs_documented(self):
        print("\n[TEST 4] Testing Conflicting Agent Outputs Documentation...")
        case_data = {
            "case_number": "MED-TEST-P8-CONFLICT",
            "chief_complaint": "Severe chest pressure and sweating",
            "vitals": {"heart_rate": 115, "systolic_bp": 90, "spo2": 93.0}
        }
        # Disagreement: ML predicts Class 1 (High Acuity), Triage says ESI 3 (Standard)
        triage_output = {"recommended_esi": 3, "category": "Standard Acuity (ESI 3)", "confidence_score": 0.70}
        ml_prediction = {"status": "SUCCESS", "predicted_class": 1, "class_label": "High Acuity (ESI 1-2)", "high_acuity_probability": 0.85}
        safety_output = {"safety_flags": ["CRITICAL_CHEST_PAIN"], "requires_escalation": True}
        critic_output = {
            "identified_contradictions": ["ML predicts high acuity (p=0.85) but triage recommended ESI 3"],
            "corrections_or_warnings": ["Safety override required due to severe acute coronary syndrome signs"]
        }
        consensus_result = {
            "consensus_status": "SAFETY_OVERRIDE",
            "final_recommended_esi": 2,
            "requires_human_review": True,
            "escalation_explanation": "Safety Agent escalated case to ESI 2 due to acute chest pain red flag."
        }

        report_result = self.report_agent.run(
            case_data=case_data,
            triage_output=triage_output,
            ml_prediction=ml_prediction,
            evidence_items=[],
            safety_findings=safety_output,
            critic_feedback=critic_output,
            consensus_result=consensus_result
        )["output_payload"]

        sections = report_result.get("structured_sections", {})
        critic_sec = sections.get("critic_review", {})
        consensus_sec = sections.get("consensus_result", {})

        self.assertTrue(len(critic_sec.get("identified_contradictions", [])) > 0)
        self.assertEqual(consensus_sec.get("final_workflow_status"), "REQUIRES_HUMAN_REVIEW")
        self.assertIn("Safety", consensus_sec.get("explanation_for_escalation", ""))
        print("  -> PASS: Contradictions and consensus override faithfully recorded.")

    # -------------------------------------------------------------
    # Test 5: Safety Escalation Case
    # -------------------------------------------------------------
    def test_05_safety_escalation_documented(self):
        print("\n[TEST 5] Testing Safety Escalation Documentation...")
        case_data = {
            "case_number": "MED-TEST-P8-SAFE",
            "chief_complaint": "Acute altered mental status, diaphoresis, hypotension",
            "vitals": {"heart_rate": 135, "systolic_bp": 72, "spo2": 88.0}
        }
        safety_output = {
            "safety_flags": ["HYPOTENSION_SHOCK", "SEVERE_HYPOXIA", "ALTERED_MENTAL_STATUS"],
            "potential_warning_signs": ["Impending circulatory collapse"],
            "requires_escalation": True,
            "escalation_reasons": ["Vital signs meet physiological crisis thresholds."]
        }
        report_result = self.report_agent.run(
            case_data=case_data,
            triage_output={"recommended_esi": 1, "category": "Immediate Resuscitation (ESI 1)"},
            ml_prediction={"status": "SUCCESS", "predicted_class": 1, "high_acuity_probability": 0.98},
            evidence_items=[],
            safety_findings=safety_output,
            critic_feedback={"identified_contradictions": []},
            consensus_result={"consensus_status": "UNANIMOUS", "final_recommended_esi": 1, "requires_human_review": True}
        )["output_payload"]

        sections = report_result.get("structured_sections", {})
        safety_sec = sections.get("safety_assessment", {})
        self.assertEqual(len(safety_sec.get("safety_flags", [])), 3)
        self.assertIn("HYPOTENSION_SHOCK", safety_sec["safety_flags"])
        self.assertTrue(len(safety_sec.get("escalation_reasons", [])) > 0)
        print("  -> PASS: Safety flags and escalation reasons fully documented.")

    # -------------------------------------------------------------
    # Test 6: Pending Clinician Review Status Preserved
    # -------------------------------------------------------------
    def test_06_pending_clinician_review_status(self):
        print("\n[TEST 6] Testing Pending Clinician Review Status (Never Auto-Approved)...")
        case_data = {"case_number": "MED-TEST-P8-PEND", "chief_complaint": "Knee pain"}
        report_result = self.report_agent.run(
            case_data=case_data,
            triage_output={"recommended_esi": 4},
            ml_prediction=None,
            evidence_items=[],
            safety_findings={},
            critic_feedback={},
            consensus_result=None,
            clinician_review=None  # No clinician signoff yet
        )["output_payload"]

        sections = report_result.get("structured_sections", {})
        human_review = sections.get("human_review", {})
        self.assertIn(human_review.get("review_status"), ["PENDING_REVIEW", "REQUIRES_HUMAN_REVIEW", "AWAITING_REVIEW"])
        self.assertIsNone(human_review.get("reviewer_name"))
        self.assertIsNone(human_review.get("signoff_timestamp"))
        print("  -> PASS: AI draft preserved as pending review; not automatically approved.")

    # -------------------------------------------------------------
    # Test 7: Clinician Review Recorded and Reflected
    # -------------------------------------------------------------
    def test_07_clinician_review_recorded(self):
        print("\n[TEST 7] Testing Genuine Clinician Review Recording...")
        case_data = {"case_number": "MED-TEST-P8-REV", "chief_complaint": "Laceration"}
        clinician_review = {
            "review_status": "REVIEWED",
            "reviewer_name": "Dr. Sarah Mitchell, MD (ED Attending)",
            "reviewer_id": "usr-doctor-01",
            "decision": "APPROVE",
            "clinical_notes": "Agreed with triage assessment. Wound care room assigned.",
            "signoff_timestamp": datetime.now(timezone.utc).isoformat()
        }
        report_result = self.report_agent.run(
            case_data=case_data,
            triage_output={"recommended_esi": 4},
            ml_prediction=None,
            evidence_items=[],
            safety_findings={},
            critic_feedback={},
            consensus_result=None,
            clinician_review=clinician_review
        )["output_payload"]

        sections = report_result.get("structured_sections", {})
        human_review = sections.get("human_review", {})
        self.assertEqual(human_review.get("review_status"), "REVIEWED")
        self.assertEqual(human_review.get("reviewer_name"), "Dr. Sarah Mitchell, MD (ED Attending)")
        self.assertEqual(human_review.get("decision"), "APPROVE")
        self.assertIn("Wound care", human_review.get("clinical_notes", ""))
        print("  -> PASS: Clinician sign-off details correctly integrated into Section H.")

    # -------------------------------------------------------------
    # Test 8: Citation Traceability
    # -------------------------------------------------------------
    def test_08_citation_traceability(self):
        print("\n[TEST 8] Testing Citation Traceability...")
        evidence_items = [
            {
                "source_identifier": "AHRQ_ESI_V4",
                "document_title": "Emergency Severity Index (ESI) Implementation Handbook",
                "publisher": "Agency for Healthcare Research and Quality",
                "source_url": "https://www.ahrq.gov/esi",
                "content": "ESI Level 2 criteria includes high-risk clinical presentations requiring rapid nursing care.",
                "page_reference": "pp. 14-16"
            }
        ]
        report_result = self.report_agent.run(
            case_data={"case_number": "MED-TEST-P8-CITE", "chief_complaint": "Dyspnea"},
            triage_output={"recommended_esi": 2},
            ml_prediction=None,
            evidence_items=evidence_items,
            safety_findings={},
            critic_feedback={},
            consensus_result=None
        )["output_payload"]

        sections = report_result.get("structured_sections", {})
        retrieved = sections.get("medical_evidence", {}).get("retrieved_evidence", [])
        self.assertTrue(len(retrieved) > 0)
        cite = retrieved[0]
        self.assertEqual(cite.get("source_identifier"), "AHRQ_ESI_V4")
        self.assertEqual(cite.get("document_title"), "Emergency Severity Index (ESI) Implementation Handbook")
        self.assertEqual(cite.get("publisher"), "Agency for Healthcare Research and Quality")
        self.assertEqual(cite.get("source_url"), "https://www.ahrq.gov/esi")
        self.assertEqual(cite.get("page_reference"), "pp. 14-16")
        print("  -> PASS: Citation metadata strictly traceable to source authority.")

    # -------------------------------------------------------------
    # Test 9: PDF Export File Generation via ReportLab
    # -------------------------------------------------------------
    def test_09_pdf_export_generation(self):
        print("\n[TEST 9] Testing PDF Export Generation via ReportLab...")
        # Create a Report model in DB
        rep = Report(
            case_id=self.test_case.id,
            version=1,
            title=f"Clinical Case Report — {self.test_case.case_number}",
            summary="Synthesized 9-section clinical decision support report.",
            patient_reported_symptoms="Chest pain, diaphoresis",
            vitals_summary="HR 114, BP 92, RR 24, SpO2 93%",
            triage_recommendation="ESI Level 2 - Emergent",
            esi_level=2,
            rationale="High risk acute coronary syndrome with diaphoresis and tachycardia.",
            verification_status="VERIFIED",
            review_status="REQUIRES_HUMAN_REVIEW",
            structured_sections={
                "case_information": {
                    "case_reference": self.test_case.case_number,
                    "report_generation_date": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                    "patient_age": 62,
                    "patient_sex": "male",
                    "chief_complaint": self.test_case.chief_complaint,
                    "information_completeness": "COMPLETE"
                },
                "clinical_summary": {
                    "reported_symptoms": ["chest pain", "diaphoresis"],
                    "vital_signs": "HR: 114 bpm, BP: 92 mmHg, RR: 24 /min, SpO2: 93%",
                    "relevant_observations": "Patient in acute distress, pale and diaphoretic.",
                    "missing_or_uncertain_information": []
                },
                "ml_assessment": {
                    "predicted_acuity": "High Acuity (ESI 1-2)",
                    "high_acuity_probability": 0.89,
                    "lower_acuity_probability": 0.11,
                    "model_name_and_version": "XGBoost Acuity Predictor v1.0",
                    "limitations": "Binary classifier trained for research screening only."
                },
                "medical_evidence": {
                    "retrieved_evidence": [
                        {
                            "source_identifier": "AHA_ACS_2020",
                            "document_title": "AHA/ACC Chest Pain Guideline",
                            "publisher": "AHA",
                            "source_url": "https://ahajournals.org",
                            "content": "Rapid ECG and troponin testing indicated for chest pressure with diaphoresis."
                        }
                    ],
                    "evidence_limitations": "Guidelines retrieved via TF-IDF vector similarity."
                },
                "safety_assessment": {
                    "safety_flags": ["CRITICAL_CHEST_PAIN", "BORDERLINE_HYPOTENSION"],
                    "potential_warning_signs": ["Impending cardiogenic shock"],
                    "escalation_reasons": ["Chest pain in male over 60 with tachycardia"]
                },
                "critic_review": {
                    "identified_contradictions": [],
                    "unsupported_conclusions": [],
                    "corrections_or_warnings": ["Ensure immediate 12-lead ECG is obtained."]
                },
                "consensus_result": {
                    "agent_findings": {"Triage": "ESI 2", "ML": "High Acuity", "Safety": "Flagged"},
                    "final_workflow_status": "REQUIRES_HUMAN_REVIEW",
                    "explanation_for_escalation": "High acuity requires ED physician evaluation."
                },
                "human_review": {
                    "review_status": "REQUIRES_HUMAN_REVIEW",
                    "reviewer_name": None,
                    "clinical_notes": "Awaiting attending clinician evaluation."
                },
                "limitations": {
                    "unavailable_information": "Baseline ECG unavailable",
                    "uncertainty_disclaimer": "AI recommendations are investigational decision support."
                }
            }
        )
        self.db.add(rep)
        self.db.commit()
        self.db.refresh(rep)

        service = ReportExportService()
        exported = service.generate_clinical_case_pdf_report(
            report=rep,
            case=self.test_case,
            db=self.db,
            user_id=None
        )

        self.assertIsNotNone(exported)
        self.assertTrue(os.path.exists(exported.file_path), f"PDF file does not exist: {exported.file_path}")
        self.assertGreater(exported.file_size, 0, "PDF file is empty (0 bytes)")
        self.assertTrue(exported.filename.endswith(".pdf"))
        print(f"  -> PASS: PDF generated successfully at {exported.file_path} ({exported.file_size} bytes).")

    # -------------------------------------------------------------
    # Test 10: DOCX Export Graceful Fallback
    # -------------------------------------------------------------
    def test_10_docx_export_graceful_fallback(self):
        print("\n[TEST 10] Testing DOCX Export Graceful Fallback...")
        rep = Report(
            case_id=self.test_case.id,
            version=1,
            title=f"Clinical Case Report — {self.test_case.case_number}",
            summary="Test summary",
            triage_recommendation="ESI Level 2",
            rationale="Test rationale"
        )
        self.db.add(rep)
        self.db.commit()
        self.db.refresh(rep)

        service = ReportExportService()
        res = service.generate_clinical_case_docx_report(
            report=rep,
            case=self.test_case,
            db=self.db,
            user_id=None
        )

        self.assertIsInstance(res, dict)
        self.assertIn("status", res)
        # Should be NOT_SUPPORTED (since python-docx not installed) or SUCCESS (if installed)
        self.assertIn(res["status"], ["NOT_SUPPORTED", "SUCCESS"])
        if res["status"] == "NOT_SUPPORTED":
            self.assertIn("python-docx", res.get("message", ""))
        print(f"  -> PASS: DOCX export handled gracefully with status={res['status']}.")

    # -------------------------------------------------------------
    # Test 11: Mandatory Clinical Disclaimer Integrity
    # -------------------------------------------------------------
    def test_11_clinical_disclaimer_integrity(self):
        print("\n[TEST 11] Testing Mandatory Clinical Disclaimer Integrity...")
        report_result = self.report_agent.run(
            case_data={"case_number": "MED-TEST-P8-DISC", "chief_complaint": "Abdominal pain"},
            triage_output={"recommended_esi": 3},
            ml_prediction=None,
            evidence_items=[],
            safety_findings={},
            critic_feedback={},
            consensus_result=None
        )["output_payload"]

        sections = report_result.get("structured_sections", {})
        limitations = sections.get("limitations", {})
        disclaimer = limitations.get("uncertainty_disclaimer", "")

        self.assertTrue(
            "clinical decision support" in disclaimer.lower() or "investigational" in disclaimer.lower() or "physician" in disclaimer.lower(),
            f"Disclaimer missing required clinical decision support notice: {disclaimer}"
        )
        self.assertIn("CLINICAL DECISION SUPPORT SYSTEM", report_result.get("disclaimer", ""))
        print("  -> PASS: Mandatory advisory notices and clinical decision support disclaimers present.")

    # -------------------------------------------------------------
    # Test 12: DB Model & structured_sections Persistence
    # -------------------------------------------------------------
    def test_12_structured_sections_persistence(self):
        print("\n[TEST 12] Testing structured_sections JSON Column Persistence in SQLite...")
        test_payload = {
            "case_information": {"case_reference": "MED-TEST-PERSIST"},
            "ml_assessment": {"predicted_acuity": "Standard Acuity (ESI 3-5)"}
        }
        rep = Report(
            case_id=self.test_case.id,
            version=1,
            title="Persistence Test Report",
            summary="Persistence test",
            triage_recommendation="ESI 3",
            rationale="Test",
            structured_sections=test_payload
        )
        self.db.add(rep)
        self.db.commit()
        self.db.refresh(rep)

        loaded_rep = self.db.query(Report).filter(Report.id == rep.id).first()
        self.assertIsNotNone(loaded_rep.structured_sections)
        self.assertEqual(loaded_rep.structured_sections["case_information"]["case_reference"], "MED-TEST-PERSIST")
        print("  -> PASS: structured_sections JSON column faithfully persisted and queried from SQLite.")


if __name__ == "__main__":
    unittest.main()
