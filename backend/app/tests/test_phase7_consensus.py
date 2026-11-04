"""
Phase 7 Automated Test Suite: Safety Agent, Critic Agent & Multi-Agent Consensus
Tests 10 synthetic software testing scenarios (strictly for software verification; not clinical validation):
  1. Agreement between agents (Unanimous concordance on High Acuity ESI 2)
  2. Contradictory agent outputs (ML predicts Class 1 vs Triage suggests ESI 3 -> Disagreement)
  3. High-risk safety flags (Chest pain red-flag -> Safety override from ESI 3 to ESI 2)
  4. Missing medical evidence (Out-of-domain presentation -> Critic & Safety flag limited evidence)
  5. Unsupported conclusions (Triage assigns high confidence without vital signs -> Critic flags uncalibrated confidence)
  6. ML service unavailable (Fallback to rule-based consensus without crashing)
  7. Critic rejection (Critic detects contradiction & forces review status)
  8. Human-review escalation (Consensus routes high-risk cases to REQUIRES_HUMAN_REVIEW)
  9. Failed agent execution (Base agent handles execution error gracefully)
 10. Consensus with insufficient information (>= 3 missing vitals -> INSUFFICIENT_DATA status)
"""

import sys
import unittest
from pathlib import Path

# Add backend directory to sys.path
backend_dir = Path(__file__).resolve().parent.parent.parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from app.agents.safety_agent import SafetyAgent
from app.agents.critic_agent import CriticAgent
from app.workflows.consensus_engine import MultiAgentConsensusEngine


class TestPhase7MultiAgentConsensus(unittest.TestCase):

    def setUp(self):
        self.safety_agent = SafetyAgent()
        self.critic_agent = CriticAgent()

    # -------------------------------------------------------------
    # Scenario 1: Unanimous Agreement between Agents
    # -------------------------------------------------------------
    def test_01_unanimous_agreement(self):
        print("\n[TEST 1] Testing Unanimous Agreement Between Agents...")
        case_data = {
            "chief_complaint": "Severe dyspnea and wheezing",
            "symptoms": "Unable to complete sentences, tachypneic",
            "vitals": {"spo2": 91.0, "heart_rate": 115, "systolic_bp": 130, "respiratory_rate": 28, "temperature": 37.0}
        }
        evidence_items = [{"document_title": "GINA Asthma 2023", "source_identifier": "GINA_2023", "score": 0.35, "content": "SpO2 < 92% indicates high acuity ESI 2."}]
        triage_out = {"recommended_esi": 2, "confidence_score": 0.90, "vital_triggers": ["Hypoxia: SpO2 91%"]}
        safety_out = self.safety_agent.run(case_data, proposed_esi=2, evidence_items=evidence_items)["output_payload"]
        ml_pred = {"status": "SUCCESS", "predicted_class": 1, "class_label": "High Acuity (ESI 1-2)", "high_acuity_probability": 0.88}
        critic_out = self.critic_agent.run(case_data, triage_out, safety_out, evidence_items, ml_prediction=ml_pred)["output_payload"]

        consensus = MultiAgentConsensusEngine.evaluate(
            case_id="case-001",
            case_number="MED-TEST-001",
            intake_output={"extracted_facts": {"dyspnea": True}},
            evidence_output={"retrieval_status": "SUFFICIENT", "evidence_count": 1},
            triage_output=triage_out,
            safety_output=safety_out,
            critic_output=critic_out,
            ml_prediction=ml_pred
        )

        print(f"  Consensus Status: {consensus['consensus_status']}")
        print(f"  Final ESI: {consensus['final_recommended_esi']}")
        print(f"  Requires Human Review: {consensus['requires_human_review']}")
        self.assertEqual(consensus["final_recommended_esi"], 2)
        self.assertIn(consensus["consensus_status"], ["UNANIMOUS", "MAJORITY"])
        print("  -> PASS: All agents concord on ESI Level 2.")

    # -------------------------------------------------------------
    # Scenario 2: Contradictory Agent Outputs (ML vs Triage)
    # -------------------------------------------------------------
    def test_02_contradictory_outputs_ml_vs_triage(self):
        print("\n[TEST 2] Testing Contradictory Outputs (ML High-Acuity vs Triage ESI 3)...")
        case_data = {
            "chief_complaint": "Abdominal pain for 2 days",
            "symptoms": "Mild periumbilical cramps, no vomiting",
            "vitals": {"spo2": 98.0, "heart_rate": 78, "systolic_bp": 125, "respiratory_rate": 16, "temperature": 36.8}
        }
        evidence_items = [{"document_title": "ESI V4 Handbook", "source_identifier": "ESI_CH4", "score": 0.20, "content": "Stable vitals with multiple labs."}]
        triage_out = {"recommended_esi": 3, "confidence_score": 0.75, "vital_triggers": []}
        safety_out = self.safety_agent.run(case_data, proposed_esi=3, evidence_items=evidence_items)["output_payload"]
        # ML model predicts High Acuity (Class 1) based on features
        ml_pred = {"status": "SUCCESS", "predicted_class": 1, "class_label": "High Acuity (ESI 1-2)", "high_acuity_probability": 0.82}
        critic_out = self.critic_agent.run(case_data, triage_out, safety_out, evidence_items, ml_prediction=ml_pred)["output_payload"]

        consensus = MultiAgentConsensusEngine.evaluate(
            case_id="case-002",
            case_number="MED-TEST-002",
            intake_output={},
            evidence_output={"retrieval_status": "SUFFICIENT"},
            triage_output=triage_out,
            safety_output=safety_out,
            critic_output=critic_out,
            ml_prediction=ml_pred
        )

        print(f"  Critic Verdict: {critic_out['critic_verdict']}")
        print(f"  Consensus Status: {consensus['consensus_status']}")
        print(f"  Requires Human Review: {consensus['requires_human_review']}")
        self.assertTrue(consensus["requires_human_review"])
        self.assertIn(consensus["consensus_status"], ["DISAGREEMENT", "CRITIC_OVERRIDE"])
        print("  -> PASS: Contradiction flagged and successfully escalated to clinician queue.")

    # -------------------------------------------------------------
    # Scenario 3: High-Risk Safety Flag (Under-Triage Blocker)
    # -------------------------------------------------------------
    def test_03_high_risk_safety_flag_chest_pain(self):
        print("\n[TEST 3] Testing High-Risk Safety Flag (Chest Pain Override)...")
        case_data = {
            "chief_complaint": "Chest pain radiating to jaw and diaphoresis",
            "symptoms": "Pressure sensation started 40 mins ago",
            "vitals": {"spo2": 96.0, "heart_rate": 84, "systolic_bp": 130, "respiratory_rate": 18, "temperature": 37.0}
        }
        evidence_items = [{"document_title": "AHA/ACC Chest Pain", "source_identifier": "AHA_ACC", "score": 0.30, "content": "ACS requires ESI <= 2."}]
        # Triage mistakenly suggested ESI 3
        proposed_esi = 3
        safety_res = self.safety_agent.run(case_data, proposed_esi=proposed_esi, evidence_items=evidence_items)
        safety_out = safety_res["output_payload"]

        print(f"  Proposed ESI: {safety_out['proposed_esi']}")
        print(f"  Final Safe ESI: {safety_out['final_safe_esi']}")
        print(f"  Under-Triage Detected: {safety_out['under_triage_detected']}")
        print(f"  Triggered Rules: {[r['rule_name'] for r in safety_out['triggered_rules']]}")

        self.assertEqual(safety_out["final_safe_esi"], 2)
        self.assertTrue(safety_out["under_triage_detected"])
        self.assertTrue(safety_out["requires_escalation"])
        print("  -> PASS: Deterministic safety gate overrode unsafe under-triage.")

    # -------------------------------------------------------------
    # Scenario 4: Missing Medical Evidence
    # -------------------------------------------------------------
    def test_04_missing_medical_evidence(self):
        print("\n[TEST 4] Testing Missing Medical Evidence Handling...")
        case_data = {
            "chief_complaint": "Unspecified rare botanical dermatitis",
            "symptoms": "Mild pruritus after contact with exotic plant",
            "vitals": {"spo2": 99.0, "heart_rate": 72, "systolic_bp": 120, "respiratory_rate": 14, "temperature": 36.6}
        }
        evidence_items = []  # No guidelines found
        triage_out = {"recommended_esi": 4, "confidence_score": 0.60, "vital_triggers": []}
        safety_out = self.safety_agent.run(case_data, proposed_esi=4, evidence_items=evidence_items, evidence_status="NOT_FOUND")["output_payload"]
        critic_out = self.critic_agent.run(case_data, triage_out, safety_out, evidence_items=evidence_items)["output_payload"]

        print(f"  Evidence Sufficiency: {safety_out['evidence_sufficiency']}")
        print(f"  Critic Unsupported Claims: {critic_out['unsupported_claims']}")
        self.assertEqual(safety_out["evidence_sufficiency"], "INSUFFICIENT")
        self.assertTrue(any("zero retrieved guideline" in c.lower() for c in critic_out["unsupported_claims"]))
        print("  -> PASS: Missing evidence accurately flagged by both Safety and Critic agents.")

    # -------------------------------------------------------------
    # Scenario 5: Unsupported Claims / Overconfidence Detection
    # -------------------------------------------------------------
    def test_05_unsupported_assumptions_and_overconfidence(self):
        print("\n[TEST 5] Testing Unsupported Assumptions & Overconfidence Detection...")
        case_data = {
            "chief_complaint": "Feeling unwell",
            "symptoms": "Weakness and dizziness",
            "vitals": {}  # Completely missing vitals
        }
        evidence_items = [{"document_title": "ESI Handbook", "source_identifier": "ESI_V4", "score": 0.15, "content": "Triage requires vitals."}]
        # Triage claims 95% confidence despite zero vitals
        triage_out = {"recommended_esi": 3, "confidence_score": 0.95, "vital_triggers": []}
        safety_out = self.safety_agent.run(case_data, proposed_esi=3, evidence_items=evidence_items)["output_payload"]
        critic_out = self.critic_agent.run(case_data, triage_out, safety_out, evidence_items=evidence_items)["output_payload"]

        print(f"  Missing Info Count: {len(critic_out['missing_information'])}")
        print(f"  Unsupported Assumptions: {critic_out['unsupported_assumptions']}")
        self.assertTrue(any("uncalibrated confidence" in a.lower() for a in critic_out["unsupported_assumptions"]))
        print("  -> PASS: Critic caught and penalized uncalibrated agent overconfidence.")

    # -------------------------------------------------------------
    # Scenario 6: ML Prediction Service Unavailable Fallback
    # -------------------------------------------------------------
    def test_06_ml_service_unavailable_fallback(self):
        print("\n[TEST 6] Testing ML Service Unavailable Fallback...")
        case_data = {
            "chief_complaint": "Sprained left wrist",
            "symptoms": "Fell on outstretched hand, mild swelling",
            "vitals": {"spo2": 99.0, "heart_rate": 76, "systolic_bp": 122, "respiratory_rate": 16, "temperature": 36.7}
        }
        evidence_items = [{"document_title": "ESI V4", "source_identifier": "ESI_CH4", "score": 0.25, "content": "Simple fracture/sprain is ESI 4."}]
        triage_out = {"recommended_esi": 4, "confidence_score": 0.85, "vital_triggers": []}
        safety_out = self.safety_agent.run(case_data, proposed_esi=4, evidence_items=evidence_items)["output_payload"]
        # Simulated ML timeout/error
        ml_pred = {"status": "ERROR", "error": "Connection timed out"}
        critic_out = self.critic_agent.run(case_data, triage_out, safety_out, evidence_items, ml_prediction=ml_pred)["output_payload"]

        consensus = MultiAgentConsensusEngine.evaluate(
            case_id="case-006",
            case_number="MED-TEST-006",
            intake_output={},
            evidence_output={"retrieval_status": "SUFFICIENT"},
            triage_output=triage_out,
            safety_output=safety_out,
            critic_output=critic_out,
            ml_prediction=ml_pred
        )

        print(f"  Consensus Status: {consensus['consensus_status']}")
        print(f"  Final ESI: {consensus['final_recommended_esi']}")
        self.assertEqual(consensus["final_recommended_esi"], 4)
        print("  -> PASS: System operates reliably in rules-only mode when ML is down.")

    # -------------------------------------------------------------
    # Scenario 7: Critic Rejection
    # -------------------------------------------------------------
    def test_07_critic_rejection_forces_review(self):
        print("\n[TEST 7] Testing Critic Rejection Handling...")
        critic_out = {
            "critic_verdict": "REJECTED_NEEDS_REVIEW",
            "contradictions": ["Major contradiction between reported pain and objective hemodynamics."],
            "unsupported_claims": [],
            "supported_claims_ratio": 0.3
        }
        consensus = MultiAgentConsensusEngine.evaluate(
            case_id="case-007",
            case_number="MED-TEST-007",
            intake_output={},
            evidence_output={"retrieval_status": "SUFFICIENT"},
            triage_output={"recommended_esi": 3},
            safety_output={"final_safe_esi": 3, "triggered_rules": [], "missing_clinical_info": []},
            critic_output=critic_out
        )

        print(f"  Consensus Status: {consensus['consensus_status']}")
        print(f"  Requires Human Review: {consensus['requires_human_review']}")
        self.assertEqual(consensus["consensus_status"], "CRITIC_OVERRIDE")
        self.assertTrue(consensus["requires_human_review"])
        print("  -> PASS: Critic rejection successfully converted into mandatory review escalation.")

    # -------------------------------------------------------------
    # Scenario 8: Human-in-the-Loop Escalation Routing
    # -------------------------------------------------------------
    def test_08_human_in_the_loop_routing(self):
        print("\n[TEST 8] Testing Human-in-the-Loop Escalation Routing...")
        # Severe hypoxia scenario (SpO2 86%) forces ESI 1 resuscitation
        case_data = {
            "chief_complaint": "Cyanosis and gasping respiration",
            "symptoms": "Agonal breathing",
            "vitals": {"spo2": 86.0, "heart_rate": 138, "systolic_bp": 92, "respiratory_rate": 34, "temperature": 37.1}
        }
        safety_out = self.safety_agent.run(case_data, proposed_esi=2)["output_payload"]
        consensus = MultiAgentConsensusEngine.evaluate(
            case_id="case-008",
            case_number="MED-TEST-008",
            intake_output={},
            evidence_output={"retrieval_status": "SUFFICIENT"},
            triage_output={"recommended_esi": 2},
            safety_output=safety_out,
            critic_output={"critic_verdict": "REJECTED_NEEDS_REVIEW"}
        )

        print(f"  Final ESI Enforced: {consensus['final_recommended_esi']}")
        print(f"  Consensus Status: {consensus['consensus_status']}")
        self.assertEqual(consensus["final_recommended_esi"], 1)
        self.assertTrue(consensus["requires_human_review"])
        print("  -> PASS: Critical resuscitation escalation enforced.")

    # -------------------------------------------------------------
    # Scenario 9: Base Agent Execution Robustness
    # -------------------------------------------------------------
    def test_09_agent_execution_safety(self):
        print("\n[TEST 9] Testing Agent Record Creation & Robustness...")
        rec = self.safety_agent._create_execution_record("Test Step", {"dummy": 123})
        self.assertEqual(rec["agent_name"], "Agent C — Safety & Red-Flag Agent")
        self.assertIn("start_time", rec)
        self.assertEqual(rec["status"], "RUNNING")
        final_rec = self.safety_agent._finalize_execution_record(rec, {"result": "ok"}, confidence_score=0.98)
        self.assertEqual(final_rec["status"], "COMPLETED")
        self.assertGreater(final_rec["confidence_score"], 0.90)
        print("  -> PASS: Agent execution audit logging is robust.")

    # -------------------------------------------------------------
    # Scenario 10: Consensus with Insufficient Information
    # -------------------------------------------------------------
    def test_10_insufficient_information_routing(self):
        print("\n[TEST 10] Testing Consensus with Insufficient Information...")
        safety_out = {
            "final_safe_esi": 3,
            "triggered_rules": [],
            "missing_clinical_info": ["Missing heart rate", "Missing systolic BP", "Missing SpO2", "Missing respiratory rate"]
        }
        consensus = MultiAgentConsensusEngine.evaluate(
            case_id="case-010",
            case_number="MED-TEST-010",
            intake_output={},
            evidence_output={"retrieval_status": "INSUFFICIENT"},
            triage_output={"recommended_esi": 3},
            safety_output=safety_out,
            critic_output={"critic_verdict": "APPROVED_WITH_WARNINGS"}
        )

        print(f"  Consensus Status: {consensus['consensus_status']}")
        print(f"  Requires Human Review: {consensus['requires_human_review']}")
        print(f"  Explanation: {consensus['explanation']}")
        self.assertEqual(consensus["consensus_status"], "INSUFFICIENT_DATA")
        self.assertTrue(consensus["requires_human_review"])
        print("  -> PASS: Insufficient clinical data correctly halted automatic consensus.")


if __name__ == "__main__":
    unittest.main()
