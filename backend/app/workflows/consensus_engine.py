"""
Multi-Agent Consensus Engine — Structured Decision Arbiter (Phase 7)

Collects agent reports:
  - Agent A: Intake Agent
  - Agent D: Medical Evidence Retrieval Agent
  - Agent B: Triage Support Agent
  - Standalone ML Service: XGBoost Triage Acuity Predictor
  - Agent C: Safety & Red-Flag Agent
  - Agent E: Critic & Verification Agent

Rules of Consensus:
  1. Safety Agent has absolute precedence (deterministic veto). If safety gate triggers,
     safe ESI ceiling is enforced over ML and LLM proposals.
  2. If Critic Agent detects contradictions or rejects, status = "CRITIC_OVERRIDE" or "DISAGREEMENT",
     escalating directly to "REQUIRES_HUMAN_REVIEW".
  3. If ML Model disagrees with rule-based triage (e.g. ML predicts High Acuity Class 1, but rule-based is ESI 3-4),
     status = "DISAGREEMENT" and requires human review.
  4. If core vital signs are missing (>= 3 missing), status = "INSUFFICIENT_DATA" and requires human review.
  5. If all agents concord and safety rules pass, status = "UNANIMOUS" (or "MAJORITY") -> "PENDING_REVIEW".
  6. Never marks a case as clinician-approved automatically.
"""

from typing import Dict, Any, List, Optional
from datetime import datetime, timezone

class MultiAgentConsensusEngine:
    """
    Structured Arbiter for Multi-Agent Clinical Triage Consensus.
    Does not use naive averaging of confidence scores.
    """

    @staticmethod
    def evaluate(
        case_id: str,
        case_number: str,
        intake_output: Dict[str, Any],
        evidence_output: Dict[str, Any],
        triage_output: Dict[str, Any],
        safety_output: Dict[str, Any],
        critic_output: Dict[str, Any],
        ml_prediction: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Calculates consensus status, final recommended ESI, and human review escalation.
        """
        reasons: List[str] = []
        proposed_esi = triage_output.get("recommended_esi", 3)
        final_safe_esi = safety_output.get("final_safe_esi", proposed_esi)
        critic_verdict = critic_output.get("critic_verdict", "APPROVED")
        missing_vitals = safety_output.get("missing_clinical_info", [])

        # Build normalized agent output summary
        agent_matrix = {
            "Agent A — Intake": {
                "extracted_facts_count": len(intake_output.get("extracted_facts") or {}),
                "missing_facts_count": len(intake_output.get("missing_facts") or []),
                "confidence": intake_output.get("confidence_score", 0.90)
            },
            "Agent D — Medical Evidence": {
                "retrieval_status": evidence_output.get("retrieval_status", "SUFFICIENT"),
                "passages_retrieved": evidence_output.get("evidence_count", 0),
                "evidence_quality": evidence_output.get("evidence_quality", "SUFFICIENT")
            },
            "Agent B — Triage Support": {
                "proposed_esi": proposed_esi,
                "confidence": triage_output.get("confidence_score", 0.70),
                "vital_triggers": triage_output.get("vital_triggers", [])
            },
            "ML Service (XGBoost)": {
                "status": ml_prediction.get("status") if ml_prediction else "NOT_CALLED",
                "predicted_class": ml_prediction.get("predicted_class") if ml_prediction else None,
                "high_acuity_probability": ml_prediction.get("high_acuity_probability") if ml_prediction else None
            },
            "Agent C — Safety Gate": {
                "safe_esi": final_safe_esi,
                "override_applied": safety_output.get("under_triage_detected", False),
                "requires_escalation": safety_output.get("requires_escalation", False),
                "triggered_rules_count": len(safety_output.get("triggered_rules", []))
            },
            "Agent E — Critic": {
                "verdict": critic_verdict,
                "contradictions_count": len(critic_output.get("contradictions", [])),
                "supported_ratio": critic_output.get("supported_claims_ratio", 1.0)
            }
        }

        # -------------------------------------------------------------
        # Decision Hierarchy
        # -------------------------------------------------------------

        # Condition 1: Insufficient Clinical Data
        if len(missing_vitals) >= 3:
            reasons.append(f"Insufficient physiological data: {len(missing_vitals)} critical vital signs missing.")
            return {
                "case_id": case_id,
                "case_number": case_number,
                "consensus_status": "INSUFFICIENT_DATA",
                "final_recommended_esi": final_safe_esi,
                "requires_human_review": True,
                "escalation_reasons": reasons,
                "agent_outputs": agent_matrix,
                "critic_feedback": critic_output,
                "safety_assessment": safety_output,
                "ml_prediction_summary": ml_prediction,
                "explanation": (
                    "Consensus halted due to insufficient objective clinical inputs. "
                    "Case escalated directly to bedside clinician triage assessment."
                ),
                "evaluated_at": datetime.now(timezone.utc).isoformat()
            }

        # Condition 2: Safety Gate Absolute Override (Under-triage protection)
        if safety_output.get("under_triage_detected"):
            for rule in safety_output.get("triggered_rules", []):
                reasons.append(f"Safety Gate [{rule.get('rule_id')}]: {rule.get('reason')}")
            
            return {
                "case_id": case_id,
                "case_number": case_number,
                "consensus_status": "SAFETY_OVERRIDE",
                "final_recommended_esi": final_safe_esi,
                "requires_human_review": True,
                "escalation_reasons": reasons,
                "agent_outputs": agent_matrix,
                "critic_feedback": critic_output,
                "safety_assessment": safety_output,
                "ml_prediction_summary": ml_prediction,
                "explanation": (
                    f"Deterministic safety gate enforced ESI Level {final_safe_esi} overriding lower triage recommendations "
                    f"(proposed ESI {proposed_esi}) to prevent severe under-triage error."
                ),
                "evaluated_at": datetime.now(timezone.utc).isoformat()
            }

        # Condition 3: Critic Rejection (Contradictions or ungrounded claims)
        if critic_verdict == "REJECTED_NEEDS_REVIEW":
            reasons.extend(critic_output.get("contradictions", []))
            return {
                "case_id": case_id,
                "case_number": case_number,
                "consensus_status": "CRITIC_OVERRIDE",
                "final_recommended_esi": final_safe_esi,
                "requires_human_review": True,
                "escalation_reasons": reasons,
                "agent_outputs": agent_matrix,
                "critic_feedback": critic_output,
                "safety_assessment": safety_output,
                "ml_prediction_summary": ml_prediction,
                "explanation": (
                    "Critic Agent rejected automated consensus due to irreconcilable cross-agent contradictions "
                    "or unsupported clinical assumptions."
                ),
                "evaluated_at": datetime.now(timezone.utc).isoformat()
            }

        # Condition 4: Model Disagreement (ML Model vs Rule-based Triage)
        if ml_prediction and ml_prediction.get("status") == "SUCCESS":
            ml_pred = ml_prediction.get("predicted_class")  # 1 = High Acuity (ESI 1-2), 0 = Standard (ESI 3-4)
            if (ml_pred == 1 and final_safe_esi > 2) or (ml_pred == 0 and final_safe_esi <= 2):
                reasons.append(
                    f"Statistical ML Model predicted Class {ml_pred} (High-Acuity Prob: {ml_prediction.get('high_acuity_probability')}), "
                    f"conflicting with rule-based ESI Level {final_safe_esi}."
                )
                return {
                    "case_id": case_id,
                    "case_number": case_number,
                    "consensus_status": "DISAGREEMENT",
                    "final_recommended_esi": final_safe_esi,
                    "requires_human_review": True,
                    "escalation_reasons": reasons,
                    "agent_outputs": agent_matrix,
                    "critic_feedback": critic_output,
                    "safety_assessment": safety_output,
                    "ml_prediction_summary": ml_prediction,
                    "explanation": (
                        "Multi-agent consensus identified discordance between statistical machine learning inference "
                        "and rule-based clinical criteria. Escalated for clinician reconciliation."
                    ),
                    "evaluated_at": datetime.now(timezone.utc).isoformat()
                }

        # Condition 5: Unanimous Concordance (or Majority with Warnings)
        status_label = "UNANIMOUS" if critic_verdict == "APPROVED" else "MAJORITY"
        requires_review = critic_verdict != "APPROVED" or len(missing_vitals) > 0
        if requires_review:
            reasons.extend(critic_output.get("missing_information", []))

        return {
            "case_id": case_id,
            "case_number": case_number,
            "consensus_status": status_label,
            "final_recommended_esi": final_safe_esi,
            "requires_human_review": requires_review,
            "escalation_reasons": reasons,
            "agent_outputs": agent_matrix,
            "critic_feedback": critic_output,
            "safety_assessment": safety_output,
            "ml_prediction_summary": ml_prediction,
            "explanation": (
                f"Consensus reached on ESI Level {final_safe_esi} with verified evidence backing and "
                f"passed deterministic safety gates."
            ),
            "evaluated_at": datetime.now(timezone.utc).isoformat()
        }
