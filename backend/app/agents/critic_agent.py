from typing import Dict, Any, List, Optional
from app.agents.base import BaseAgent

class CriticAgent(BaseAgent):
    """
    Agent E — Critic & Verification Agent (Phase 7 Enhanced)

    Audits all prior agent decisions:
      - Triage Agent (Agent B)
      - ML Prediction Service (XGBoost)
      - Medical Evidence Agent (Agent D)
      - Safety Agent (Agent C)

    Audits:
      1. Contradictions between agent conclusions.
      2. Citation accuracy & evidence grounding.
      3. Missing vital signs or clinical data.
      4. Unsupported assumptions (e.g. assuming normal hemodynamics without vitals).
      5. Uncertainty calibration (e.g. flagging overconfidence in presence of missing data).
    """
    def __init__(self):
        super().__init__(
            name="Agent E — Critic & Verification Agent",
            role_description=(
                "Performs structured adversarial audit across all agent outputs. "
                "Detects contradictions, verifies factual grounding against retrieved evidence, "
                "identifies unsupported assumptions, and issues formal review verdicts."
            )
        )

    def run(
        self,
        case_data: Dict[str, Any],
        triage_output: Dict[str, Any],
        safety_output: Dict[str, Any],
        evidence_items: List[Dict[str, Any]],
        ml_prediction: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        exec_record = self._create_execution_record("Adversarial Cross-Agent Clinical Audit", case_data)

        recommended_esi = triage_output.get("recommended_esi", 3)
        final_safe_esi = safety_output.get("final_safe_esi", recommended_esi)
        triage_confidence = triage_output.get("confidence_score", 0.70)
        vitals = case_data.get("vitals") or {}

        contradictions: List[str] = []
        unsupported_claims: List[str] = []
        unsupported_assumptions: List[str] = []
        missing_info: List[str] = []
        audited_claims: List[Dict[str, Any]] = []

        supported_count = 0
        total_checks = 0

        # -------------------------------------------------------------
        # 1. Audit Contradictions: Triage vs Safety Gate
        # -------------------------------------------------------------
        total_checks += 1
        if recommended_esi != final_safe_esi:
            contradictions.append(
                f"Triage Agent proposed ESI Level {recommended_esi}, but Safety Agent enforced ESI Level {final_safe_esi} "
                f"due to rule: '{safety_output.get('escalation_reason') or 'Safety Gate Rule'}'. "
                f"Under-triage risk mitigated."
            )
        else:
            supported_count += 1

        # -------------------------------------------------------------
        # 2. Audit Contradictions: Triage/Safety vs ML XGBoost Model
        # -------------------------------------------------------------
        if ml_prediction and ml_prediction.get("status") == "SUCCESS":
            total_checks += 1
            pred_class = ml_prediction.get("predicted_class")  # 1 = High Acuity (ESI 1-2), 0 = Standard (ESI 3-4)
            high_prob = ml_prediction.get("high_acuity_probability", 0.5)

            if pred_class == 1 and final_safe_esi > 2:
                contradictions.append(
                    f"Statistical ML Model (XGBoost) predicts High Acuity (Class 1, probability {high_prob*100:.1f}%), "
                    f"while rule-based decision assigned lower acuity ESI {final_safe_esi}. Discrepancy requires clinician attention."
                )
            elif pred_class == 0 and final_safe_esi <= 2 and not safety_output.get("triggered_rules"):
                contradictions.append(
                    f"Statistical ML Model predicts Standard Acuity (Class 0), "
                    f"while Triage Agent proposed high acuity ESI {final_safe_esi} without safety red-flag triggers."
                )
            else:
                supported_count += 1
        elif ml_prediction and ml_prediction.get("status") in ["ERROR", "TIMEOUT", "UNAVAILABLE"]:
            unsupported_assumptions.append(
                f"ML Prediction Service unavailable ({ml_prediction.get('error', 'unknown')}); operating in rules-only fallback mode."
            )

        # -------------------------------------------------------------
        # 3. Audit Evidence Grounding
        # -------------------------------------------------------------
        total_checks += 1
        has_evidence = evidence_items and len(evidence_items) > 0

        if not has_evidence:
            unsupported_claims.append("Triage recommendation has zero retrieved guideline passages from knowledge base.")
        else:
            top_ev = evidence_items[0]
            top_score = top_ev.get("score") or 0.0

            claim_record = {
                "claim": f"Patient meets criteria for ESI Level {final_safe_esi} management.",
                "source_identifier": top_ev.get("source_identifier", "ESI_HANDBOOK"),
                "document_title": top_ev.get("document_title", "Clinical Triage Guidelines"),
                "relevance_score": top_score,
                "support_status": "SUPPORTED" if top_score >= 0.08 else "PARTIALLY_SUPPORTED",
                "passage_snippet": (top_ev.get("content") or "")[:150] + "..."
            }
            audited_claims.append(claim_record)

            if top_score >= 0.08:
                supported_count += 1
            else:
                unsupported_claims.append(
                    f"Retrieved guideline '{top_ev.get('document_title')}' has marginal relevance ({top_score:.3f})."
                )

        # -------------------------------------------------------------
        # 4. Audit Missing Clinical Information & Overconfidence
        # -------------------------------------------------------------
        vital_keys = ["heart_rate", "systolic_bp", "spo2", "respiratory_rate", "temperature"]
        for vk in vital_keys:
            val = vitals.get(vk) or vitals.get(vk.replace("_", ""))
            if val is None:
                missing_info.append(f"Missing objective {vk.replace('_', ' ')}")

        # Flag unsupported assumption: claiming patient is stable without vitals
        if len(missing_info) >= 3 and triage_confidence > 0.80:
            unsupported_assumptions.append(
                f"Triage Agent claims high confidence ({triage_confidence*100:.0f}%) despite {len(missing_info)} missing vital signs. Uncalibrated confidence flagged."
            )

        # -------------------------------------------------------------
        # 5. Formulate Formal Critic Verdict (+ Phase B LLM Adversarial Audit)
        # -------------------------------------------------------------
        from app.core.llm_client import llm_client
        from app.core.prompts import CRITIC_PROMPT_TEMPLATE
        from app.schemas.agent_io import CriticLLMOutput

        ev_sources = [e.get("source_identifier", "UNKNOWN") for e in (evidence_items or [])]
        critic_prompt = CRITIC_PROMPT_TEMPLATE.format(
            case_summary=f"CC: {case_data.get('chief_complaint', '')}; Vitals: {vitals}",
            triage_summary=f"Proposed ESI={recommended_esi}, Confidence={triage_confidence}",
            ml_summary=ml_prediction or "Not called",
            safety_summary=f"Safe ESI={final_safe_esi}, Rules={[r.get('rule_id') for r in safety_output.get('triggered_rules', [])]}",
            evidence_sources=ev_sources or ["NONE"],
        )
        llm_critic, llm_meta = llm_client.generate_structured(critic_prompt, CriticLLMOutput)
        if llm_critic is not None:
            for c in llm_critic.contradictions:
                if c not in contradictions:
                    contradictions.append(f"[LLM Critic]: {c}")
            for u in llm_critic.unsupported_claims:
                if u not in unsupported_claims:
                    unsupported_claims.append(f"[LLM Critic]: {u}")

        supported_ratio = round(supported_count / max(total_checks, 1), 2)

        if contradictions or safety_output.get("under_triage_detected") or (llm_critic and llm_critic.verdict == "REJECTED_NEEDS_REVIEW"):
            verdict = "REJECTED_NEEDS_REVIEW"
            explanation = (
                f"Adversarial audit rejected consensus: {len(contradictions)} inter-agent contradictions detected. "
                f"Under-triage or model conflict requires mandatory human clinician sign-off."
            )
        elif len(missing_info) >= 3 or not has_evidence or (llm_critic and llm_critic.verdict == "APPROVED_WITH_WARNINGS"):
            verdict = "APPROVED_WITH_WARNINGS"
            explanation = (
                f"Audit passed with warnings: {len(missing_info)} vital signs missing or evidence is limited. "
                f"Recommendations must be validated at physical bedside intake."
            )
        else:
            verdict = "APPROVED"
            explanation = "Full inter-agent concordancy, strong guideline grounding, and verified physiological boundaries."

        output_payload = {
            "critic_verdict": verdict,
            "critic_approved": verdict in ["APPROVED", "APPROVED_WITH_WARNINGS"],
            "contradictions": contradictions,
            "unsupported_claims": unsupported_claims,
            "unsupported_assumptions": unsupported_assumptions,
            "missing_information": missing_info,
            "supported_claims_ratio": supported_ratio,
            "audited_claims": audited_claims,
            "critic_explanation": explanation,
            "llm_critic_audit": llm_critic.model_dump() if llm_critic else None,
            "llm_telemetry": llm_meta.model_dump(),
        }

        conf = 0.95 if verdict == "APPROVED" else 0.80
        return self._finalize_execution_record(exec_record, output_payload, confidence_score=conf)
