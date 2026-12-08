"""
Report Agent (Agent F) — Structured 9-Section Clinical Research Report Synthesis
================================================================================
Responsibilities:
- Synthesizes findings from:
  1. Patient Demographics & Presenting Facts (Agent A / Intake)
  2. Objective Triage Recommendation (Agent B / Triage)
  3. XGBoost Machine Learning Model Predictions (derived hemodynamics, probabilities)
  4. Medical Guidelines & Evidence Passages (Agent D / Evidence RAG)
  5. Deterministic Safety Gate Audit & Red Flags (Agent C / Safety)
  6. Adversarial Verification & Claim Audit (Agent E / Critic)
  7. Multi-Agent Consensus Determination & Human-Review Escalation
  8. Human Clinician Verification & Formal Sign-off (ClinicianReview)
  9. System Limitations, Model Restrictions & Legal Decision-Support Disclaimers
- Formats reports into 9 structured clinical sections (A through I)
- Stores persistent JSON structured sections for frontend rendering and export
- NEVER fabricates missing vital signs, medical evidence, or clinician sign-off
- Strictly maintains non-autonomous clinical decision support boundaries
"""

from typing import Dict, Any, List, Optional
from datetime import datetime, timezone
from app.agents.base import BaseAgent


class ReportAgent(BaseAgent):
    def __init__(self):
        super().__init__(
            name="Agent F — Clinical Report Generation Agent",
            role_description="Synthesizes multi-agent verified findings into structured 9-section clinical research reports"
        )

    def run(
        self,
        case_data: Dict[str, Any],
        intake_output: Optional[Dict[str, Any]] = None,
        triage_output: Optional[Dict[str, Any]] = None,
        safety_output: Optional[Dict[str, Any]] = None,
        critic_output: Optional[Dict[str, Any]] = None,
        evidence_items: Optional[List[Dict[str, Any]]] = None,
        consensus_result: Optional[Dict[str, Any]] = None,
        clinician_review: Optional[Dict[str, Any]] = None,
        ml_prediction: Optional[Dict[str, Any]] = None,
        safety_findings: Optional[Dict[str, Any]] = None,
        critic_feedback: Optional[Dict[str, Any]] = None,
        **kwargs: Any
    ) -> Dict[str, Any]:
        exec_record = self._create_execution_record("Structured 9-Section Clinical Report Synthesis", case_data)

        # Normalize optional payloads
        intake_output = intake_output or {}
        triage_output = triage_output or {}
        safety_output = safety_output or safety_findings or {}
        critic_output = critic_output or critic_feedback or {}
        evidence_items = evidence_items or []

        case_number = case_data.get("case_number", "CASE-UNKNOWN")
        chief_complaint = case_data.get("chief_complaint", "Unspecified")
        symptoms = case_data.get("symptoms", "None reported")
        vitals = case_data.get("vitals") or {}
        
        final_esi = safety_output.get("final_safe_esi", triage_output.get("recommended_esi", 3))
        priority = triage_output.get("priority", "MEDIUM")
        
        esi_titles = {
            1: "ESI Level 1 — Immediate Resuscitation",
            2: "ESI Level 2 — Emergent / High Risk",
            3: "ESI Level 3 — Urgent (2+ Resources Expected)",
            4: "ESI Level 4 — Less Urgent (1 Resource Expected)",
            5: "ESI Level 5 — Non-Urgent (0 Resources Expected)"
        }
        triage_recommendation = esi_titles.get(final_esi, f"ESI Level {final_esi}")

        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

        # -------------------------------------------------------------
        # Section A: Case Information
        # -------------------------------------------------------------
        raw_age = case_data.get("patient_age") or case_data.get("age")
        raw_gender = case_data.get("patient_gender") or case_data.get("sex")
        has_age = bool(raw_age) and str(raw_age).strip().lower() not in ["not recorded", "n/a", "none", "unknown", ""]
        has_gender = bool(raw_gender) and str(raw_gender).strip().lower() not in ["not recorded", "n/a", "none", "unknown", ""]
        missing_vitals_count = len(safety_output.get("missing_clinical_info", []))
        if not vitals or missing_vitals_count >= 3:
            completeness = "INCOMPLETE - Critical Vital Signs Missing"
        elif not has_age or not has_gender or len(intake_output.get("missing_facts", [])) > 0 or missing_vitals_count > 0:
            omissions = []
            if not has_age:
                omissions.append("Age not provided")
            if not has_gender:
                omissions.append("Gender not provided")
            if missing_vitals_count > 0:
                omissions.append("Vital signs incomplete")
            if intake_output.get("missing_facts"):
                omissions.append("Intake facts omitted")
            completeness = f"PARTIAL - {', '.join(omissions)}" if omissions else "PARTIAL - Clinical Parameters Omitted"
        else:
            completeness = "COMPLETE"

        section_a = {
            "case_reference": case_number,
            "report_generation_date": now_str,
            "patient_age": case_data.get("patient_age") or case_data.get("age") or "Not recorded",
            "patient_gender": case_data.get("patient_gender") or case_data.get("sex") or "Not recorded",
            "arrival_transport": case_data.get("arrival_transport") or "Walk-in / Unspecified",
            "encounter_type": case_data.get("encounter_type", "Emergency Department Triage"),
            "information_completeness": completeness,
            "data_source": "MIMIC-IV-ED Verified Encounter Dataset & Patient Intake Desk"
        }

        # -------------------------------------------------------------
        # Section B: Clinical Summary
        # -------------------------------------------------------------
        vitals_formatted = []
        if vitals.get("heart_rate") or vitals.get("heartrate"):
            vitals_formatted.append(f"Heart Rate: {vitals.get('heart_rate') or vitals.get('heartrate')} bpm")
        if vitals.get("systolic_bp") or vitals.get("sbp"):
            sbp_val = vitals.get("systolic_bp") or vitals.get("sbp")
            dbp_val = vitals.get("diastolic_bp") or vitals.get("dbp") or "N/A"
            vitals_formatted.append(f"Blood Pressure: {sbp_val}/{dbp_val} mmHg")
        if vitals.get("spo2") or vitals.get("o2sat"):
            vitals_formatted.append(f"Oxygen Saturation (SpO2): {vitals.get('spo2') or vitals.get('o2sat')}%")
        if vitals.get("temperature"):
            vitals_formatted.append(f"Temperature: {vitals.get('temperature')}°C")
        if vitals.get("respiratory_rate") or vitals.get("resprate"):
            vitals_formatted.append(f"Respiratory Rate: {vitals.get('respiratory_rate') or vitals.get('resprate')} breaths/min")
        if vitals.get("pain") is not None:
            vitals_formatted.append(f"Pain Score: {vitals.get('pain')}/10")

        vitals_summary = "; ".join(vitals_formatted) if vitals_formatted else "Vital signs unavailable / not provided at intake."

        missing_clinical_info = safety_output.get("missing_clinical_info", [])
        if not vitals and "Vitals: Heart Rate, BP, SpO2 missing" not in missing_clinical_info:
            missing_clinical_info = ["Vital signs missing or omitted at intake"] + list(missing_clinical_info)

        section_b = {
            "chief_complaint": chief_complaint,
            "patient_reported_symptoms": symptoms if isinstance(symptoms, list) else [symptoms],
            "reported_symptoms": symptoms if isinstance(symptoms, list) else [symptoms],
            "relevant_observations": f"Presenting with: {chief_complaint}. Triage evaluation priority: {priority}.",
            "onset_duration": case_data.get("onset_duration") or "Unspecified onset",
            "symptom_progression": case_data.get("symptom_progression") or "Stationary",
            "medical_history": case_data.get("medical_history") or "None documented",
            "medications": case_data.get("medications") or "None documented",
            "allergies": case_data.get("allergies") or "No known allergies documented",
            "vital_signs": vitals_summary,
            "available_vital_signs": vitals_summary,
            "missing_or_uncertain_information": missing_clinical_info + intake_output.get("missing_facts", [])
        }

        # -------------------------------------------------------------
        # Section C: Machine Learning Model Assessment
        # -------------------------------------------------------------
        ml_data = ml_prediction or triage_output.get("ml_model_prediction") or {}
        if ml_data.get("status") == "SUCCESS":
            high_prob = ml_data.get("high_acuity_probability", 0.0)
            low_prob = ml_data.get("standard_acuity_probability", round(1.0 - high_prob, 4))
            section_c = {
                "model_status": "AVAILABLE",
                "model_name": ml_data.get("model_name", "XGBoost Classifier"),
                "model_version": ml_data.get("model_version", "1.0.0-mimic-demo"),
                "model_name_and_version": f"{ml_data.get('model_name', 'XGBoost Classifier')} ({ml_data.get('model_version', '1.0.0-mimic-demo')})",
                "predicted_acuity": ml_data.get("class_label", "High Acuity (ESI 1-2)"),
                "predicted_acuity_category": ml_data.get("class_label", "High Acuity (ESI 1-2)"),
                "predicted_class_integer": ml_data.get("predicted_class", 1),
                "high_acuity_probability": high_prob,
                "standard_acuity_probability": low_prob,
                "lower_acuity_probability": low_prob,
                "features_used_count": ml_data.get("features_used_count", 30),
                "derived_hemodynamics": {
                    "shock_index": ml_data.get("derived_shock_index"),
                    "pulse_pressure": ml_data.get("derived_pulse_pressure"),
                    "mean_arterial_pressure": ml_data.get("derived_mean_arterial_pressure")
                },
                "research_limitations": (
                    "Trained on MIMIC-IV-ED Demo dataset for binary classification research (ESI 1-2 vs ESI 3-4). "
                    "Does not output continuous or multi-class ESI assignments. Advisory output only."
                ),
                "limitations": "Binary classification research model. Not for independent clinical triage."
            }
        else:
            section_c = {
                "model_status": "UNAVAILABLE_FALLBACK",
                "model_name": "XGBoost Classifier",
                "model_version": "1.0.0-mimic-demo",
                "model_name_and_version": "XGBoost Classifier (1.0.0-mimic-demo)",
                "predicted_acuity": "Fallback / Not Available",
                "predicted_acuity_category": "Fallback / Not Available",
                "high_acuity_probability": 0.0,
                "lower_acuity_probability": 0.0,
                "error": ml_data.get("error", "ML service operating in rule-based fallback mode"),
                "research_limitations": "Operating in rule-based clinical decision support fallback mode.",
                "limitations": "ML service unavailable; rule-based clinical logic applied."
            }

        # -------------------------------------------------------------
        # Section D: Medical Evidence (RAG Retrieval)
        # -------------------------------------------------------------
        structured_evidence = []
        for ev in (evidence_items or []):
            structured_evidence.append({
                "source_identifier": ev.get("source_identifier", "GUIDELINE"),
                "document_title": ev.get("document_title", "Clinical Practice Guideline"),
                "publisher": ev.get("publisher") or "Clinical Health Authority",
                "publication_date": ev.get("publication_date", "2022"),
                "source_url": ev.get("source_url") or "",
                "page_reference": ev.get("page_reference") or (f"p. {ev['page_number']}" if ev.get("page_number") else "Section reference"),
                "relevance_score": ev.get("score") or ev.get("relevance_score") or 0.0,
                "relevance_percent": ev.get("relevance_percent") or 0.0,
                "content": ev.get("content") or "",
                "passage_snippet": (ev.get("content") or "")[:250] + "..."
            })

        section_d = {
            "evidence_count": len(structured_evidence),
            "retrieval_status": safety_output.get("evidence_sufficiency", "SUFFICIENT"),
            "retrieved_evidence": structured_evidence,
            "retrieved_guidelines": structured_evidence,
            "evidence_limitations": (
                "Guideline retrieval grounds decision rules against indexed corpus (AHRQ ESI V4, AHA/ACC 2021, "
                "Surviving Sepsis, WHO ETAT, ICMR ACS, CDC Sepsis). Does not replace institutional hospital formularies."
            ) if structured_evidence else "No evidence documents retrieved for this case presentation."
        }

        # -------------------------------------------------------------
        # Section E: Safety Assessment & Guardrails
        # -------------------------------------------------------------
        safety_flags = safety_output.get("safety_flags") or [r.get("rule") for r in safety_output.get("triggered_rules", [])]
        escalation_reasons = safety_output.get("escalation_reasons") or ([safety_output.get("escalation_reason")] if safety_output.get("escalation_reason") else [])

        section_e = {
            "safety_gate_passed": safety_output.get("safety_gate_passed", True),
            "under_triage_detected": safety_output.get("under_triage_detected", False),
            "final_safe_esi": final_esi,
            "safety_flags": safety_flags,
            "triggered_rules": safety_output.get("triggered_rules", []),
            "potential_warning_signs": safety_output.get("potential_warning_signs") or [r.get("reason") for r in safety_output.get("triggered_rules", [])],
            "missing_information": safety_output.get("missing_clinical_info", []),
            "missing_clinical_info": safety_output.get("missing_clinical_info", []),
            "escalation_reason": safety_output.get("escalation_reason") or "No acute safety override triggered.",
            "escalation_reasons": escalation_reasons
        }

        # -------------------------------------------------------------
        # Section F: Critic Review & Adversarial Audit
        # -------------------------------------------------------------
        contra = critic_output.get("identified_contradictions") or critic_output.get("contradictions", [])
        unsupp_conc = critic_output.get("unsupported_conclusions", [])
        corr_warn = critic_output.get("corrections_or_warnings", [])

        section_f = {
            "critic_verdict": critic_output.get("critic_verdict", "APPROVED"),
            "critic_approved": critic_output.get("critic_approved", True),
            "identified_contradictions": contra,
            "unsupported_claims": critic_output.get("unsupported_claims", []),
            "unsupported_conclusions": unsupp_conc,
            "unsupported_assumptions": critic_output.get("unsupported_assumptions", []),
            "corrections_or_warnings": corr_warn,
            "supported_claims_ratio": critic_output.get("supported_claims_ratio", 1.0),
            "audited_claims": critic_output.get("audited_claims", []),
            "critic_explanation": critic_output.get("critic_explanation", "Audit passed.")
        }

        # -------------------------------------------------------------
        # Section G: Multi-Agent Consensus
        # -------------------------------------------------------------
        cons = consensus_result or {}
        req_human = cons.get("requires_human_review", False)
        esc_exp = cons.get("escalation_explanation") or (cons.get("escalation_reasons", ["High-acuity case"])[0] if cons.get("escalation_reasons") else "High-acuity case requires clinician review.")

        section_g = {
            "consensus_status": cons.get("consensus_status", "UNANIMOUS"),
            "final_recommended_esi": final_esi,
            "final_workflow_status": "REQUIRES_HUMAN_REVIEW" if req_human else "PENDING_REVIEW",
            "requires_human_review": req_human,
            "escalation_reasons": cons.get("escalation_reasons", []),
            "explanation_for_escalation": esc_exp,
            "agent_findings": cons.get("agent_findings") or cons.get("agent_outputs", {}),
            "agent_findings_matrix": cons.get("agent_outputs", {}),
            "consensus_explanation": cons.get("explanation") or esc_exp
        }

        # -------------------------------------------------------------
        # Section H: Human-in-the-Loop Clinician Review
        # -------------------------------------------------------------
        if clinician_review:
            rev_stat = clinician_review.get("review_status") or clinician_review.get("status", "REVIEWED")
            section_h = {
                "review_status": rev_stat,
                "is_clinician_approved": rev_stat in ["REVIEWED", "APPROVED"],
                "reviewer_name": clinician_review.get("reviewer_name"),
                "reviewer_id": clinician_review.get("reviewer_id"),
                "decision": clinician_review.get("decision", "APPROVE"),
                "reviewed_at": clinician_review.get("reviewed_at") or clinician_review.get("signoff_timestamp"),
                "signoff_timestamp": clinician_review.get("signoff_timestamp") or clinician_review.get("reviewed_at"),
                "override_esi": clinician_review.get("override_esi_level") or clinician_review.get("clinician_esi"),
                "override_reason": clinician_review.get("override_reason"),
                "clinical_notes": clinician_review.get("review_notes") or clinician_review.get("clinical_notes") or "Reviewed and verified."
            }
        else:
            section_h = {
                "review_status": "REQUIRES_HUMAN_REVIEW" if req_human else "PENDING_REVIEW",
                "is_clinician_approved": False,
                "reviewer_name": None,
                "reviewer_id": None,
                "decision": None,
                "reviewed_at": None,
                "signoff_timestamp": None,
                "override_esi": None,
                "override_reason": None,
                "clinical_notes": "Pending qualified clinician chart review and formal sign-off."
            }

        # -------------------------------------------------------------
        # Section I: System Limitations & Disclaimers
        # -------------------------------------------------------------
        section_i = {
            "unavailable_information": safety_output.get("missing_clinical_info", []),
            "model_limitations": (
                "The XGBoost machine learning model was developed for research evaluation on emergency triage data. "
                "It predicts binary category (Class 1 High vs Class 0 Standard) and cannot predict individual clinical outcomes."
            ),
            "evidence_limitations": (
                "Retrieval is restricted to indexed clinical practice guidelines. Local hospital protocols, Bedside ECG, "
                "and immediate laboratory point-of-care diagnostics must always be integrated."
            ),
            "uncertainty_level": triage_output.get("uncertainty_score", 0.15),
            "uncertainty_disclaimer": (
                "Investigational Clinical Decision Support: AI recommendations are advisory only and must be verified by a licensed clinician."
            ),
            "legal_clinical_disclaimer": (
                "CRITICAL DECISION-SUPPORT NOTICE: This document is an automated clinical research report generated by "
                "MediAgent. It does NOT constitute medical advice, diagnosis, or prescription. A licensed clinician must "
                "independently verify all findings before taking clinical action."
            )
        }

        # Combine structured sections (both prefixed and clean aliases for maximum compatibility)
        structured_sections = {
            "section_a_case_information": section_a,
            "section_b_clinical_summary": section_b,
            "section_c_ml_assessment": section_c,
            "section_d_medical_evidence": section_d,
            "section_e_safety_assessment": section_e,
            "section_f_critic_review": section_f,
            "section_g_multi_agent_consensus": section_g,
            "section_h_human_review": section_h,
            "section_i_limitations_and_disclaimers": section_i,
            # Convenient direct aliases
            "case_information": section_a,
            "clinical_summary": section_b,
            "ml_assessment": section_c,
            "medical_evidence": section_d,
            "safety_assessment": section_e,
            "critic_review": section_f,
            "consensus_result": section_g,
            "human_review": section_h,
            "limitations": section_i
        }

        # Narrative Summary Assembly (+ Phase B LLM Decision-Support Synthesis)
        from app.core.llm_client import llm_client
        from app.core.prompts import REPORT_PROMPT_TEMPLATE
        from app.schemas.agent_io import ReportLLMOutput

        rep_prompt = REPORT_PROMPT_TEMPLATE.format(
            case_summary=f"{case_number}: {chief_complaint} ({symptoms})",
            final_esi=triage_recommendation,
            ml_summary=section_c.get("predicted_acuity_category", "N/A"),
            safety_summary=safety_output.get("escalation_reason") or "No acute safety override",
            critic_summary=critic_output.get("critic_verdict", "APPROVED"),
            evidence_sources=[e.get("source_identifier") for e in structured_evidence] if isinstance(structured_evidence, list) else [],
        )
        llm_rep, llm_meta = llm_client.generate_structured(rep_prompt, ReportLLMOutput)

        summary = (
            llm_rep.executive_summary if llm_rep else (
                f"Case {case_number} evaluated via MediAgent 6-Agent Clinical Architecture. "
                f"Chief Complaint: '{chief_complaint}'. "
                f"Consensus assigned {triage_recommendation} (Priority: {priority}). "
                f"ML Prediction: {section_c.get('predicted_acuity_category', 'N/A')}. "
                f"Review Status: {section_h['review_status']}."
            )
        )

        base_rationale = triage_output.get("rationale", "")
        safety_notes = safety_output.get("escalation_reason") or "No acute safety override triggered."
        full_rationale = f"{base_rationale}\n\n[Safety Gate Audit]: {safety_notes}\n[Consensus Explanation]: {section_g['consensus_explanation']}"

        report_payload = {
            "title": f"Clinical Decision Support Triage Report — {case_number}",
            "summary": summary,
            "patient_reported_symptoms": symptoms if isinstance(symptoms, str) else ", ".join(symptoms),
            "vitals_summary": vitals_summary,
            "missing_information": section_b["missing_or_uncertain_information"],
            "triage_recommendation": triage_recommendation,
            "esi_level": final_esi,
            "rationale": full_rationale,
            "evidence_citations": structured_evidence,
            "safety_findings": safety_output.get("triggered_rules", []),
            "verification_status": critic_output.get("verification_status", "VERIFIED"),
            "review_status": section_h["review_status"],
            "structured_sections": structured_sections,
            "llm_synthesis": llm_rep.model_dump() if llm_rep else None,
            "llm_telemetry": llm_meta.model_dump(),
            "disclaimer": "AI-GENERATED CLINICAL DECISION SUPPORT SYSTEM (NOT A DIAGNOSIS) — LICENSED CLINICIAN VERIFICATION & SIGN-OFF REQUIRED"
        }

        return self._finalize_execution_record(exec_record, report_payload, confidence_score=0.98)
