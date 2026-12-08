import time
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional
from sqlalchemy.orm import Session

from app.agents.intake_agent import IntakeAgent
from app.agents.triage_agent import TriageAgent
from app.agents.safety_agent import SafetyAgent
from app.agents.evidence_agent import EvidenceAgent
from app.agents.critic_agent import CriticAgent
from app.agents.report_agent import ReportAgent
from app.workflows.consensus_engine import MultiAgentConsensusEngine

from app.models.domain import Case, AgentExecution, Report, AuditEvent
from app.retrieval.vector_store import vector_store

class MultiAgentOrchestrator:
    """
    LangGraph / State Machine Orchestrator for MediAgent Workflow.
    Sequence:
    Patient Intake -> Schema Extraction (Agent A) -> Vector Evidence Retrieval (Agent D)
    -> Triage Acuity Assessment (Agent B) -> Deterministic Safety Rules Gate (Agent C)
    -> Critic & Citation Verification Audit (Agent E) -> Report Draft Synthesis (Agent F)
    -> Database Audit Logging & Review Queue Assignment
    """
    def __init__(self):
        self.agent_a = IntakeAgent()
        self.agent_b = TriageAgent()
        self.agent_c = SafetyAgent()
        self.agent_d = EvidenceAgent()
        self.agent_e = CriticAgent()
        self.agent_f = ReportAgent()

    def run_case_workflow(self, case_id: str, db: Session) -> Dict[str, Any]:
        case = db.query(Case).filter(Case.id == case_id).first()
        if not case:
            raise ValueError(f"Case with ID {case_id} not found.")

        # Update case status
        case.status = "IN_PROGRESS"
        db.commit()

        # Audit Event: Workflow Initiated
        audit_init = AuditEvent(
            case_id=case.id,
            event_type="WORKFLOW_STARTED",
            actor="MultiAgentOrchestrator",
            description=f"Initiated 6-agent triage & evidence retrieval workflow for case {case.case_number}."
        )
        db.add(audit_init)
        db.commit()

        case_dict = {
            "case_number": case.case_number,
            "chief_complaint": case.chief_complaint,
            "symptoms": case.symptoms,
            "onset_duration": case.onset_duration,
            "severity": case.severity,
            "symptom_progression": case.symptom_progression,
            "medical_history": case.medical_history,
            "medications": case.medications,
            "allergies": case.allergies,
            "vitals": case.vitals or {}
        }

        execution_logs: List[Dict[str, Any]] = []

        # STEP 1: Agent A — Intake & Fact Extraction
        res_a = self.agent_a.run(case_dict)
        self._record_execution(db, case.id, res_a)
        execution_logs.append(res_a)
        intake_output = res_a["output_payload"]

        # Save extracted facts and missing facts to Case
        case.extracted_facts = intake_output.get("extracted_facts")
        case.missing_facts = intake_output.get("missing_facts")
        db.commit()

        # STEP 2: Agent D — Medical Evidence Retrieval
        res_d = self.agent_d.run(case.chief_complaint, case.symptoms, db_session=db)
        self._record_execution(db, case.id, res_d)
        execution_logs.append(res_d)
        evidence_items = res_d["output_payload"].get("evidence_items", [])

        # STEP 3: Agent B — Triage Acuity Support
        res_b = self.agent_b.run(case_dict, evidence_items)
        self._record_execution(db, case.id, res_b)
        execution_logs.append(res_b)
        triage_output = res_b["output_payload"]

        # STEP 4: Agent C — Safety & Red-Flag Gate
        proposed_esi = triage_output.get("recommended_esi", 3)
        res_c = self.agent_c.run(
            case_dict,
            proposed_esi,
            evidence_items=evidence_items,
            evidence_status=res_d["output_payload"].get("retrieval_status", "SUFFICIENT")
        )
        self._record_execution(db, case.id, res_c)
        execution_logs.append(res_c)
        safety_output = res_c["output_payload"]

        # Save safety flags to Case
        case.safety_flags = safety_output.get("triggered_rules")
        final_esi = safety_output.get("final_safe_esi", proposed_esi)
        case.esi_level = final_esi

        if safety_output.get("requires_escalation"):
            case.priority = "HIGH" if final_esi == 2 else ("EMERGENCY" if final_esi == 1 else "MEDIUM")
            if final_esi == 1:
                audit_esc = AuditEvent(
                    case_id=case.id,
                    event_type="SAFETY_GATE_ESCALATION",
                    actor="Agent C — Safety & Red-Flag Agent",
                    description=f"CRITICAL SAFETY GATE TRIGGERED: ESI Level 1 immediate resuscitation rule enforced.",
                    event_data=safety_output
                )
                db.add(audit_esc)

        db.commit()

        # STEP 5: Agent E — Critic & Verification
        ml_prediction = triage_output.get("ml_model_prediction")
        res_e = self.agent_e.run(
            case_dict,
            triage_output,
            safety_output,
            evidence_items,
            ml_prediction=ml_prediction
        )
        self._record_execution(db, case.id, res_e)
        execution_logs.append(res_e)
        critic_output = res_e["output_payload"]

        # STEP 5.5: Multi-Agent Consensus Evaluation
        consensus_result = MultiAgentConsensusEngine.evaluate(
            case_id=case.id,
            case_number=case.case_number,
            intake_output=intake_output,
            evidence_output=res_d["output_payload"],
            triage_output=triage_output,
            safety_output=safety_output,
            critic_output=critic_output,
            ml_prediction=ml_prediction
        )

        # Audit Event: Consensus Evaluated
        audit_consensus = AuditEvent(
            case_id=case.id,
            event_type="CONSENSUS_EVALUATED",
            actor="MultiAgentConsensusEngine",
            description=(
                f"Consensus status: {consensus_result['consensus_status']} "
                f"(ESI {consensus_result['final_recommended_esi']}, "
                f"Requires Human Review: {consensus_result['requires_human_review']})."
            ),
            event_data=consensus_result
        )
        db.add(audit_consensus)

        # Update case status based on consensus hierarchy
        if consensus_result["consensus_status"] == "INSUFFICIENT_DATA":
            case.status = "INSUFFICIENT_INFORMATION"
        elif consensus_result["requires_human_review"]:
            case.status = "REQUIRES_HUMAN_REVIEW"
        else:
            case.status = "PENDING_REVIEW"

        db.commit()

        # STEP 6: Agent F — Clinical Report Generation
        res_f = self.agent_f.run(
            case_dict,
            intake_output,
            triage_output,
            safety_output,
            critic_output,
            evidence_items,
            consensus_result=consensus_result
        )
        self._record_execution(db, case.id, res_f)
        execution_logs.append(res_f)
        report_output = res_f["output_payload"]

        # Attach consensus data to report safety findings
        report_safety = report_output.get("safety_findings") or []
        if isinstance(report_safety, list):
            report_safety.append({
                "consensus_status": consensus_result["consensus_status"],
                "explanation": consensus_result["explanation"],
                "requires_human_review": consensus_result["requires_human_review"],
                "escalation_reasons": consensus_result["escalation_reasons"]
            })

        # Create or Update Report in DB
        existing_report = db.query(Report).filter(Report.case_id == case.id).order_by(Report.version.desc()).first()
        new_version = (existing_report.version + 1) if existing_report else 1

        report = Report(
            case_id=case.id,
            version=new_version,
            title=report_output["title"],
            summary=report_output["summary"],
            patient_reported_symptoms=report_output["patient_reported_symptoms"],
            vitals_summary=report_output["vitals_summary"],
            missing_information=report_output["missing_information"],
            triage_recommendation=report_output["triage_recommendation"],
            esi_level=final_esi,
            rationale=report_output["rationale"],
            evidence_citations=report_output["evidence_citations"],
            safety_findings=report_safety,
            verification_status=report_output["verification_status"],
            review_status="REQUIRES_HUMAN_REVIEW" if consensus_result["requires_human_review"] else "PENDING_REVIEW",
            structured_sections=report_output.get("structured_sections")
        )
        db.add(report)
        db.commit()

        # Audit Event: Report Drafted
        audit_report = AuditEvent(
            case_id=case.id,
            event_type="REPORT_DRAFTED",
            actor="Agent F — Report Agent",
            description=f"Generated version {new_version} draft clinical report for case {case.case_number} with verification status {report_output['verification_status']}."
        )
        db.add(audit_report)
        db.commit()

        # Aggregate LLM telemetry across all agent steps
        llm_steps = [
            log["output_payload"]["llm_telemetry"]
            for log in execution_logs
            if isinstance(log.get("output_payload"), dict) and log["output_payload"].get("llm_telemetry")
        ]
        llm_usage_summary = {
            "total_calls": len(llm_steps),
            "live_llm_calls": sum(1 for s in llm_steps if s.get("mode") == "LIVE_LLM"),
            "fallback_calls": sum(1 for s in llm_steps if s.get("mode") == "DETERMINISTIC_FALLBACK"),
            "total_tokens": sum(s.get("total_tokens", 0) for s in llm_steps),
            "total_latency_ms": round(sum(s.get("latency_ms", 0.0) for s in llm_steps), 2),
            "total_estimated_cost_usd": round(sum(s.get("estimated_cost_usd", 0.0) for s in llm_steps), 6),
        }

        return {
            "case_id": case.id,
            "case_number": case.case_number,
            "status": case.status,
            "esi_level": final_esi,
            "report_id": report.id,
            "verification_status": report.verification_status,
            "consensus_result": consensus_result,
            "llm_usage_summary": llm_usage_summary,
            "execution_logs": execution_logs
        }

    def _record_execution(self, db: Session, case_id: str, rec: Dict[str, Any]):
        exec_db = AgentExecution(
            case_id=case_id,
            agent_name=rec["agent_name"],
            step_name=rec["step_name"],
            status=rec["status"],
            start_time=rec["start_time"],
            end_time=rec["end_time"],
            duration_ms=rec["duration_ms"],
            input_payload=rec["input_payload"],
            output_payload=rec["output_payload"],
            confidence_score=rec["confidence_score"],
            error_message=rec["error_message"]
        )
        db.add(exec_db)
        db.commit()

orchestrator = MultiAgentOrchestrator()
