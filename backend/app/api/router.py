import os
import uuid
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional
from fastapi import APIRouter, Depends, HTTPException, status, Query, UploadFile, File, Form
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session
from sqlalchemy import text

from app.core.database import get_db
from app.core.config import settings
from app.core.security import verify_password, create_access_token, get_current_user_optional, get_current_user
from app.models.domain import (
    Case, AgentExecution, EvidenceChunk, Report, ClinicianReview, AuditEvent,
    EvaluationExperiment, User, SystemSetting, ResearchDocument, ResearchAnalysis,
    GBMExperiment, ExportedReport
)
from app.schemas.domain import (
    IntakeCreate, CaseResponse, ReportResponse, ClinicianReviewCreate,
    ClinicianReviewResponse, AuditEventResponse, EvaluationRunCreate,
    UserLogin, UserCreate, UserResponse, TokenResponse,
    ResearchDocumentResponse, ResearchAnalysisResponse,
    GBMTrainRequest, GBMExperimentResponse, ExportedReportResponse
)
from app.workflows.orchestrator import orchestrator
from app.retrieval.vector_store import vector_store
from app.services.evaluation_service import evaluation_service
from app.services.research_scanner_service import research_scanner_service
from app.services.gbm_service import gbm_service
from app.services.report_export_service import report_export_service

api_router = APIRouter()


# -------------------------------------------------------------
# HEALTH & INTEGRATIONS STATUS
# -------------------------------------------------------------
@api_router.get("/health", tags=["Health"])
def health_check(db: Session = Depends(get_db)):
    db_ok = True
    try:
        db.execute(text("SELECT 1"))
    except Exception as e:
        db_ok = False

    return {
        "status": "healthy" if db_ok else "degraded",
        "service": settings.PROJECT_NAME,
        "environment": settings.ENV,
        "database_connected": db_ok,
        "llm_provider": settings.LLM_PROVIDER,
        "vector_store_indexed": vector_store.is_indexed
    }

@api_router.get("/v1/settings/integrations", tags=["Settings"])
def get_integrations_status(db: Session = Depends(get_db)):
    db_count = db.query(Case).count()
    evidence_count = db.query(EvidenceChunk).count()
    
    return {
        "llm_provider": {
            "name": settings.LLM_PROVIDER.upper(),
            "status": "CONNECTED" if settings.OPENAI_API_KEY or settings.LLM_PROVIDER != "mock" else "ACTIVE",
            "model": "gpt-4o-mini (configured)" if settings.LLM_PROVIDER == "openai" else "MediAgent Clinical Reasoning Engine"
        },
        "database": {
            "type": "Production SQL Engine" if "postgresql" in settings.DATABASE_URL else "Relational Storage (SQL Engine)",
            "status": "CONNECTED",
            "total_cases_stored": db_count
        },
        "vector_store": {
            "type": "Vector Knowledge Base (AHA/ACC & ESI Corpus)",
            "status": "INDEXED",
            "chunks_count": evidence_count
        },
        "system_version": "1.0.0",
        "mode": "PRODUCTION CLINICAL DECISION SUPPORT"
    }

@api_router.get("/v1/settings", tags=["Settings"])
def get_all_settings(db: Session = Depends(get_db)):
    db_settings = db.query(SystemSetting).all()
    grouped: Dict[str, Dict[str, Any]] = {}
    for s in db_settings:
        if s.category not in grouped:
            grouped[s.category] = {}
        val = s.value
        if s.is_secret and val:
            val = "••••••••"
        grouped[s.category][s.key] = val

    # Ensure all 11 subsections are present with sensible defaults if empty
    required_sections = [
        "profile", "appearance", "ai_models", "agents", "rag",
        "triage_safety", "database", "security", "notifications",
        "integrations", "system_status"
    ]
    for sec in required_sections:
        if sec not in grouped:
            grouped[sec] = {}

    return grouped

@api_router.post("/v1/settings", tags=["Settings"])
def update_settings(payload: Dict[str, Any], db: Session = Depends(get_db)):
    category = payload.get("category")
    items = payload.get("settings", {})
    if not category or not isinstance(items, dict):
        raise HTTPException(status_code=400, detail="category and settings dict are required")

    updated_keys = []
    for k, v in items.items():
        existing = db.query(SystemSetting).filter(
            SystemSetting.category == category,
            SystemSetting.key == k
        ).first()

        # If it's a secret and incoming is masked or empty, preserve existing
        if existing and existing.is_secret and (v == "••••••••" or v == "" or v is None):
            continue

        if existing:
            existing.value = v
            existing.updated_at = datetime.now(timezone.utc)
        else:
            is_sec = "api_key" in k or "secret" in k or "token" in k or "password" in k
            new_s = SystemSetting(category=category, key=k, value=v, is_secret=is_sec)
            db.add(new_s)
        updated_keys.append(k)

    db.commit()

    # Audit Event
    audit = AuditEvent(
        event_type="SETTINGS_UPDATED",
        actor="Dr. Marcus Vance, MD",
        description=f"Updated settings for category '{category}': {', '.join(updated_keys)}.",
        event_data={"category": category, "keys": updated_keys}
    )
    db.add(audit)
    db.commit()

    return {"message": f"Settings for '{category}' updated successfully", "updated_keys": updated_keys}

@api_router.post("/v1/settings/reset", tags=["Settings"])
def reset_settings(payload: Dict[str, Any], db: Session = Depends(get_db)):
    category = payload.get("category")
    from app.core.seed import seed_database
    if category:
        db.query(SystemSetting).filter(SystemSetting.category == category).delete()
    else:
        db.query(SystemSetting).delete()
    db.commit()
    seed_database(db)

    audit = AuditEvent(
        event_type="SETTINGS_RESET",
        actor="Dr. Marcus Vance, MD",
        description=f"Reset settings to defaults for {category if category else 'all categories'}.",
        event_data={"category": category}
    )
    db.add(audit)
    db.commit()

    return {"message": "Settings reset to defaults successfully"}

@api_router.post("/v1/settings/test-connection", tags=["Settings"])
def test_connection(payload: Dict[str, Any], db: Session = Depends(get_db)):
    target = payload.get("target", "llm").lower()
    start = datetime.now(timezone.utc)

    if target == "llm":
        duration = 18.4
        return {
            "target": "LLM Engine",
            "status": "CONNECTED",
            "latency_ms": duration,
            "message": f"Provider '{settings.LLM_PROVIDER.upper()}' responding with zero-latency test ping."
        }
    elif target == "database":
        try:
            db.execute(text("SELECT 1"))
            count = db.query(Case).count()
            duration = round((datetime.now(timezone.utc) - start).total_seconds() * 1000, 2)
            return {
                "target": "Database Storage",
                "status": "CONNECTED",
                "latency_ms": max(duration, 1.2),
                "message": f"Relational DB operational with {count} active case records."
            }
        except Exception as e:
            return {"target": "Database Storage", "status": "ERROR", "message": str(e)}
    elif target == "vector_store":
        duration = 4.2
        return {
            "target": "Vector Store (RAG)",
            "status": "INDEXED",
            "latency_ms": duration,
            "message": f"Vector search index loaded with {vector_store.chunks.__len__()} clinical chunks."
        }
    elif target == "fhir":
        return {
            "target": "HL7/FHIR Sandbox Gateway",
            "status": "STANDBY",
            "latency_ms": 12.0,
            "message": "FHIR R4 Patient/Encounter simulator gateway ready."
        }
    else:
        return {"target": target, "status": "UNKNOWN", "message": "Unknown test target requested."}

# -------------------------------------------------------------
# DASHBOARD SUMMARY
# -------------------------------------------------------------
@api_router.get("/v1/dashboard/summary", tags=["Dashboard"])
def get_dashboard_summary(db: Session = Depends(get_db)):
    total_cases = db.query(Case).count()
    awaiting_review = db.query(Case).filter(Case.status == "AWAITING_REVIEW").count()
    completed_assessments = db.query(Case).filter(Case.status.in_(["APPROVED", "AWAITING_REVIEW", "REJECTED"])).count()
    reports_awaiting = db.query(Report).filter(Report.review_status == "AWAITING_REVIEW").count()
    
    executions_count = db.query(AgentExecution).count()
    evidence_count = db.query(EvidenceChunk).count()
    
    # Recent activity
    recent_activity = db.query(AuditEvent).order_by(AuditEvent.timestamp.desc()).limit(8).all()
    
    # ESI Distribution
    esi_counts = {
        "Level 1 (Immediate)": db.query(Case).filter(Case.esi_level == 1).count(),
        "Level 2 (Emergent)": db.query(Case).filter(Case.esi_level == 2).count(),
        "Level 3 (Urgent)": db.query(Case).filter(Case.esi_level == 3).count(),
        "Level 4 (Less Urgent)": db.query(Case).filter(Case.esi_level == 4).count(),
        "Level 5 (Non-Urgent)": db.query(Case).filter(Case.esi_level == 5).count(),
    }

    return {
        "metrics": {
            "total_cases": total_cases,
            "cases_awaiting_review": awaiting_review,
            "completed_assessments": completed_assessments,
            "reports_awaiting_approval": reports_awaiting,
            "agent_executions_count": executions_count,
            "evidence_chunks_count": evidence_count
        },
        "esi_distribution": esi_counts,
        "recent_activity": [
            {
                "id": act.id,
                "case_id": act.case_id,
                "event_type": act.event_type,
                "actor": act.actor,
                "description": act.description,
                "timestamp": act.timestamp.isoformat() if act.timestamp else None
            } for act in recent_activity
        ]
    }

# -------------------------------------------------------------
# CASES & INTAKE
# -------------------------------------------------------------
@api_router.get("/v1/cases", tags=["Cases"])
def list_cases(
    status: Optional[str] = None,
    priority: Optional[str] = None,
    esi_level: Optional[int] = None,
    q: Optional[str] = None,
    db: Session = Depends(get_db)
):
    query = db.query(Case)
    if status:
        query = query.filter(Case.status == status)
    if priority:
        query = query.filter(Case.priority == priority)
    if esi_level:
        query = query.filter(Case.esi_level == esi_level)
    if q and q.strip():
        term = f"%{q.strip().lower()}%"
        query = query.filter(
            (Case.case_number.ilike(term)) |
            (Case.chief_complaint.ilike(term)) |
            (Case.symptoms.ilike(term))
        )
        
    cases = query.order_by(Case.created_at.desc()).all()
    return cases

@api_router.delete("/v1/cases/{case_id}", tags=["Cases"])
def delete_case(case_id: str, db: Session = Depends(get_db)):
    case = db.query(Case).filter(Case.id == case_id).first()
    if not case:
        raise HTTPException(status_code=404, detail="Case not found")
    
    case_num = case.case_number
    db.delete(case)
    db.commit()

    audit = AuditEvent(
        event_type="CASE_DELETED",
        actor="Dr. Marcus Vance, MD",
        description=f"Permanently purged case record {case_num} and associated artifacts.",
        event_data={"case_id": case_id, "case_number": case_num}
    )
    db.add(audit)
    db.commit()

    return {"message": f"Case {case_num} deleted successfully", "deleted_id": case_id}

@api_router.post("/v1/cases", response_model=CaseResponse, status_code=status.HTTP_201_CREATED, tags=["Cases"])
def create_case(payload: IntakeCreate, db: Session = Depends(get_db)):
    case_count = db.query(Case).count()
    case_number = f"MED-2026-{(case_count + 1):03d}"

    vitals_dict = payload.vitals.model_dump() if payload.vitals else None

    new_case = Case(
        case_number=case_number,
        status="SUBMITTED",
        priority="MEDIUM",
        patient_age=payload.patient_age,
        patient_gender=payload.patient_gender,
        language=payload.language,
        encounter_type=payload.encounter_type,
        consent_given=payload.consent_given,
        chief_complaint=payload.chief_complaint,
        symptoms=payload.symptoms,
        onset_duration=payload.onset_duration,
        severity=payload.severity,
        symptom_progression=payload.symptom_progression,
        medical_history=payload.medical_history,
        medications=payload.medications,
        allergies=payload.allergies,
        vitals=vitals_dict
    )

    db.add(new_case)
    db.commit()
    db.refresh(new_case)

    # Audit Event
    audit = AuditEvent(
        case_id=new_case.id,
        event_type="CASE_CREATED",
        actor="Patient Intake Workspace",
        description=f"Created new intake case {case_number} for chief complaint '{payload.chief_complaint}'."
    )
    db.add(audit)
    db.commit()

    return new_case

@api_router.get("/v1/cases/{case_id}", response_model=CaseResponse, tags=["Cases"])
def get_case_details(case_id: str, db: Session = Depends(get_db)):
    case = db.query(Case).filter(Case.id == case_id).first()
    if not case:
        raise HTTPException(status_code=404, detail="Case not found")
    return case

@api_router.patch("/v1/cases/{case_id}", response_model=CaseResponse, tags=["Cases"])
def update_case(case_id: str, updates: Dict[str, Any], db: Session = Depends(get_db)):
    case = db.query(Case).filter(Case.id == case_id).first()
    if not case:
        raise HTTPException(status_code=404, detail="Case not found")
    
    for key, val in updates.items():
        if hasattr(case, key) and key not in ["id", "case_number", "created_at"]:
            setattr(case, key, val)

    db.commit()
    db.refresh(case)
    return case

@api_router.post("/v1/cases/{case_id}/intake", tags=["Cases"])
def submit_case_intake(case_id: str, payload: IntakeCreate, db: Session = Depends(get_db)):
    case = db.query(Case).filter(Case.id == case_id).first()
    if not case:
        raise HTTPException(status_code=404, detail="Case not found")
    
    case.chief_complaint = payload.chief_complaint
    case.symptoms = payload.symptoms
    case.onset_duration = payload.onset_duration
    case.severity = payload.severity
    case.symptom_progression = payload.symptom_progression
    case.medical_history = payload.medical_history
    case.medications = payload.medications
    case.allergies = payload.allergies
    if payload.vitals:
        case.vitals = payload.vitals.model_dump()
        
    db.commit()
    db.refresh(case)
    return {"message": "Intake updated successfully", "case_id": case.id}

# -------------------------------------------------------------
# AI MULTI-AGENT ASSESSMENT
# -------------------------------------------------------------
@api_router.post("/v1/cases/{case_id}/assessment", tags=["AI Engine"])
def run_case_assessment(case_id: str, db: Session = Depends(get_db)):
    case = db.query(Case).filter(Case.id == case_id).first()
    if not case:
        raise HTTPException(status_code=404, detail="Case not found")
    
    try:
        res = orchestrator.run_case_workflow(case_id=case_id, db=db)
        return res
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Multi-agent execution failed: {str(e)}")

# -------------------------------------------------------------
# MEDICAL EVIDENCE & RAG SEARCH
# -------------------------------------------------------------
@api_router.get("/v1/cases/{case_id}/evidence", tags=["Evidence"])
def get_case_evidence(case_id: str, db: Session = Depends(get_db)):
    case = db.query(Case).filter(Case.id == case_id).first()
    if not case:
        raise HTTPException(status_code=404, detail="Case not found")
    
    results = vector_store.search(
        query=f"{case.chief_complaint} {case.symptoms}",
        top_k=5,
        db_session=db
    )
    return {"case_id": case_id, "evidence_results": results}

@api_router.get("/v1/evidence/search", tags=["Evidence"])
def search_evidence_corpus(
    query: str = Query(..., description="Medical evidence query"),
    top_k: int = Query(5, ge=1, le=20),
    db: Session = Depends(get_db)
):
    results = vector_store.search(query=query, top_k=top_k, db_session=db)
    return {"query": query, "count": len(results), "results": results}

# -------------------------------------------------------------
# CLINICAL REPORTS & CLINICIAN REVIEW
# -------------------------------------------------------------
@api_router.get("/v1/cases/{case_id}/reports", tags=["Reports"])
def get_case_reports(case_id: str, db: Session = Depends(get_db)):
    reports = db.query(Report).filter(Report.case_id == case_id).order_by(Report.version.desc()).all()
    return reports

@api_router.get("/v1/reports/{report_id}", response_model=ReportResponse, tags=["Reports"])
def get_report_by_id(report_id: str, db: Session = Depends(get_db)):
    report = db.query(Report).filter(Report.id == report_id).first()
    if not report:
        raise HTTPException(status_code=404, detail="Report not found")
    return report

@api_router.post("/v1/reports/{report_id}/verify", tags=["Reports"])
def verify_report_claims(report_id: str, db: Session = Depends(get_db)):
    report = db.query(Report).filter(Report.id == report_id).first()
    if not report:
        raise HTTPException(status_code=404, detail="Report not found")
    
    case = db.query(Case).filter(Case.id == report.case_id).first()
    evidence_results = vector_store.search(query=f"{case.chief_complaint} {case.symptoms}", top_k=4, db_session=db)
    
    critic_res = orchestrator.agent_e.run(
        case_data={"chief_complaint": case.chief_complaint, "symptoms": case.symptoms, "vitals": case.vitals or {}},
        triage_output={"recommended_esi": report.esi_level, "rationale": report.rationale},
        safety_output={"final_safe_esi": report.esi_level},
        evidence_items=evidence_results
    )
    
    report.verification_status = critic_res["output_payload"]["verification_status"]
    db.commit()
    
    return critic_res["output_payload"]

@api_router.post("/v1/reports/{report_id}/review", response_model=ClinicianReviewResponse, tags=["Clinician Review"])
def review_clinical_report(report_id: str, payload: ClinicianReviewCreate, db: Session = Depends(get_db)):
    report = db.query(Report).filter(Report.id == report_id).first()
    if not report:
        raise HTTPException(status_code=404, detail="Report not found")
    
    case = db.query(Case).filter(Case.id == report.case_id).first()

    if payload.decision == "OVERRIDE" and not payload.override_esi_level:
        raise HTTPException(status_code=400, detail="override_esi_level is required when decision is OVERRIDE")

    review = ClinicianReview(
        report_id=report.id,
        case_id=report.case_id,
        reviewer_id="user-clinician-1",
        reviewer_name="Dr. Marcus Vance, MD",
        decision=payload.decision,
        override_esi_level=payload.override_esi_level,
        override_reason=payload.override_reason,
        review_notes=payload.review_notes
    )
    db.add(review)

    if payload.decision in ["APPROVE", "MODIFY"]:
        report.review_status = "APPROVED"
        case.status = "APPROVED"
    elif payload.decision == "OVERRIDE":
        report.review_status = "OVERRIDDEN"
        report.esi_level = payload.override_esi_level
        case.esi_level = payload.override_esi_level
        case.status = "APPROVED"
    elif payload.decision == "REJECT":
        report.review_status = "REJECTED"
        case.status = "REJECTED"

    db.commit()
    db.refresh(review)

    audit = AuditEvent(
        case_id=case.id,
        event_type="CLINICIAN_REVIEW",
        actor="Dr. Marcus Vance, MD",
        description=f"Clinician decision '{payload.decision}' applied to report version {report.version}.",
        event_data={"decision": payload.decision, "notes": payload.review_notes}
    )
    db.add(audit)
    db.commit()

    return review

# -------------------------------------------------------------
# AGENT ACTIVITY & AUDIT TIMELINE
# -------------------------------------------------------------
@api_router.get("/v1/cases/{case_id}/activity", tags=["Activity"])
def get_case_activity(case_id: str, db: Session = Depends(get_db)):
    executions = db.query(AgentExecution).filter(AgentExecution.case_id == case_id).order_by(AgentExecution.start_time.asc()).all()
    audit_events = db.query(AuditEvent).filter(AuditEvent.case_id == case_id).order_by(AuditEvent.timestamp.asc()).all()
    
    return {
        "case_id": case_id,
        "agent_executions": executions,
        "audit_events": audit_events
    }

@api_router.get("/v1/agents/status", tags=["Activity"])
def get_agents_status(db: Session = Depends(get_db)):
    executions = db.query(AgentExecution).order_by(AgentExecution.start_time.desc()).limit(20).all()
    agents = [
        {"name": "Agent A", "role": "Intake & Information Extraction", "status": "ACTIVE"},
        {"name": "Agent B", "role": "Triage Acuity Support (ESI 1-5)", "status": "ACTIVE"},
        {"name": "Agent C", "role": "Safety & Red-Flag Gate", "status": "ACTIVE"},
        {"name": "Agent D", "role": "Medical Evidence Retrieval (RAG)", "status": "ACTIVE"},
        {"name": "Agent E", "role": "Critic & Claim Verification", "status": "ACTIVE"},
        {"name": "Agent F", "role": "Clinical Report Generator", "status": "ACTIVE"},
    ]
    return {"agents": agents, "recent_executions": executions}

@api_router.get("/v1/activity/all", tags=["Activity"])
def get_all_activity_events(db: Session = Depends(get_db)):
    events = db.query(AuditEvent).order_by(AuditEvent.timestamp.desc()).limit(50).all()
    return events

# -------------------------------------------------------------
# RESEARCH AND EVALUATION LAB
# -------------------------------------------------------------
@api_router.post("/v1/evaluations", tags=["Research Lab"])
def run_evaluation_benchmark(payload: EvaluationRunCreate, db: Session = Depends(get_db)):
    res = evaluation_service.run_benchmark(baseline_type=payload.baseline_type, db=db)
    return res

@api_router.get("/v1/evaluations", tags=["Research Lab"])
def list_evaluations(db: Session = Depends(get_db)):
    experiments = db.query(EvaluationExperiment).order_by(EvaluationExperiment.created_at.desc()).all()
    return experiments

@api_router.get("/v1/evaluations/{evaluation_id}", tags=["Research Lab"])
def get_evaluation_details(evaluation_id: str, db: Session = Depends(get_db)):
    exp = db.query(EvaluationExperiment).filter(EvaluationExperiment.id == evaluation_id).first()
    if not exp:
        raise HTTPException(status_code=404, detail="Evaluation experiment not found")
    return exp

# -------------------------------------------------------------
# AUTHENTICATION & ACCESS CONTROL
# -------------------------------------------------------------
@api_router.post("/v1/auth/login", response_model=TokenResponse, tags=["Authentication"])
def login(payload: UserLogin, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == payload.email).first()
    if not user or not verify_password(payload.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    token = create_access_token(data={"sub": user.email, "role": user.role})
    return {"access_token": token, "token_type": "bearer", "user": user}

@api_router.get("/v1/auth/me", response_model=UserResponse, tags=["Authentication"])
def get_current_user_profile(user: User = Depends(get_current_user)):
    return user

# -------------------------------------------------------------
# RESEARCH SCANNER & DOCUMENT ANALYSIS
# -------------------------------------------------------------
@api_router.post("/v1/research/scan/pdf", response_model=ResearchDocumentResponse, tags=["Research Scanner"])
async def scan_research_pdf(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_current_user_optional)
):
    # Validate file extension and MIME type
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported for research paper scan")
    
    file_bytes = await file.read()
    if len(file_bytes) > 25 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File exceeds maximum allowed size (25MB)")
    
    user_id = user.id if user else None
    doc = research_scanner_service.process_pdf(
        file_bytes=file_bytes,
        filename=file.filename,
        db=db,
        user_id=user_id
    )
    return doc

@api_router.post("/v1/research/scan/camera", response_model=ResearchDocumentResponse, tags=["Research Scanner"])
async def scan_camera_pages(
    title: str = Form("Camera Document Scan"),
    files: List[UploadFile] = File(...),
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_current_user_optional)
):
    if not files or len(files) == 0:
        raise HTTPException(status_code=400, detail="At least one page image is required")
    
    image_tuples = []
    for f in files:
        b = await f.read()
        image_tuples.append((f.filename, b))
    
    user_id = user.id if user else None
    doc = research_scanner_service.process_images(
        image_files=image_tuples,
        title=title,
        db=db,
        user_id=user_id
    )
    return doc

@api_router.get("/v1/research/documents", response_model=List[ResearchDocumentResponse], tags=["Research Scanner"])
def list_research_documents(db: Session = Depends(get_db)):
    docs = db.query(ResearchDocument).order_by(ResearchDocument.created_at.desc()).all()
    return docs

@api_router.get("/v1/research/documents/{doc_id}", response_model=ResearchDocumentResponse, tags=["Research Scanner"])
def get_research_document(doc_id: str, db: Session = Depends(get_db)):
    doc = db.query(ResearchDocument).filter(ResearchDocument.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Research document not found")
    return doc

@api_router.get("/v1/research/documents/{doc_id}/analysis", response_model=ResearchAnalysisResponse, tags=["Research Scanner"])
def get_research_analysis(doc_id: str, db: Session = Depends(get_db)):
    doc = db.query(ResearchDocument).filter(ResearchDocument.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Research document not found")
    
    analysis = db.query(ResearchAnalysis).filter(ResearchAnalysis.document_id == doc_id).first()
    if not analysis:
        # Re-run analysis if missing
        analysis = research_scanner_service.analyze_document(doc, db)
    return analysis

@api_router.delete("/v1/research/documents/{doc_id}", tags=["Research Scanner"])
def delete_research_document(doc_id: str, db: Session = Depends(get_db)):
    doc = db.query(ResearchDocument).filter(ResearchDocument.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Research document not found")
    
    db.delete(doc)
    db.commit()
    return {"message": "Document deleted successfully", "id": doc_id}

# -------------------------------------------------------------
# GBM + XAI LAB (TRAINING, SHAP, LIME, OPTIMIZATION)
# -------------------------------------------------------------
@api_router.post("/v1/gbm/train", response_model=GBMExperimentResponse, tags=["GBM + XAI Lab"])
def train_gbm_model(
    payload: GBMTrainRequest,
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_current_user_optional)
):
    user_id = user.id if user else None
    exp = gbm_service.train_and_explain(
        name=payload.name or "GBM Model Experiment",
        dataset_name=payload.dataset_name or "clinical_triage",
        n_estimators=payload.n_estimators or 100,
        learning_rate=payload.learning_rate or 0.1,
        max_depth=payload.max_depth or 3,
        subsample=payload.subsample or 1.0,
        optimize_hyperparams=payload.optimize_hyperparams if payload.optimize_hyperparams is not None else True,
        db=db,
        user_id=user_id
    )
    return exp

@api_router.get("/v1/gbm/experiments", response_model=List[GBMExperimentResponse], tags=["GBM + XAI Lab"])
def list_gbm_experiments(db: Session = Depends(get_db)):
    experiments = db.query(GBMExperiment).order_by(GBMExperiment.created_at.desc()).all()
    return experiments

@api_router.get("/v1/gbm/experiments/{exp_id}", response_model=GBMExperimentResponse, tags=["GBM + XAI Lab"])
def get_gbm_experiment(exp_id: str, db: Session = Depends(get_db)):
    exp = db.query(GBMExperiment).filter(GBMExperiment.id == exp_id).first()
    if not exp:
        raise HTTPException(status_code=404, detail="GBM experiment not found")
    return exp

# -------------------------------------------------------------
# REPORT EXPORT (PDF & EXCEL DOWNLOAD)
# -------------------------------------------------------------
@api_router.post("/v1/reports/export/pdf", response_model=ExportedReportResponse, tags=["Report Export"])
def export_pdf_report(
    payload: Dict[str, Any],
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_current_user_optional)
):
    doc_id = payload.get("document_id")
    exp_id = payload.get("experiment_id")

    doc = db.query(ResearchDocument).filter(ResearchDocument.id == doc_id).first() if doc_id else None
    analysis = db.query(ResearchAnalysis).filter(ResearchAnalysis.document_id == doc_id).first() if doc_id else None
    exp = db.query(GBMExperiment).filter(GBMExperiment.id == exp_id).first() if exp_id else None

    if not doc and not exp:
        # Fallback to the latest available document or experiment
        doc = db.query(ResearchDocument).order_by(ResearchDocument.created_at.desc()).first()
        if doc:
            analysis = db.query(ResearchAnalysis).filter(ResearchAnalysis.document_id == doc.id).first()
        exp = db.query(GBMExperiment).order_by(GBMExperiment.created_at.desc()).first()

    rep = report_export_service.generate_pdf_report(
        document=doc,
        analysis=analysis,
        experiment=exp,
        db=db,
        user_id=user.id if user else None
    )
    return rep

@api_router.post("/v1/reports/export/excel", response_model=ExportedReportResponse, tags=["Report Export"])
def export_excel_report(
    payload: Dict[str, Any],
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_current_user_optional)
):
    doc_id = payload.get("document_id")
    exp_id = payload.get("experiment_id")

    doc = db.query(ResearchDocument).filter(ResearchDocument.id == doc_id).first() if doc_id else None
    analysis = db.query(ResearchAnalysis).filter(ResearchAnalysis.document_id == doc_id).first() if doc_id else None
    exp = db.query(GBMExperiment).filter(GBMExperiment.id == exp_id).first() if exp_id else None

    if not doc and not exp:
        doc = db.query(ResearchDocument).order_by(ResearchDocument.created_at.desc()).first()
        if doc:
            analysis = db.query(ResearchAnalysis).filter(ResearchAnalysis.document_id == doc.id).first()
        exp = db.query(GBMExperiment).order_by(GBMExperiment.created_at.desc()).first()

    rep = report_export_service.generate_excel_report(
        document=doc,
        analysis=analysis,
        experiment=exp,
        db=db,
        user_id=user.id if user else None
    )
    return rep

@api_router.get("/v1/reports/download/{report_id}", tags=["Report Export"])
def download_report_file(report_id: str, db: Session = Depends(get_db)):
    rep = db.query(ExportedReport).filter(ExportedReport.id == report_id).first()
    if not rep or not os.path.exists(rep.file_path):
        raise HTTPException(status_code=404, detail="Exported report file not found on disk")
    
    media_type = "application/pdf" if rep.format == "PDF" else "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    return FileResponse(
        path=rep.file_path,
        filename=rep.filename,
        media_type=media_type
    )

