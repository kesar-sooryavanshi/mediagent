import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.core.database import Base, engine, SessionLocal
from app.core.seed import seed_database
from app.retrieval.vector_store import vector_store

@pytest.fixture(scope="module", autouse=True)
def setup_test_db():
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        seed_database(db)
        vector_store.build_index(db)
    finally:
        db.close()
    yield
    cleanup_db = SessionLocal()
    try:
        from app.models.domain import Case, AgentExecution, Report, ClinicianReview, AuditEvent
        cleanup_db.query(ClinicianReview).delete()
        cleanup_db.query(Report).delete()
        cleanup_db.query(AgentExecution).delete()
        cleanup_db.query(AuditEvent).delete()
        cleanup_db.query(Case).delete()
        cleanup_db.commit()
    finally:
        cleanup_db.close()

client = TestClient(app)

def test_health_endpoint():
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] in ["healthy", "degraded"]
    assert "service" in data

def test_integrations_status():
    response = client.get("/api/v1/settings/integrations")
    assert response.status_code == 200
    data = response.json()
    assert "llm_provider" in data
    assert "database" in data
    assert "vector_store" in data

def test_dashboard_summary():
    response = client.get("/api/v1/dashboard/summary")
    assert response.status_code == 200
    data = response.json()
    assert "metrics" in data
    assert data["metrics"]["total_cases"] >= 0

def test_create_and_get_case():
    intake_payload = {
        "chief_complaint": "Acute onset chest tightness and dyspnea",
        "symptoms": "Substernal chest pressure radiating to left arm",
        "patient_age": "50",
        "patient_gender": "Female",
        "onset_duration": "20 mins ago",
        "severity": "8/10",
        "vitals": {
            "temperature": 37.0,
            "heart_rate": 102,
            "systolic_bp": 145,
            "diastolic_bp": 90,
            "respiratory_rate": 22,
            "spo2": 95.0
        }
    }
    response = client.post("/api/v1/cases", json=intake_payload)
    assert response.status_code == 201
    case_data = response.json()
    case_id = case_data["id"]
    assert case_data["chief_complaint"] == intake_payload["chief_complaint"]

    # Test GET case details
    get_res = client.get(f"/api/v1/cases/{case_id}")
    assert get_res.status_code == 200
    assert get_res.json()["id"] == case_id

def test_run_multi_agent_assessment():
    cases_res = client.get("/api/v1/cases")
    assert cases_res.status_code == 200
    cases = cases_res.json()
    assert len(cases) > 0
    case_id = cases[0]["id"]

    assess_res = client.post(f"/api/v1/cases/{case_id}/assessment")
    assert assess_res.status_code == 200
    data = assess_res.json()
    assert "esi_level" in data
    assert "execution_logs" in data
    assert len(data["execution_logs"]) == 6 # 6 agents executed!

def test_evidence_search():
    res = client.get("/api/v1/evidence/search?query=chest pain ACS triage")
    assert res.status_code == 200
    data = res.json()
    assert "results" in data
    assert len(data["results"]) > 0

def test_evaluation_benchmark_run():
    res = client.post("/api/v1/evaluations", json={"baseline_type": "F"})
    assert res.status_code == 200
    data = res.json()
    assert "exact_match_accuracy" in data
    assert "under_triage_rate" in data
    assert data["total_cases"] == 26

def test_settings_endpoints():
    # 1. Get all settings
    res = client.get("/api/v1/settings")
    assert res.status_code == 200
    data = res.json()
    assert "profile" in data
    assert "appearance" in data
    assert "ai_models" in data
    assert "triage_safety" in data
    assert "integrations" in data

    # 2. Update a setting
    update_res = client.post("/api/v1/settings", json={
        "category": "appearance",
        "settings": {"density": "compact", "theme": "dark"}
    })
    assert update_res.status_code == 200
    assert "updated_keys" in update_res.json()

    # 3. Test connection endpoint
    conn_res = client.post("/api/v1/settings/test-connection", json={"target": "database"})
    assert conn_res.status_code == 200
    assert conn_res.json()["status"] == "CONNECTED"

def test_case_search_and_delete():
    # Create a temporary case
    c_res = client.post("/api/v1/cases", json={
        "chief_complaint": "Testing search keyword XYZ123",
        "symptoms": "Test symptoms",
        "patient_age": "30",
        "patient_gender": "Other"
    })
    assert c_res.status_code == 201
    cid = c_res.json()["id"]

    # Search by keyword
    search_res = client.get("/api/v1/cases?q=XYZ123")
    assert search_res.status_code == 200
    matches = search_res.json()
    assert any(m["id"] == cid for m in matches)

    # Delete case
    del_res = client.delete(f"/api/v1/cases/{cid}")
    assert del_res.status_code == 200

def test_research_scanner_and_analysis():
    # 1. List documents (seeded document should be present)
    res = client.get("/api/v1/research/documents")
    assert res.status_code == 200
    docs = res.json()
    assert len(docs) > 0
    doc_id = docs[0]["id"]

    # 2. Get document analysis
    a_res = client.get(f"/api/v1/research/documents/{doc_id}/analysis")
    assert a_res.status_code == 200
    analysis = a_res.json()
    assert "objectives" in analysis
    assert "methodology" in analysis
    assert "equations" in analysis
    assert len(analysis["equations"]) >= 3
    assert "verified_findings" in analysis
    assert len(analysis["verified_findings"]) >= 2
    assert "research_gaps" in analysis
    assert len(analysis["research_gaps"]) >= 2
    # Verify distinction: verified findings have verified status, research gaps are AI-suggested
    assert analysis["verified_findings"][0]["verification_status"].startswith("VERIFIED")
    assert analysis["research_gaps"][0]["is_ai_suggested"] is True

def test_gbm_training_and_shap_lime():
    # 1. List experiments (seeded experiment present)
    res = client.get("/api/v1/gbm/experiments")
    assert res.status_code == 200
    exps = res.json()
    assert len(exps) > 0
    exp = exps[0]
    assert "baseline_metrics" in exp
    assert "tuned_metrics" in exp
    assert "shap_feature_importance" in exp
    assert len(exp["shap_feature_importance"]) > 0
    assert "sample_explanations" in exp
    assert len(exp["sample_explanations"]) > 0

    # 2. Train new compact experiment on heart disease dataset
    train_res = client.post("/api/v1/gbm/train", json={
        "name": "Cardiovascular Risk GBM Test Run",
        "dataset_name": "heart_disease",
        "n_estimators": 50,
        "learning_rate": 0.1,
        "max_depth": 3,
        "optimize_hyperparams": False
    })
    assert train_res.status_code == 200
    trained = train_res.json()
    assert trained["dataset_name"] == "Cleveland Cardiovascular Benchmark"
    assert "accuracy" in trained["baseline_metrics"]
    assert "auroc" in trained["tuned_metrics"]
    assert len(trained["shap_feature_importance"]) > 0
    assert len(trained["sample_explanations"]) > 0

def test_report_export_pdf_and_excel():
    # 1. Export PDF
    pdf_res = client.post("/api/v1/reports/export/pdf", json={})
    assert pdf_res.status_code == 200
    pdf_data = pdf_res.json()
    assert pdf_data["format"] == "PDF"
    assert "id" in pdf_data

    # 2. Download PDF
    down_pdf = client.get(f"/api/v1/reports/download/{pdf_data['id']}")
    assert down_pdf.status_code == 200
    assert down_pdf.headers["content-type"] == "application/pdf"
    assert len(down_pdf.content) > 1000 # Valid non-empty PDF binary

    # 3. Export Excel
    xl_res = client.post("/api/v1/reports/export/excel", json={})
    assert xl_res.status_code == 200
    xl_data = xl_res.json()
    assert xl_data["format"] == "EXCEL"

    # 4. Download Excel
    down_xl = client.get(f"/api/v1/reports/download/{xl_data['id']}")
    assert down_xl.status_code == 200
    assert len(down_xl.content) > 1000 # Valid non-empty XLSX binary

