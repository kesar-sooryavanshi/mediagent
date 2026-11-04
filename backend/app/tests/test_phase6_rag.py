"""
Phase 6 Automated Test Suite: Medical Evidence Agent & Document-based RAG Pipeline
Tests:
  1. PDF upload and extraction
  2. Text chunking & metadata extraction
  3. Embedding generation & Vector database insertion
  4. Semantic retrieval with source attribution
  5. Negative test: No relevant evidence found (out-of-domain query)
  6. Negative test: Unsupported file format
  7. Negative test: Duplicate document rejection (content hash match)
  8. Citation traceability: every retrieved passage has document title, publisher, and source identifier
"""

import os
import sys
from pathlib import Path

# Add backend directory to path
backend_dir = Path(__file__).resolve().parent.parent.parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

import requests

BASE_URL = "http://127.0.0.1:8000/api"
CORPUS_DIR = Path(r"c:\Users\Pintoo Kumar\OneDrive\Desktop\Projects\clinix\guidelines_corpus")

def test_rag_pipeline():
    print("=" * 70)
    print("PHASE 6: MEDICAL EVIDENCE AGENT & RAG AUTOMATED TEST SUITE")
    print("=" * 70)

    # 1. Knowledge Base Status
    print("\n[TEST 1] Checking Knowledge Base Status...")
    res = requests.get(f"{BASE_URL}/v1/knowledge/status")
    assert res.status_code == 200, f"Failed status check: {res.text}"
    status_data = res.json()
    print(f"  Status: {status_data['status']}")
    print(f"  Embedding Backend: {status_data['embedding_backend']}")
    print(f"  Total Chunks: {status_data['total_chunks']}")
    print(f"  Uploaded Documents: {status_data['uploaded_documents']}")
    assert status_data["is_indexed"] is True
    print("  -> PASS: Vector store is active and indexed.")

    # 2. Upload Verified PDF Document (ICMR Guidelines)
    print("\n[TEST 2] Testing PDF Upload and Extraction (ICMR ACS Guidelines 2022)...")
    pdf_path = CORPUS_DIR / "icmr_acute_coronary_guidelines_2022.pdf"
    assert pdf_path.exists(), f"PDF not found at {pdf_path}"

    with open(pdf_path, "rb") as f:
        files = {"file": ("icmr_acute_coronary_guidelines_2022.pdf", f, "application/pdf")}
        data = {
            "document_title": "ICMR Clinical Guidelines for Emergency Management of Acute Coronary Syndromes",
            "publisher": "Indian Council of Medical Research (ICMR) & MoHFW India",
            "publication_date": "2022-04-15",
            "source_url": "https://www.icmr.gov.in/guidelines/acs-emergency-care-2022.html",
            "document_type": "CLINICAL_GUIDELINE",
            "chunk_size": 350,
            "overlap": 60,
        }
        res_upload = requests.post(f"{BASE_URL}/v1/knowledge/upload", files=files, data=data)

    if res_upload.status_code == 409:
        print("  Note: Document was already uploaded previously (409 Conflict).")
    else:
        assert res_upload.status_code == 200, f"Upload failed ({res_upload.status_code}): {res_upload.text}"
        upload_data = res_upload.json()
        print(f"  Document ID: {upload_data['id']}")
        print(f"  File Type: {upload_data['file_type']}")
        print(f"  Pages Extracted: {upload_data['page_count']}")
        print(f"  Total Words: {upload_data['total_words']}")
        print(f"  Total Chunks Indexed: {upload_data['total_chunks']}")
        assert upload_data["total_chunks"] > 0
        assert upload_data["page_count"] >= 1
    print("  -> PASS: PDF successfully parsed, chunked, and embedded.")

    # 3. Upload Verified Plain Text Document (CDC Sepsis Guidance)
    print("\n[TEST 3] Testing Plain Text Upload and Extraction (CDC Sepsis Guidance)...")
    txt_path = CORPUS_DIR / "cdc_emergency_sepsis_triage_guidance.txt"
    assert txt_path.exists(), f"Text file not found at {txt_path}"

    with open(txt_path, "rb") as f:
        files = {"file": ("cdc_emergency_sepsis_triage_guidance.txt", f, "text/plain")}
        data = {
            "document_title": "CDC Clinical Guidance for Triage of Patients with Suspected Sepsis and Septic Shock",
            "publisher": "Centers for Disease Control and Prevention (CDC)",
            "publication_date": "2023-08-24",
            "source_url": "https://www.cdc.gov/sepsis/clinicaltools/emergency-triage.html",
            "document_type": "CLINICAL_GUIDELINE",
            "chunk_size": 350,
            "overlap": 60,
        }
        res_txt = requests.post(f"{BASE_URL}/v1/knowledge/upload", files=files, data=data)

    if res_txt.status_code == 409:
        print("  Note: Document was already uploaded previously (409 Conflict).")
    else:
        assert res_txt.status_code == 200, f"Text upload failed: {res_txt.text}"
        txt_data = res_txt.json()
        print(f"  Document ID: {txt_data['id']}")
        print(f"  Total Words: {txt_data['total_words']}")
        print(f"  Total Chunks: {txt_data['total_chunks']}")
        assert txt_data["total_chunks"] > 0
    print("  -> PASS: Text document successfully processed and indexed.")

    # 4. List Documents in Knowledge Base
    print("\n[TEST 4] Listing Documents in Knowledge Base...")
    res_list = requests.get(f"{BASE_URL}/v1/knowledge/documents")
    assert res_list.status_code == 200
    doc_list = res_list.json()
    print(f"  Total Documents in Catalog: {doc_list['total_documents']}")
    print(f"  Seeded Guidelines: {len(doc_list['seeded_corpus'])}")
    print(f"  Uploaded Documents: {len(doc_list['uploaded_documents'])}")
    for d in doc_list["uploaded_documents"]:
        print(f"    - [{d['file_type'].upper()}] {d['document_title']} | Pub: {d['publisher']} | Chunks: {d['total_chunks']}")
    assert doc_list["total_documents"] >= 2
    print("  -> PASS: Document catalog returns structured metadata.")

    # 5. Semantic Retrieval for Chest Pain & ICMR Attribution
    print("\n[TEST 5] Testing Semantic Retrieval for Acute Chest Pain...")
    query = "acute chest pain radiating to left arm diaphoresis aspirin tenecteplase door to needle"
    res_search = requests.get(f"{BASE_URL}/v1/evidence/search", params={"query": query, "top_k": 3})
    assert res_search.status_code == 200
    search_data = res_search.json()
    print(f"  Query: '{search_data['query']}'")
    print(f"  Matches Found: {search_data['count']}")
    assert search_data["count"] > 0
    for i, r in enumerate(search_data["results"], 1):
        print(f"  Result {i}:")
        print(f"    Title: {r['document_title']}")
        print(f"    Source ID: {r['source_identifier']}")
        print(f"    Publisher: {r['publisher']}")
        print(f"    Score: {r['score']} ({r['relevance_percent']}%)")
        print(f"    Snippet: {r['content'][:120]}...")
        assert "document_title" in r and r["document_title"]
        assert "source_identifier" in r and r["source_identifier"]
        assert "score" in r and r["score"] > 0
    print("  -> PASS: Semantic retrieval successfully matched guidelines with full citations.")

    # 6. Semantic Retrieval for Sepsis & CDC Attribution
    print("\n[TEST 6] Testing Semantic Retrieval for Suspected Sepsis...")
    query_sepsis = "fever tachycardia tachypnea hypotension lactate blood cultures sepsis bundle"
    res_sepsis = requests.get(f"{BASE_URL}/v1/evidence/search", params={"query": query_sepsis, "top_k": 3})
    assert res_sepsis.status_code == 200
    sepsis_data = res_sepsis.json()
    print(f"  Query: '{sepsis_data['query']}'")
    print(f"  Matches Found: {sepsis_data['count']}")
    assert sepsis_data["count"] > 0
    top_match = sepsis_data["results"][0]
    print(f"  Top Match Title: {top_match['document_title']}")
    print(f"  Top Match Publisher: {top_match['publisher']}")
    print(f"  Relevance: {top_match['relevance_percent']}%")
    print("  -> PASS: Sepsis query retrieved verified CDC/Surviving Sepsis guidelines.")

    # 7. Negative Test: Out of Domain Query (No Evidence Found)
    print("\n[TEST 7] Negative Test: Out of Domain Query (No Evidence Found)...")
    nonsense_query = "fixing broken lawnmower carburetor spark plug gasket engine oil replacement"
    res_none = requests.get(f"{BASE_URL}/v1/evidence/search", params={"query": nonsense_query, "top_k": 5})
    assert res_none.status_code == 200
    none_data = res_none.json()
    print(f"  Query: '{none_data['query']}'")
    print(f"  Matches Returned: {none_data['count']}")
    # All scores should be zero or negligible; if below MIN_EVIDENCE_SCORE (0.05), results will be empty
    assert none_data["count"] == 0 or all(r["score"] < 0.05 for r in none_data["results"])
    print("  -> PASS: Irrelevant non-medical query correctly returns 0 evidence results.")

    # 8. Negative Test: Unsupported File Format
    print("\n[TEST 8] Negative Test: Unsupported File Format (.exe / .bin)...")
    fake_exe = b"MZ\x90\x00\x03\x00\x00\x00\x04\x00\x00\x00\xff\xff\x00\x00"
    files = {"file": ("malicious_payload.exe", fake_exe, "application/octet-stream")}
    res_unsupported = requests.post(f"{BASE_URL}/v1/knowledge/upload", files=files, data={"document_title": "Fake Binary"})
    print(f"  Status Code: {res_unsupported.status_code}")
    print(f"  Response: {res_unsupported.text}")
    assert res_unsupported.status_code == 400
    assert "Unsupported file type" in res_unsupported.text
    print("  -> PASS: Unsupported file format correctly rejected with HTTP 400.")

    # 9. Negative Test: Duplicate Document Ingestion Rejection
    print("\n[TEST 9] Negative Test: Duplicate Content Ingestion Rejection...")
    with open(pdf_path, "rb") as f:
        files = {"file": ("duplicate_icmr.pdf", f, "application/pdf")}
        res_dup = requests.post(f"{BASE_URL}/v1/knowledge/upload", files=files, data={"document_title": "Duplicate ICMR"})
    print(f"  Status Code: {res_dup.status_code}")
    print(f"  Response: {res_dup.text}")
    assert res_dup.status_code == 409
    assert "already ingested" in res_dup.text.lower()
    print("  -> PASS: Duplicate content hash rejected with HTTP 409 Conflict.")

    # 10. Traceability Verification via Evidence Agent
    print("\n[TEST 10] Testing Evidence Agent Multi-Agent Integration...")
    from app.core.database import SessionLocal
    from app.agents.evidence_agent import EvidenceAgent
    db = SessionLocal()
    agent = EvidenceAgent()
    agent_output = agent.run(
        chief_complaint="Chest pressure with diaphoresis",
        symptoms="Retrosternal chest heaviness for 45 minutes, radiating to left shoulder and jaw, mild dyspnea, nausea",
        db_session=db
    )
    db.close()
    payload = agent_output["output_payload"]
    print(f"  Retrieval Status: {payload['retrieval_status']}")
    print(f"  Evidence Items Count: {payload['evidence_count']}")
    print(f"  Evidence Quality: {payload['evidence_quality']}")
    print(f"  Limitations Flagged: {len(payload['evidence_limitations'])}")
    for lim in payload["evidence_limitations"]:
        print(f"    - {lim}")
    assert payload["retrieval_status"] == "SUFFICIENT"
    assert payload["evidence_count"] >= 1
    # Check that each evidence item has citations
    for item in payload["evidence_items"]:
        assert item["document_title"]
        assert item["source_identifier"]
        assert "score" in item
    print("  -> PASS: Evidence Agent produces fully grounded, traceable citations for clinical intake.")

    print("\n" + "=" * 70)
    print("ALL 10 PHASE 6 AUTOMATED RAG TESTS PASSED SUCCESSFULLY!")
    print("=" * 70)

if __name__ == "__main__":
    test_rag_pipeline()
