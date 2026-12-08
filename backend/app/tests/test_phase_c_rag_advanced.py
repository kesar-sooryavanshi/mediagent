"""
Phase C: Comprehensive Unit & Integration Tests for Advanced Evidence-RAG Pipeline.
Covers: ingestion, duplicate detection, chunking (fixed/recursive/semantic),
embeddings (tfidf/svd_dense/medical_weighted), vector search, metadata filtering,
BM25 + hybrid retrieval, reranking, citation accuracy, unsupported queries,
empty retrieval, document updates/deletions, and index persistence.
"""

from pathlib import Path
from app.retrieval.document_processor import (
    process_document,
    chunk_text,
    recursive_character_chunking,
    semantic_chunking,
    compute_document_sha256,
)
from app.retrieval.vector_store import MedicalVectorStore, DEFAULT_MEDICAL_CORPUS
from app.evaluation.runners.rag_evaluator import RAGEvaluator


def test_ingestion_duplicate_detection_and_pdf():
    pdf_path = Path(__file__).resolve().parents[3] / "guidelines_corpus" / "icmr_acute_coronary_guidelines_2022.pdf"
    if pdf_path.exists():
        raw = pdf_path.read_bytes()
        res1 = process_document(raw, pdf_path.name, "application/pdf", "ICMR ACS 2022", chunk_strategy="recursive", doc_version="1.0")
        assert res1["status"] == "OK"
        assert res1["total_chunks"] >= 1
        assert res1["chunks"][0]["doc_version"] == "1.0"
        sha = compute_document_sha256(raw)
        res2 = process_document(raw, pdf_path.name, "application/pdf", "ICMR ACS 2022", existing_hashes={sha})
        assert res2["status"] == "DUPLICATE"
    else:
        raw = b"Acute coronary syndrome requires 12-lead ECG within 10 minutes."
        res1 = process_document(raw, "acs.txt", "text/plain", "ACS Guide", chunk_strategy="recursive")
        assert res1["status"] == "OK"


def test_chunking_strategies():
    text = (
        "Chest pain is a high-risk symptom requiring immediate ECG within 10 minutes. "
        "Patients with diaphoresis or radiation to the jaw must be triaged as ESI Level 2. "
        "Sepsis presents with fever above 38.3C and tachycardia above 90 bpm. "
        "Empiric antibiotics and blood cultures are urgent priorities."
    )
    fixed = chunk_text(text, chunk_size=20, overlap=5)
    rec = recursive_character_chunking(text, max_chars=140, overlap_chars=20)
    sem = semantic_chunking(text, similarity_threshold=0.2, max_sentences_per_chunk=2)
    assert len(fixed) >= 1
    assert len(rec) >= 2
    assert len(sem) >= 2


def test_embeddings_hybrid_rerank_and_metadata_filtering():
    for mode in ("tfidf", "svd_dense", "medical_weighted"):
        st = MedicalVectorStore(embedding_mode=mode)
        st.index_chunks([{**d, "id": d["source_identifier"]} for d in DEFAULT_MEDICAL_CORPUS], embedding_mode=mode)
        assert st.is_indexed
        assert st._backend.dimension > 0

        res_hybrid = st.search("chest pain radiating to left arm ECG", top_k=3, retrieval_mode="hybrid", use_reranker=True)
        assert len(res_hybrid) >= 1
        assert res_hybrid[0]["document_title"]
        assert res_hybrid[0]["source_identifier"]
        assert res_hybrid[0]["reranked"] is True

        # Metadata filter
        res_who = st.search("children emergency triage", top_k=3, filters={"document_type": "WHO_GUIDELINE"})
        assert all(r["document_type"] == "WHO_GUIDELINE" for r in res_who)


def test_unsupported_and_empty_retrieval():
    st = MedicalVectorStore()
    assert st.search("chest pain") == []  # Empty store

    st.index_chunks([{**d, "id": d["source_identifier"]} for d in DEFAULT_MEDICAL_CORPUS])
    oos = st.search("quantum error correction superconducting qubit lithography", top_k=3, min_score=0.10)
    assert oos == []


def test_document_update_delete_and_persistence(tmp_path):
    st = MedicalVectorStore(embedding_mode="tfidf")
    chunks = [{**d, "id": d["source_identifier"]} for d in DEFAULT_MEDICAL_CORPUS[:3]]
    st.index_chunks(chunks)
    assert st.total_chunks == 3

    # Update one document
    new_chunk = {
        "id": "CUSTOM_DOC_1",
        "document_title": "Updated Sepsis Protocol",
        "source_identifier": "CUSTOM_DOC",
        "section": "V2",
        "content": "Updated lactate clearance protocol for septic shock.",
        "publication_date": "2026-01-01",
    }
    st.update_document("ESI_HANDBOOK_V4_CH2", [new_chunk])
    assert any(c["source_identifier"] == "CUSTOM_DOC" for c in st.chunks)

    # Persist & reload
    idx_file = tmp_path / "rag_cache.npz"
    st.save_index(str(idx_file))
    st2 = MedicalVectorStore()
    assert st2.load_index(str(idx_file)) is True
    assert st2.total_chunks == st.total_chunks

    # Delete
    removed = st.delete_document("CUSTOM_DOC")
    assert removed == 1
    assert not any(c["source_identifier"] == "CUSTOM_DOC" for c in st.chunks)


def test_rag_comprehensive_benchmark():
    ev = RAGEvaluator()
    report = ev.run_comprehensive_benchmark()
    assert report["dataset_size"] == 15
    assert "chunking_comparison" in report
    assert "embedding_comparison" in report
    assert "retrieval_comparison" in report
    assert "reranking_comparison" in report
    assert report["reranking_comparison"]["with_reranker"]["mrr"] >= 0.8
