from typing import Dict, Any, List
from app.agents.base import BaseAgent
from app.retrieval.vector_store import vector_store

class EvidenceAgent(BaseAgent):
    """
    Agent D — Medical Evidence Retrieval Agent
    Retrieves evidence passages from the medical corpus (ESI Handbook, AHA/ACC Guidelines, Sepsis Guidelines).
    Ranks passages by relevance, attaches source metadata, and handles retrieval failures gracefully.
    """
    def __init__(self):
        super().__init__(
            name="Agent D — Medical Evidence Retrieval Agent",
            role_description="Queries indexed medical guidelines and evidence corpus to provide grounded references."
        )

    def run(self, chief_complaint: str, symptoms: str, db_session) -> Dict[str, Any]:
        exec_record = self._create_execution_record("Vector Similarity & Medical Guideline Search", {
            "chief_complaint": chief_complaint,
            "symptoms": symptoms
        })

        query = f"{chief_complaint} {symptoms} triage ESI red flag"
        results = vector_store.search(query=query, top_k=4, db_session=db_session)

        formatted_evidence = []
        for r in results:
            formatted_evidence.append({
                "chunk_id": r["id"],
                "document_title": r["document_title"],
                "source_identifier": r["source_identifier"],
                "section": r["section"],
                "snippet": r["content"],
                "publication_date": r["publication_date"],
                "relevance_score": r["score"]
            })

        retrieval_status = "SUCCESS" if len(formatted_evidence) > 0 else "NO_EVIDENCE_FOUND"

        output_payload = {
            "retrieval_status": retrieval_status,
            "evidence_count": len(formatted_evidence),
            "evidence_items": formatted_evidence,
            "query_used": query
        }

        return self._finalize_execution_record(exec_record, output_payload, confidence_score=0.95 if formatted_evidence else 0.5)
