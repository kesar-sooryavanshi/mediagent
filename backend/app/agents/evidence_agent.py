"""
Medical Evidence Agent — Agent D (Enhanced Phase 6)

Responsibilities:
  1. Build a context-aware semantic search query from the patient's presentation.
  2. Retrieve relevant evidence from the medical knowledge base (vector store).
  3. Rank results and identify top passages with source attribution.
  4. Flag evidence quality: sufficient / limited / not_found / retrieval_failed.
  5. Explicitly report limitations and not found states.
  6. Never independently diagnose, prescribe, or override clinical safety rules.

Output is consumed by Agent B (Triage), Agent E (Critic), Agent F (Report).
"""

import re
import logging
from typing import Dict, Any, List, Optional
from app.agents.base import BaseAgent
from app.retrieval.vector_store import vector_store

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Evidence quality thresholds
# ---------------------------------------------------------------------------
SUFFICIENT_SCORE = 0.20      # Above this: SUFFICIENT evidence
LIMITED_SCORE = 0.08         # Between this and SUFFICIENT: LIMITED evidence
MIN_EVIDENCE_SCORE = 0.05    # Below this: item filtered out


class EvidenceAgent(BaseAgent):
    """
    Agent D — Medical Evidence Retrieval Agent (Phase 6 Enhanced)

    Semantic RAG retrieval over the medical knowledge base.
    Attaches structured source metadata (title, publisher, date, URL, page).
    Returns evidence quality status and explicit limitations.
    Does NOT diagnose or prescribe.
    """

    def __init__(self):
        super().__init__(
            name="Agent D — Medical Evidence Retrieval Agent",
            role_description=(
                "Semantic retrieval from the medical evidence knowledge base. "
                "Provides guideline-grounded context for triage and clinical report generation. "
                "Does not independently diagnose or prescribe treatment."
            )
        )

    # -----------------------------------------------------------------------
    # Main entry point (workflow)
    # -----------------------------------------------------------------------
    def run(self, chief_complaint: str, symptoms: str, db_session) -> Dict[str, Any]:
        exec_record = self._create_execution_record(
            "Semantic Medical Evidence Retrieval",
            {"chief_complaint": chief_complaint, "symptoms": symptoms}
        )

        # Build multi-faceted query (augmented by LLM query expansion when live)
        from app.core.llm_client import llm_client
        from app.core.prompts import EVIDENCE_QUERY_PROMPT_TEMPLATE
        from app.schemas.agent_io import EvidenceQueryLLMOutput

        primary_query = self._build_query(chief_complaint, symptoms)
        secondary_query = self._build_secondary_query(chief_complaint, symptoms)

        ev_prompt = EVIDENCE_QUERY_PROMPT_TEMPLATE.format(
            chief_complaint=chief_complaint or "Unspecified",
            symptoms=symptoms or "None",
        )
        llm_q_out, llm_meta = llm_client.generate_structured(ev_prompt, EvidenceQueryLLMOutput)

        # Primary retrieval
        primary_results = self._retrieve(primary_query, top_k=5, db_session=db_session)

        # Secondary retrieval (broader + LLM-generated query if available)
        secondary_results = self._retrieve(secondary_query, top_k=3, db_session=db_session)
        if llm_q_out is not None:
            for lq in llm_q_out.search_queries[:2]:
                secondary_results.extend(self._retrieve(lq, top_k=2, db_session=db_session))

        # Merge and de-duplicate by chunk id
        merged = self._merge_results(primary_results, secondary_results)

        # Format for downstream agents
        formatted = [self._format_evidence(r) for r in merged]

        # Determine evidence quality
        status, quality_note = self._assess_quality(formatted, chief_complaint)

        # Identify coverage gaps
        gaps = self._identify_gaps(chief_complaint, symptoms, formatted)

        output_payload = {
            "retrieval_status": status,
            "evidence_quality": quality_note,
            "evidence_count": len(formatted),
            "evidence_items": formatted,
            "query_used": primary_query,
            "secondary_query_used": secondary_query,
            "evidence_gaps": gaps,
            "evidence_limitations": self._build_limitations(status, formatted),
            "retrieval_backend": vector_store.embedding_backend,
            "corpus_size": vector_store.total_chunks,
            "llm_query_expansion": llm_q_out.model_dump() if llm_q_out else None,
            "llm_telemetry": llm_meta.model_dump(),
        }

        conf = 0.95 if status == "SUFFICIENT" else (0.70 if status == "LIMITED" else 0.50)
        return self._finalize_execution_record(exec_record, output_payload, confidence_score=conf)

    # -----------------------------------------------------------------------
    # On-demand retrieval (called directly from API for searches)
    # -----------------------------------------------------------------------
    def search(
        self,
        query: str,
        top_k: int = 6,
        db_session=None,
    ) -> Dict[str, Any]:
        """Standalone search — used by the Evidence Page search bar."""
        results = self._retrieve(query, top_k=top_k, db_session=db_session)
        formatted = [self._format_evidence(r) for r in results]
        status, quality_note = self._assess_quality(formatted, query)
        return {
            "retrieval_status": status,
            "evidence_quality": quality_note,
            "evidence_count": len(formatted),
            "results": formatted,
            "query_used": query,
            "retrieval_backend": vector_store.embedding_backend,
            "corpus_size": vector_store.total_chunks,
        }

    # -----------------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------------
    def _build_query(self, chief_complaint: str, symptoms: str) -> str:
        """Construct a rich primary search query."""
        cc = (chief_complaint or "").strip()
        sym = (symptoms or "").strip()
        clinical_context = "emergency triage ESI acuity risk level guidelines"
        return f"{cc} {sym} {clinical_context}".strip()

    def _build_secondary_query(self, chief_complaint: str, symptoms: str) -> str:
        """Broader fallback query focused on key clinical terms."""
        combined = f"{chief_complaint} {symptoms}".lower()
        keywords = []
        term_map = {
            "chest pain": "chest pain ACS cardiac",
            "shortness of breath": "dyspnea respiratory distress hypoxia",
            "stroke": "stroke FAST neurological deficit",
            "seizure": "seizure convulsion epilepsy",
            "sepsis": "sepsis infection SIRS",
            "anaphylaxis": "anaphylaxis allergic reaction",
            "trauma": "trauma hemorrhage mechanism of injury",
            "headache": "headache thunderclap subarachnoid",
            "fever": "fever sepsis infection paediatric",
            "abdominal": "abdominal pain surgical emergency",
            "asthma": "asthma bronchospasm respiratory",
        }
        for term, expansion in term_map.items():
            if term in combined:
                keywords.append(expansion)
        fallback = " ".join(keywords) if keywords else "triage emergency severity vital signs"
        return fallback

    def _retrieve(self, query: str, top_k: int, db_session) -> List[Dict[str, Any]]:
        try:
            return vector_store.search(
                query=query,
                top_k=top_k,
                min_score=MIN_EVIDENCE_SCORE,
                db_session=db_session,
            )
        except Exception as exc:
            logger.error(f"EvidenceAgent retrieval error: {exc}")
            return []

    def _merge_results(
        self,
        primary: List[Dict[str, Any]],
        secondary: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Merge two result lists, de-duplicate by ID, keep highest score."""
        seen: Dict[str, Dict[str, Any]] = {}
        for r in primary + secondary:
            rid = r.get("id", "")
            if rid not in seen or r.get("score", 0) > seen[rid].get("score", 0):
                seen[rid] = r
        # Sort by score descending
        return sorted(seen.values(), key=lambda x: x.get("score", 0), reverse=True)

    def _format_evidence(self, r: Dict[str, Any]) -> Dict[str, Any]:
        """Normalise a retrieval result into a uniform evidence item structure."""
        meta = r.get("chunk_metadata") or {}
        publisher = r.get("publisher") or meta.get("publisher", "")
        source_url = r.get("source_url") or meta.get("source_url", "")
        doc_type = r.get("document_type") or meta.get("document_type", "CLINICAL_GUIDELINE")
        page_number = r.get("page_number") or meta.get("page_number")

        score = r.get("score", 0.0)
        if score >= SUFFICIENT_SCORE:
            relevance_label = "HIGH"
        elif score >= LIMITED_SCORE:
            relevance_label = "MODERATE"
        else:
            relevance_label = "LOW"

        return {
            "chunk_id": r.get("id", ""),
            "document_title": r.get("document_title", ""),
            "source_identifier": r.get("source_identifier", ""),
            "section": r.get("section", ""),
            "snippet": r.get("content", ""),
            "publication_date": r.get("publication_date", ""),
            "publisher": publisher,
            "source_url": source_url,
            "document_type": doc_type,
            "page_number": page_number,
            "relevance_score": r.get("score", 0.0),
            "relevance_percent": r.get("relevance_percent", round(r.get("score", 0.0) * 100, 1)),
            "relevance_label": relevance_label,
            "citation": self._format_citation(r, publisher, source_url),
        }

    def _format_citation(self, r: Dict[str, Any], publisher: str, source_url: str) -> str:
        """Build a human-readable citation string."""
        title = r.get("document_title", "Unknown")
        date = r.get("publication_date", "")
        year = date[:4] if date else "n.d."
        pub = publisher or "Unknown Publisher"
        url_part = f" Available at: {source_url}" if source_url else ""
        return f"{title}. ({year}). {pub}.{url_part}"

    def _assess_quality(
        self,
        formatted: List[Dict[str, Any]],
        query: str,
    ) -> tuple:
        """Return (status, quality_note) based on retrieved evidence."""
        if not formatted:
            return (
                "NO_EVIDENCE_FOUND",
                f"No relevant evidence found in the knowledge base for query: '{query[:80]}'. "
                "Clinical triage is based entirely on deterministic ESI rules and vital signs."
            )
        top_score = formatted[0]["relevance_score"]
        count = len(formatted)
        if top_score >= SUFFICIENT_SCORE and count >= 2:
            return (
                "SUFFICIENT",
                f"{count} relevant evidence passage(s) retrieved. "
                f"Top relevance score: {top_score:.2f}. Evidence supports clinical reasoning."
            )
        else:
            return (
                "LIMITED",
                f"{count} potentially relevant passage(s) found, but relevance scores are low "
                f"(top: {top_score:.2f}). Evidence is partial; clinician judgement required."
            )

    def _identify_gaps(
        self,
        chief_complaint: str,
        symptoms: str,
        formatted: List[Dict[str, Any]],
    ) -> List[str]:
        """Identify evidence coverage gaps for transparency."""
        gaps = []
        combined = f"{chief_complaint} {symptoms}".lower()
        retrieved_text = " ".join(f["snippet"] for f in formatted).lower()

        gap_checks = [
            ("pediatric", ["child", "infant", "neonatal", "paediatric"]),
            ("obstetric", ["pregnant", "pregnancy", "obstetric", "ectopic"]),
            ("psychiatric", ["psychiatric", "mental health", "suicidal", "psychosis"]),
            ("toxicology", ["overdose", "poisoning", "toxicology", "ingestion"]),
            ("burns", ["burns", "burn injury", "inhalation injury"]),
        ]
        for gap_name, terms in gap_checks:
            if any(t in combined for t in terms):
                if not any(t in retrieved_text for t in terms):
                    gaps.append(f"Limited evidence for {gap_name} presentations in current corpus.")

        if not formatted:
            gaps.append("No supporting evidence retrieved. Triage relies on clinical rules only.")

        return gaps

    def _build_limitations(self, status: str, formatted: List[Dict[str, Any]]) -> str:
        """Explicit limitations statement for report transparency."""
        base = (
            "This evidence retrieval is for clinical decision support only and does not constitute "
            "a clinical diagnosis or treatment prescription. Retrieved passages may not cover all "
            "relevant conditions or patient-specific factors."
        )
        if status == "NO_EVIDENCE_FOUND":
            return base + " No matching passages were found; triage is rule-based only."
        if status == "LIMITED":
            return base + " Retrieved evidence has low relevance scores and should be interpreted with caution."

        # Identify oldest source for currency warning
        dates = [f.get("publication_date", "")[:4] for f in formatted if f.get("publication_date")]
        if dates:
            oldest = min(dates)
            if oldest and int(oldest) < 2018:
                return base + f" Some retrieved sources are from {oldest} and may not reflect current guidelines."
        return base
