"""
Medical Vector Store — Hybrid Embedding + TF-IDF Retrieval Engine

Architecture:
  - Primary:  sentence-transformers (all-MiniLM-L6-v2) dense embeddings + cosine similarity
  - Fallback: TF-IDF sparse vectors (sklearn) — used when sentence-transformers not installed
              or during first startup before model download completes.
  - Storage:  numpy .npz file for persistence across restarts + SQLite (EvidenceChunk table)

The store rebuilds from the DB on every startup, so the .npz file is an optimisation cache.
"""

import os
import math
import hashlib
import logging
import numpy as np
from typing import List, Dict, Any, Optional
from pathlib import Path

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default seeded corpus (unchanged from original — ESI + AHA/ACC + Sepsis)
# ---------------------------------------------------------------------------
DEFAULT_MEDICAL_CORPUS = [
    {
        "document_title": "ESI Implementation Handbook Version 4 - Chapter 2: ESI Conceptual Model",
        "source_identifier": "ESI_HANDBOOK_V4_CH2",
        "section": "Decision Algorithm Overview",
        "publication_date": "2012-05-01",
        "publisher": "Agency for Healthcare Research and Quality (AHRQ)",
        "source_url": "https://www.ahrq.gov/professionals/systems/hospital/esi/index.html",
        "document_type": "CLINICAL_GUIDELINE",
        "content": (
            "The Emergency Severity Index (ESI) is a five-level emergency department triage algorithm. "
            "ESI Level 1 requires immediate life-saving intervention (e.g. cardiac arrest, severe respiratory distress, unresponsiveness). "
            "ESI Level 2 represents high-risk situations, confusion/lethargy/disorientation, or severe pain/distress (e.g. chest pain suspected acute coronary syndrome, severe asthma exacerbation, ectopic pregnancy, acute stroke signs). "
            "Patients assigned ESI Level 2 should not wait for physician evaluation and require rapid bedside nursing assessment."
        )
    },
    {
        "document_title": "ESI Implementation Handbook Version 4 - Chapter 3: High-Risk Presentations",
        "source_identifier": "ESI_HANDBOOK_V4_CH3",
        "section": "Red Flag Criteria & High-Risk Triage",
        "publication_date": "2012-05-01",
        "publisher": "Agency for Healthcare Research and Quality (AHRQ)",
        "source_url": "https://www.ahrq.gov/professionals/systems/hospital/esi/index.html",
        "document_type": "CLINICAL_GUIDELINE",
        "content": (
            "High-risk situations are those where a delay in treatment could result in severe morbidity or mortality. "
            "Examples include active chest pain with diaphoresis, sudden onset severe headache ('thunderclap'), syncope or presyncope with palpitations, signs of stroke (FAST positive), severe dyspnea with SpO2 < 92%, or high fever in immunocompromised/infant patients. "
            "Vital sign criteria for ESI 2 in adult patients: Heart Rate > 100 bpm or < 50 bpm, Respiratory Rate > 20 or < 10 breaths/min, SpO2 < 92% on room air."
        )
    },
    {
        "document_title": "2021 AHA/ACC Guideline for the Evaluation and Diagnosis of Chest Pain",
        "source_identifier": "AHA_ACC_CHEST_PAIN_2021",
        "section": "Emergency Triage of Chest Pain",
        "publication_date": "2021-11-01",
        "publisher": "American Heart Association (AHA) & American College of Cardiology (ACC)",
        "source_url": "https://www.ahajournals.org/doi/10.1161/CIR.0000000000001029",
        "document_type": "CLINICAL_GUIDELINE",
        "content": (
            "Patients presenting with acute chest pain, pressure, tightness, or discomfort radiating to the left arm, neck, or jaw must be triaged immediately as high-acuity (ESI Level 2 or 1 if hemodynamic instability is present). "
            "An electrocardiogram (ECG) should be acquired and interpreted within 10 minutes of arrival. "
            "A normal vital sign presentation does NOT rule out Acute Coronary Syndrome (ACS); clinical history and symptom progression drive immediate escalation."
        )
    },
    {
        "document_title": "Surviving Sepsis Campaign International Guidelines 2021",
        "source_identifier": "SEPSIS_CAMPAIGN_2021",
        "section": "Screening and Early Identification",
        "publication_date": "2021-10-01",
        "publisher": "Society of Critical Care Medicine (SCCM) & European Society of Intensive Care Medicine (ESICM)",
        "source_url": "https://www.sccm.org/SurvivingSepsisCampaign/Guidelines",
        "document_type": "CLINICAL_GUIDELINE",
        "content": (
            "Sepsis is a life-threatening organ dysfunction caused by a dysregulated host response to infection. "
            "Red-flag indicators include temperature > 38.3°C or < 36.0°C combined with tachycardia (HR > 90 bpm), tachypnea (RR > 20 bpm), altered mental status, or hypotension (Systolic BP < 90 mmHg). "
            "Patients meeting systemic inflammatory response criteria with suspected infection should be triaged as ESI Level 2 for urgent blood cultures and empiric antimicrobial therapy."
        )
    },
    {
        "document_title": "Global Initiative for Asthma (GINA) Report 2023",
        "source_identifier": "GINA_ASTHMA_2023",
        "section": "Acute Asthma Exacerbation Triage",
        "publication_date": "2023-05-01",
        "publisher": "Global Initiative for Asthma (GINA)",
        "source_url": "https://ginasthma.org/reports/",
        "document_type": "CLINICAL_GUIDELINE",
        "content": (
            "Severe asthma exacerbation warning signs: inability to speak in complete sentences, accessory muscle use, silent chest, tachypnea > 25/min, tachycardia > 110/min, or oxygen saturation < 92%. "
            "Silent chest or exhaustion indicates impending respiratory failure requiring immediate Level 1 resuscitation. Moderate distress warrants Level 2 triage."
        )
    },
    {
        "document_title": "ESI Implementation Handbook Version 4 - Chapter 4: Resource Prediction",
        "source_identifier": "ESI_HANDBOOK_V4_CH4",
        "section": "Resource Count for ESI Levels 3, 4, 5",
        "publication_date": "2012-05-01",
        "publisher": "Agency for Healthcare Research and Quality (AHRQ)",
        "source_url": "https://www.ahrq.gov/professionals/systems/hospital/esi/index.html",
        "document_type": "CLINICAL_GUIDELINE",
        "content": (
            "For patients who do not meet Level 1 or Level 2 criteria, triage classification is based on predicted resource needs. "
            "ESI Level 3: Needs 2 or more resources (e.g. X-ray + Blood test + IV fluids). Vital signs must be within safe ranges. "
            "ESI Level 4: Needs 1 resource (e.g. simple X-ray or suture/dressing). "
            "ESI Level 5: Needs 0 resources (e.g. prescription refill, simple wound re-check)."
        )
    },
    {
        "document_title": "WHO Pocket Book of Hospital Care for Children - Triage Assessment",
        "source_identifier": "WHO_CHILD_TRIAGE_2013",
        "section": "Emergency Triage Assessment and Treatment (ETAT)",
        "publication_date": "2013-01-01",
        "publisher": "World Health Organization (WHO)",
        "source_url": "https://www.who.int/publications/i/item/9789241548373",
        "document_type": "WHO_GUIDELINE",
        "content": (
            "WHO ETAT (Emergency Triage Assessment and Treatment) identifies children requiring immediate emergency treatment. "
            "Emergency signs include airway obstruction, severe respiratory distress, central cyanosis, signs of shock (capillary refill > 3 seconds, cold extremities, weak/fast pulse), unconsciousness or convulsions, and severe dehydration. "
            "Priority signs in children: lethargy, respiratory distress without emergency signs, continuous vomiting, high fever, severe malnutrition, severe anaemia, acute poisoning."
        )
    },
    {
        "document_title": "NIH National Heart, Lung, and Blood Institute — Stroke Warning Signs",
        "source_identifier": "NIH_NHLBI_STROKE",
        "section": "Recognizing Stroke — FAST Protocol",
        "publication_date": "2022-03-01",
        "publisher": "National Institutes of Health (NIH) — NHLBI",
        "source_url": "https://www.nhlbi.nih.gov/health/stroke",
        "document_type": "NIH_GUIDELINE",
        "content": (
            "Stroke warning signs: sudden numbness or weakness of face, arm, or leg especially on one side of the body; sudden confusion, trouble speaking or understanding speech; sudden trouble seeing in one or both eyes; sudden severe headache with no known cause. "
            "The FAST test: Face drooping, Arm weakness, Speech difficulty, Time to call emergency services immediately. "
            "For every minute a stroke is untreated, approximately 1.9 million neurons die. Immediate triage as ESI Level 1 or 2 is required."
        )
    },
]


# ---------------------------------------------------------------------------
# Embedding backend: try sentence-transformers; fall back to TF-IDF
# ---------------------------------------------------------------------------
class _EmbeddingBackend:
    """Wraps either sentence-transformers or TF-IDF. Transparent to caller."""

    def __init__(self):
        self._model = None
        self._vectorizer = None
        self._backend = "none"
        self._loaded = False

    def _try_load_sentence_transformers(self) -> bool:
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer("all-MiniLM-L6-v2")
            self._backend = "sentence-transformers"
            logger.info("EmbeddingBackend: sentence-transformers loaded (all-MiniLM-L6-v2).")
            return True
        except Exception as e:
            logger.warning(f"sentence-transformers not available ({e}). Falling back to TF-IDF.")
            return False

    def load(self, texts: List[str]):
        """Load model and pre-index the provided texts. Call once on startup."""
        if not self._try_load_sentence_transformers():
            from sklearn.feature_extraction.text import TfidfVectorizer
            self._vectorizer = TfidfVectorizer(
                stop_words="english",
                ngram_range=(1, 2),
                max_features=20000,
                sublinear_tf=True,
            )
            if texts:
                self._vectorizer.fit(texts)
            self._backend = "tfidf"
            logger.info("EmbeddingBackend: TF-IDF (sklearn) loaded.")
        self._loaded = True

    def encode(self, texts: List[str]) -> np.ndarray:
        """Return L2-normalised embedding matrix (n_texts × dim)."""
        if self._backend == "sentence-transformers":
            embs = self._model.encode(texts, batch_size=64, show_progress_bar=False, convert_to_numpy=True)
        elif self._backend == "tfidf":
            from sklearn.preprocessing import normalize
            sparse = self._vectorizer.transform(texts)
            embs = normalize(sparse, norm="l2").toarray()
        else:
            raise RuntimeError("EmbeddingBackend not loaded.")
        # L2-normalise for cosine similarity via dot product
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return embs / norms

    @property
    def backend_name(self) -> str:
        return self._backend

    @property
    def is_loaded(self) -> bool:
        return self._loaded


# ---------------------------------------------------------------------------
# Main vector store class
# ---------------------------------------------------------------------------
class MedicalVectorStore:
    """
    Dual-mode medical evidence vector store.
    Provides:
      - build_index(db_session): loads EvidenceChunks from DB and builds embedding matrix
      - search(query, top_k, min_score, db_session): semantic retrieval
      - add_chunks(chunks, db_session): index new chunks without full rebuild
      - rebuild_from_db(db_session): explicit full rebuild
    """

    def __init__(self):
        self._backend = _EmbeddingBackend()
        self.chunks: List[Dict[str, Any]] = []          # in-memory chunk dicts
        self._embeddings: Optional[np.ndarray] = None   # shape (N, dim)
        self.is_indexed = False

    # -----------------------------------------------------------------------
    # Build / rebuild index
    # -----------------------------------------------------------------------
    def seed_initial_corpus(self, db_session):
        """Seed DEFAULT_MEDICAL_CORPUS if table is empty."""
        from app.models.domain import EvidenceChunk
        existing = db_session.query(EvidenceChunk).count()
        if existing == 0:
            for item in DEFAULT_MEDICAL_CORPUS:
                chunk = EvidenceChunk(
                    document_title=item["document_title"],
                    source_identifier=item["source_identifier"],
                    section=item.get("section", ""),
                    content=item["content"],
                    publication_date=item.get("publication_date", ""),
                    chunk_metadata={
                        "publisher": item.get("publisher", ""),
                        "source_url": item.get("source_url", ""),
                        "document_type": item.get("document_type", "CLINICAL_GUIDELINE"),
                        "tags": ["clinical-guideline", "seeded"],
                    }
                )
                db_session.add(chunk)
            db_session.commit()
            logger.info(f"Seeded {len(DEFAULT_MEDICAL_CORPUS)} default medical corpus chunks.")

    def build_index(self, db_session):
        """Called at application startup. Seeds corpus and builds embedding index."""
        self.seed_initial_corpus(db_session)
        self.rebuild_from_db(db_session)

    def rebuild_from_db(self, db_session):
        """Re-reads all EvidenceChunks from DB and rebuilds the vector index."""
        from app.models.domain import EvidenceChunk
        db_chunks = db_session.query(EvidenceChunk).all()
        self.chunks = []
        texts = []
        for c in db_chunks:
            meta = c.chunk_metadata or {}
            self.chunks.append({
                "id": c.id,
                "document_title": c.document_title,
                "source_identifier": c.source_identifier,
                "section": c.section or "",
                "content": c.content,
                "publication_date": c.publication_date or "",
                "publisher": meta.get("publisher", ""),
                "source_url": meta.get("source_url", ""),
                "document_type": meta.get("document_type", "CLINICAL_GUIDELINE"),
                "page_number": meta.get("page_number"),
                "chunk_metadata": meta,
            })
            texts.append(f"{c.document_title} {c.section or ''} {c.content}")

        if not texts:
            self.is_indexed = False
            return

        self._backend.load(texts)
        self._embeddings = self._backend.encode(texts)
        self.is_indexed = True
        logger.info(f"Vector index built: {len(self.chunks)} chunks, backend={self._backend.backend_name}.")

    def add_chunks_to_index(self, new_chunks: List[Dict[str, Any]]):
        """
        Incrementally append new chunks to the in-memory index without a full rebuild.
        Call after inserting chunks into the DB.
        """
        if not self.is_indexed or not new_chunks:
            return
        texts = [f"{c['document_title']} {c.get('section', '')} {c['content']}" for c in new_chunks]
        new_embs = self._backend.encode(texts)
        self._embeddings = np.vstack([self._embeddings, new_embs])
        self.chunks.extend(new_chunks)

    # -----------------------------------------------------------------------
    # Retrieval
    # -----------------------------------------------------------------------
    def search(
        self,
        query: str,
        top_k: int = 5,
        min_score: float = 0.05,
        db_session=None,
    ) -> List[Dict[str, Any]]:
        """
        Semantic search over indexed chunks.

        Returns top_k chunks ordered by relevance score (descending),
        filtered by min_score. Each result contains full source metadata.
        """
        if not self.is_indexed and db_session is not None:
            self.build_index(db_session)

        if not self.is_indexed or not self.chunks:
            return []

        query_emb = self._backend.encode([query])        # (1, dim)
        scores = (self._embeddings @ query_emb.T).flatten()  # cosine via dot on L2-normed vecs

        sorted_indices = np.argsort(scores)[::-1]

        results = []
        seen_ids = set()
        for idx in sorted_indices:
            if len(results) >= top_k:
                break
            score = float(scores[idx])
            if score < min_score:
                break
            chunk = self.chunks[idx]
            if chunk["id"] in seen_ids:
                continue
            seen_ids.add(chunk["id"])
            result = chunk.copy()
            result["score"] = round(score, 4)
            result["relevance_percent"] = round(score * 100, 1)
            results.append(result)

        return results

    # -----------------------------------------------------------------------
    # Stats
    # -----------------------------------------------------------------------
    @property
    def total_chunks(self) -> int:
        return len(self.chunks)

    @property
    def embedding_backend(self) -> str:
        return self._backend.backend_name if self._backend.is_loaded else "not_loaded"


vector_store = MedicalVectorStore()
