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

    def __init__(self, embedding_mode: str = "auto"):
        self._model = None
        self._vectorizer = None
        self._svd = None
        self._requested_mode = embedding_mode
        self._backend = "none"
        self._dim = 0
        self._build_time_ms = 0.0
        self._loaded = False

    def _try_load_sentence_transformers(self) -> bool:
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer("all-MiniLM-L6-v2")
            self._backend = "sentence-transformers"
            self._dim = 384
            logger.info("EmbeddingBackend: sentence-transformers loaded (all-MiniLM-L6-v2).")
            return True
        except Exception as e:
            logger.warning(f"sentence-transformers not available ({e}). Falling back to sklearn.")
            return False

    def load(self, texts: List[str], mode: Optional[str] = None):
        """Load model and pre-index the provided texts. Call once on startup."""
        import time
        t0 = time.perf_counter()
        target_mode = mode or self._requested_mode

        if target_mode == "sentence-transformers" or (target_mode == "auto" and self._try_load_sentence_transformers()):
            if self._backend == "sentence-transformers":
                self._loaded = True
                self._build_time_ms = round((time.perf_counter() - t0) * 1000, 2)
                return

        from sklearn.feature_extraction.text import TfidfVectorizer
        if target_mode == "medical_weighted":
            # Sublinear TF-IDF with word + char_wb n-grams to capture medical morphology (e.g. tachypnea, hypoxia, STEMI)
            self._vectorizer = TfidfVectorizer(
                stop_words="english",
                ngram_range=(1, 2),
                max_features=20000,
                sublinear_tf=True,
                token_pattern=r"(?u)\b[a-zA-Z0-9\-\.<>%/]{2,}\b",
            )
            if texts:
                self._vectorizer.fit(texts)
            self._dim = len(self._vectorizer.vocabulary_) if texts else 0
            self._backend = "medical_weighted_tfidf"
        elif target_mode == "svd_dense":
            from sklearn.decomposition import TruncatedSVD
            self._vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=20000, sublinear_tf=True)
            if texts:
                mat = self._vectorizer.fit_transform(texts)
                n_comp = min(64, max(2, min(mat.shape) - 1))
                self._svd = TruncatedSVD(n_components=n_comp, random_state=42)
                self._svd.fit(mat)
                self._dim = n_comp
            else:
                self._dim = 0
            self._backend = "svd_dense"
        else:
            self._vectorizer = TfidfVectorizer(
                stop_words="english",
                ngram_range=(1, 2),
                max_features=20000,
                sublinear_tf=True,
            )
            if texts:
                self._vectorizer.fit(texts)
            self._dim = len(self._vectorizer.vocabulary_) if texts else 0
            self._backend = "tfidf"

        self._build_time_ms = round((time.perf_counter() - t0) * 1000, 2)
        self._loaded = True
        logger.info(f"EmbeddingBackend: {self._backend} loaded (dim={self._dim}, {self._build_time_ms}ms).")

    def encode(self, texts: List[str]) -> np.ndarray:
        """Return L2-normalised embedding matrix (n_texts x dim)."""
        if self._backend == "sentence-transformers":
            embs = self._model.encode(texts, batch_size=64, show_progress_bar=False, convert_to_numpy=True)
        elif self._backend == "svd_dense":
            sparse = self._vectorizer.transform(texts)
            embs = self._svd.transform(sparse)
        elif self._backend in ("tfidf", "medical_weighted_tfidf"):
            from sklearn.preprocessing import normalize
            sparse = self._vectorizer.transform(texts)
            embs = normalize(sparse, norm="l2").toarray()
        else:
            raise RuntimeError("EmbeddingBackend not loaded.")
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return embs / norms

    @property
    def backend_name(self) -> str:
        return self._backend

    @property
    def dimension(self) -> int:
        return self._dim

    @property
    def build_time_ms(self) -> float:
        return self._build_time_ms

    @property
    def is_loaded(self) -> bool:
        return self._loaded


class _BM25Index:
    """Pure-Python/NumPy Okapi BM25 index (k1=1.5, b=0.75) with zero external deps."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_freqs: Dict[str, int] = {}
        self.doc_len: List[int] = []
        self.avgdl: float = 0.0
        self.tokenized_docs: List[List[str]] = []
        self.n_docs: int = 0

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        import re
        return re.findall(r"[a-z0-9]+", text.lower())

    def fit(self, texts: List[str]):
        self.tokenized_docs = [self._tokenize(t) for t in texts]
        self.n_docs = len(self.tokenized_docs)
        self.doc_len = [len(d) for d in self.tokenized_docs]
        self.avgdl = sum(self.doc_len) / max(self.n_docs, 1)
        self.doc_freqs = {}
        for doc in self.tokenized_docs:
            for term in set(doc):
                self.doc_freqs[term] = self.doc_freqs.get(term, 0) + 1

    def score(self, query: str) -> np.ndarray:
        if self.n_docs == 0:
            return np.array([])
        q_tokens = self._tokenize(query)
        scores = np.zeros(self.n_docs, dtype=float)
        for term in q_tokens:
            df = self.doc_freqs.get(term, 0)
            if df == 0:
                continue
            idf = math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1.0)
            for idx, doc in enumerate(self.tokenized_docs):
                tf = doc.count(term)
                if tf == 0:
                    continue
                denom = tf + self.k1 * (1.0 - self.b + self.b * (self.doc_len[idx] / max(self.avgdl, 1.0)))
                scores[idx] += idf * ((tf * (self.k1 + 1.0)) / denom)
        return scores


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

    def __init__(self, embedding_mode: str = "auto"):
        self._backend = _EmbeddingBackend(embedding_mode=embedding_mode)
        self._bm25 = _BM25Index()
        self.chunks: List[Dict[str, Any]] = []          # in-memory chunk dicts
        self._embeddings: Optional[np.ndarray] = None   # shape (N, dim)
        self.is_indexed = False

    def _chunk_texts(self) -> List[str]:
        return [f"{c['document_title']} {c.get('section', '')} {c['content']}" for c in self.chunks]

    def index_chunks(self, chunks: List[Dict[str, Any]], embedding_mode: Optional[str] = None):
        """Build vector + BM25 indices directly from an in-memory list of chunk dicts."""
        self.chunks = [c.copy() for c in chunks]
        texts = self._chunk_texts()
        if not texts:
            self._embeddings = None
            self.is_indexed = False
            return
        self._backend.load(texts, mode=embedding_mode)
        self._embeddings = self._backend.encode(texts)
        self._bm25.fit(texts)
        self.is_indexed = True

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
        self._bm25.fit(texts)
        self.is_indexed = True
        logger.info(f"Vector index built: {len(self.chunks)} chunks, backend={self._backend.backend_name}.")

    def add_chunks_to_index(self, new_chunks: List[Dict[str, Any]]):
        """
        Incrementally append new chunks and refresh BM25 + vector index.
        """
        if not new_chunks:
            return
        if not self.is_indexed:
            self.index_chunks(new_chunks)
            return
        texts = [f"{c['document_title']} {c.get('section', '')} {c['content']}" for c in new_chunks]
        new_embs = self._backend.encode(texts)
        self._embeddings = np.vstack([self._embeddings, new_embs])
        self.chunks.extend(new_chunks)
        self._bm25.fit(self._chunk_texts())

    def delete_document(self, source_identifier: str, db_session=None) -> int:
        """Delete all chunks for `source_identifier` and re-index."""
        removed = sum(1 for c in self.chunks if c.get("source_identifier") == source_identifier)
        if db_session is not None:
            from app.models.domain import EvidenceChunk
            db_session.query(EvidenceChunk).filter(EvidenceChunk.source_identifier == source_identifier).delete()
            db_session.commit()
        remaining = [c for c in self.chunks if c.get("source_identifier") != source_identifier]
        self.index_chunks(remaining)
        return removed

    def update_document(self, source_identifier: str, new_chunks: List[Dict[str, Any]], db_session=None):
        """Replace chunks for `source_identifier` and re-index."""
        self.delete_document(source_identifier, db_session=db_session)
        if db_session is not None:
            from app.models.domain import EvidenceChunk
            for nc in new_chunks:
                db_session.add(EvidenceChunk(
                    document_title=nc["document_title"],
                    source_identifier=nc["source_identifier"],
                    section=nc.get("section", ""),
                    content=nc["content"],
                    publication_date=nc.get("publication_date", ""),
                    chunk_metadata=nc.get("chunk_metadata", {}),
                ))
            db_session.commit()
            self.rebuild_from_db(db_session)
        else:
            self.add_chunks_to_index(new_chunks)

    def save_index(self, path: str):
        """Persist embeddings and chunk metadata to disk (.npz + .json)."""
        import json
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if self._embeddings is not None:
            np.savez_compressed(str(p), embeddings=self._embeddings)
        meta_path = p.with_suffix(".json")
        meta_path.write_text(json.dumps(self.chunks, default=str), encoding="utf-8")

    def load_index(self, path: str) -> bool:
        """Load persisted embeddings and chunk metadata if present."""
        import json
        p = Path(path)
        meta_path = p.with_suffix(".json")
        if not p.exists() or not meta_path.exists():
            return False
        data = np.load(str(p))
        self._embeddings = data["embeddings"]
        self.chunks = json.loads(meta_path.read_text(encoding="utf-8"))
        self._bm25.fit(self._chunk_texts())
        self.is_indexed = bool(self.chunks)
        return self.is_indexed

    # -----------------------------------------------------------------------
    # Retrieval (Dense, BM25, Hybrid RRF + Optional Reranking + Metadata Filter)
    # -----------------------------------------------------------------------
    @staticmethod
    def _matches_filters(chunk: Dict[str, Any], filters: Optional[Dict[str, Any]]) -> bool:
        if not filters:
            return True
        for k, v in filters.items():
            if v is None:
                continue
            val = chunk.get(k) or (chunk.get("chunk_metadata") or {}).get(k)
            if str(val).lower() != str(v).lower():
                return False
        return True

    @staticmethod
    def _rerank_score(query: str, chunk: Dict[str, Any], base_score: float) -> float:
        """
        Lightweight clinical cross-signal reranker:
        Combines base fusion score with exact clinical token overlap + title/section match boost.
        """
        import re
        q_terms = set(re.findall(r"[a-z0-9]{3,}", query.lower()))
        if not q_terms:
            return base_score
        content_l = (chunk.get("content") or "").lower()
        title_l = f"{chunk.get('document_title', '')} {chunk.get('section', '')}".lower()
        content_hits = sum(1 for t in q_terms if t in content_l) / len(q_terms)
        title_hits = sum(1 for t in q_terms if t in title_l) / len(q_terms)
        return round(0.65 * base_score + 0.25 * content_hits + 0.10 * title_hits, 4)

    def search(
        self,
        query: str,
        top_k: int = 5,
        min_score: float = 0.05,
        db_session=None,
        retrieval_mode: str = "hybrid",
        use_reranker: bool = True,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Hybrid / Dense / BM25 retrieval over indexed chunks with metadata filtering
        and optional clinical reranking.
        """
        if not self.is_indexed and db_session is not None:
            self.build_index(db_session)

        if not self.is_indexed or not self.chunks:
            return []

        n = len(self.chunks)
        dense_scores = np.zeros(n, dtype=float)
        if retrieval_mode in ("dense", "hybrid"):
            query_emb = self._backend.encode([query])
            dense_scores = (self._embeddings @ query_emb.T).flatten()

        bm25_scores = np.zeros(n, dtype=float)
        if retrieval_mode in ("bm25", "hybrid"):
            raw_bm25 = self._bm25.score(query)
            max_b = float(raw_bm25.max()) if len(raw_bm25) and raw_bm25.max() > 0 else 1.0
            bm25_scores = raw_bm25 / max_b

        if retrieval_mode == "dense":
            combined_scores = dense_scores
        elif retrieval_mode == "bm25":
            combined_scores = bm25_scores
        else:
            # Hybrid: Weighted fusion + Reciprocal Rank Fusion (RRF)
            dense_ranks = np.argsort(np.argsort(-dense_scores))
            bm25_ranks = np.argsort(np.argsort(-bm25_scores))
            rrf = (1.0 / (60.0 + dense_ranks)) + (1.0 / (60.0 + bm25_ranks))
            rrf_norm = rrf / max(float(rrf.max()), 1e-9)
            combined_scores = 0.55 * dense_scores + 0.25 * bm25_scores + 0.20 * rrf_norm
            # If neither dense nor bm25 matched anything at all, keep score at 0
            no_match = (dense_scores < 1e-6) & (bm25_scores < 1e-6)
            combined_scores = np.where(no_match, 0.0, combined_scores)

        candidates = []
        for idx in range(n):
            chunk = self.chunks[idx]
            if not self._matches_filters(chunk, filters):
                continue
            base_s = float(combined_scores[idx])
            if base_s < min_score:
                continue
            final_s = self._rerank_score(query, chunk, base_s) if use_reranker else round(base_s, 4)
            candidates.append((idx, final_s, float(dense_scores[idx]), float(bm25_scores[idx])))

        candidates.sort(key=lambda x: x[1], reverse=True)

        results = []
        seen_ids = set()
        for idx, score, d_s, b_s in candidates:
            if len(results) >= top_k:
                break
            chunk = self.chunks[idx]
            cid = chunk.get("id") or chunk.get("chunk_id") or idx
            if cid in seen_ids:
                continue
            seen_ids.add(cid)
            result = chunk.copy()
            result["score"] = round(score, 4)
            result["dense_score"] = round(d_s, 4)
            result["bm25_score"] = round(b_s, 4)
            result["retrieval_mode"] = retrieval_mode
            result["reranked"] = use_reranker
            result["relevance_percent"] = round(min(score, 1.0) * 100, 1)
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
