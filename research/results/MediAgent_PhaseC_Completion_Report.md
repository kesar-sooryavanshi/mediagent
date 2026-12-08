# MediAgent — Phase C Completion Report: Advanced Evidence-Based RAG Pipeline

**Date:** 2026-12-08  
**Status:** **COMPLETE** (Implemented, Benchmarked, and Verified via `pytest`)

---

## 1. Upgraded RAG Architecture

```
PDF / TXT / MD Document
  └─> Document Processor (pypdf + SHA-256 duplicate check + version tracking)
        └─> Chunking Engine (Fixed | Recursive | Semantic) + Metadata (chunk_id, section, page, year)
              └─> Dual Index:
                    ├─> Vector Store (TF-IDF | SVD-Dense | Medical-Weighted | SentenceTransformers*)
                    └─> Okapi BM25 Index (k1=1.5, b=0.75)
                          └─> Hybrid RRF Retrieval + Metadata Filtering + Optional Reranker
                                └─> EvidenceAgent -> Triage, Safety, Critic, Consensus, Report
```
*\*`sentence-transformers` is supported when installed; `venv` currently runs in offline sklearn/NumPy mode.*

## 2. Implemented Components

1. **Document Ingestion & Chunking** ([document_processor.py](file:///c:/Users/Pintoo%20Kumar/OneDrive/Desktop/Projects/mediagent/backend/app/retrieval/document_processor.py)):
   - Added `compute_document_sha256` duplicate detection, `doc_version` tracking, `extract_section_heading`, `recursive_character_chunking`, and `semantic_chunking` alongside `chunk_text` (fixed-size).
2. **Vector DB, BM25, Hybrid RRF & Reranking** ([vector_store.py](file:///c:/Users/Pintoo%20Kumar/OneDrive/Desktop/Projects/mediagent/backend/app/retrieval/vector_store.py)):
   - Added `_BM25Index`, configurable `_EmbeddingBackend` (`tfidf`, `svd_dense`, `medical_weighted`), Hybrid Reciprocal Rank Fusion (`retrieval_mode="hybrid"`), clinical cross-signal reranker (`use_reranker`), metadata filtering (`filters`), `delete_document`, `update_document`, and persistent `.npz` + `.json` index caching (`save_index`, `load_index`).
3. **Evaluation Dataset & Benchmark Runner**:
   - [rag_eval_dataset.py](file:///c:/Users/Pintoo%20Kumar/OneDrive/Desktop/Projects/mediagent/backend/app/evaluation/datasets/rag_eval_dataset.py): 15 reproducible queries (13 in-scope clinical + 2 out-of-scope).
   - [rag_evaluator.py](file:///c:/Users/Pintoo%20Kumar/OneDrive/Desktop/Projects/mediagent/backend/app/evaluation/runners/rag_evaluator.py): Empirical benchmark saved in [rag_evaluation_v2.json](file:///c:/Users/Pintoo%20Kumar/OneDrive/Desktop/Projects/mediagent/research/results/rag_evaluation_v2.json).

## 3. Empirical Benchmark Results (Actual Measured Runs)

- **Chunking Comparison (Hybrid + Rerank):**
  - `recursive`: **P@3 = 0.7692**, Recall@3 = 1.0, MRR = 1.0, Latency = 3.765 ms (23 chunks)
  - `semantic`: P@3 = 0.6410, Recall@3 = 1.0, MRR = 1.0, Latency = 3.882 ms (19 chunks)
  - `fixed`: P@3 = 0.6410, Recall@3 = 1.0, MRR = 1.0, Latency = 3.876 ms (17 chunks)
- **Embedding Comparison (Dense, No Rerank):**
  - `tfidf` (dim=734, build=8.57 ms): **P@3 = 0.7949**, MRR = 1.0, Latency = 2.649 ms
  - `svd_dense` (dim=22, build=361.16 ms): **P@3 = 0.7949**, MRR = 1.0, Context Rel = 0.5602, Latency = 2.636 ms
  - `medical_weighted` (dim=726, build=9.97 ms): P@3 = 0.7436, MRR = 1.0, Latency = 3.115 ms
- **Retrieval Comparison:**
  - `hybrid` (RRF): **P@3 = 0.7949**, MRR = 1.0, Unsupported Rejection = 1.0, Latency = 3.473 ms
  - `bm25`: P@3 = 0.7692, MRR = 1.0, Latency = 0.557 ms
  - `dense`: P@3 = 0.7436, MRR = 1.0, Latency = 2.819 ms
- **Reranking Ablation:**
  - `without_reranker`: **P@3 = 0.7949**, Latency = 3.701 ms
  - `with_reranker`: P@3 = 0.7692, Latency = 4.018 ms *(lightweight token-overlap reranker did not improve over RRF on this small corpus; kept optional).*

## 4. Limitations
- Evaluation was conducted on the 8-passage seeded corpus + 15 controlled queries without `sentence-transformers` / PubMedBERT neural weights installed in `venv`. Retrieval metrics verify citation/grounding behavior in software, not clinical validity.
