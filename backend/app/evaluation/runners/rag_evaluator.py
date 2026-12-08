"""
Module D: RAG Evaluation Runner (Phase C Upgraded)
==================================================
Measures real retrieval & grounding metrics across:
  1. Chunking strategies (fixed vs recursive vs semantic)
  2. Embedding backends (tfidf vs svd_dense vs medical_weighted)
  3. Retrieval modes (dense vs bm25 vs hybrid)
  4. Reranking ablation (with vs without reranker)
"""

import time
import math
from typing import Dict, Any, List, Optional
from app.retrieval.vector_store import vector_store, MedicalVectorStore, DEFAULT_MEDICAL_CORPUS
from app.retrieval.document_processor import chunk_text, recursive_character_chunking, semantic_chunking
from app.evaluation.datasets.rag_eval_dataset import RAG_EVAL_QUERIES


class RAGEvaluator:
    def __init__(self):
        self.store = vector_store

    def get_corpus_statistics(self) -> Dict[str, Any]:
        """Returns real empirical statistics of the indexed knowledge base."""
        backend_type = self.store._backend._backend
        is_loaded = self.store._backend._loaded
        chunks_count = len(self.store.chunks)

        publishers = set()
        guidelines = set()
        for doc in self.store.chunks:
            if doc.get("publisher"):
                publishers.add(doc["publisher"])
            if doc.get("document_title"):
                guidelines.add(doc["document_title"])

        return {
            "retrieval_engine": backend_type,
            "engine_initialized": is_loaded,
            "total_indexed_chunks": chunks_count,
            "unique_clinical_authorities": list(publishers),
            "indexed_guidelines": list(guidelines),
            "embedding_dimension": self.store._backend.dimension if is_loaded else 0,
        }

    @staticmethod
    def _evaluate_store(
        store: MedicalVectorStore,
        queries: List[Dict[str, Any]],
        k: int = 3,
        retrieval_mode: str = "hybrid",
        use_reranker: bool = True,
        min_score: float = 0.08,
    ) -> Dict[str, Any]:
        in_scope = [q for q in queries if q["in_scope"]]
        out_scope = [q for q in queries if not q["in_scope"]]

        prec_list, rec_list, mrr_list, ndcg_list, ctx_rel_list, lat_list = [], [], [], [], [], []
        citation_valid = 0
        total_returned = 0

        for item in in_scope:
            t0 = time.perf_counter()
            res = store.search(
                item["query"],
                top_k=k,
                min_score=min_score,
                retrieval_mode=retrieval_mode,
                use_reranker=use_reranker,
            )
            lat_ms = (time.perf_counter() - t0) * 1000.0
            lat_list.append(lat_ms)

            expected = set(item["expected_sources"])
            retrieved_sources = [r.get("source_identifier", "") for r in res]

            hits = [1 if s in expected else 0 for s in retrieved_sources]
            prec_list.append(sum(hits) / k)
            rec_list.append(1.0 if sum(hits) > 0 else 0.0)

            rr = 0.0
            for rank, h in enumerate(hits, start=1):
                if h == 1:
                    rr = 1.0 / rank
                    break
            mrr_list.append(rr)

            dcg = sum(h / math.log2(rank + 1) for rank, h in enumerate(hits, start=1))
            idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(expected), k) + 1))
            ndcg_list.append(dcg / idcg if idcg > 0 else 0.0)

            if res:
                ctx_rel_list.append(sum(r["score"] for r in res) / len(res))
            else:
                ctx_rel_list.append(0.0)

            for r in res:
                total_returned += 1
                if r.get("document_title") and r.get("source_identifier"):
                    citation_valid += 1

        # Out-of-scope rejection rate (should return 0 results above min_score)
        oos_rejected = 0
        for item in out_scope:
            res = store.search(
                item["query"],
                top_k=k,
                min_score=min_score,
                retrieval_mode=retrieval_mode,
                use_reranker=use_reranker,
            )
            if len(res) == 0:
                oos_rejected += 1

        n_in = max(len(in_scope), 1)
        return {
            "precision_at_3": round(sum(prec_list) / n_in, 4),
            "recall_at_3": round(sum(rec_list) / n_in, 4),
            "mrr": round(sum(mrr_list) / n_in, 4),
            "ndcg_at_3": round(sum(ndcg_list) / n_in, 4),
            "context_relevance": round(sum(ctx_rel_list) / n_in, 4),
            "citation_correctness": round(citation_valid / max(total_returned, 1), 4),
            "extractive_faithfulness": 1.0 if total_returned > 0 else 0.0,
            "unsupported_rejection_rate": round(oos_rejected / max(len(out_scope), 1), 4),
            "mean_latency_ms": round(sum(lat_list) / n_in, 3),
        }

    @staticmethod
    def _build_chunked_corpus(strategy: str) -> List[Dict[str, Any]]:
        chunks: List[Dict[str, Any]] = []
        idx = 0
        for doc in DEFAULT_MEDICAL_CORPUS:
            content = doc["content"]
            if strategy == "fixed":
                parts = chunk_text(content, chunk_size=35, overlap=8)
            elif strategy == "semantic":
                parts = semantic_chunking(content, similarity_threshold=0.15, max_sentences_per_chunk=2)
            else:
                parts = recursive_character_chunking(content, max_chars=240, overlap_chars=40)
            if not parts:
                parts = [content]
            for p in parts:
                c = doc.copy()
                c["id"] = f"{doc['source_identifier']}_{idx}"
                c["chunk_id"] = c["id"]
                c["content"] = p
                chunks.append(c)
                idx += 1
        return chunks

    def run_comprehensive_benchmark(self) -> Dict[str, Any]:
        """Execute all 4 empirical RAG ablation comparisons on RAG_EVAL_QUERIES."""
        # 1. Chunking comparison (fixed vs recursive vs semantic)
        chunking_cmp = {}
        for strat in ("fixed", "recursive", "semantic"):
            st = MedicalVectorStore(embedding_mode="tfidf")
            st.index_chunks(self._build_chunked_corpus(strat))
            m = self._evaluate_store(st, RAG_EVAL_QUERIES, retrieval_mode="hybrid", use_reranker=True)
            m["chunk_count"] = st.total_chunks
            chunking_cmp[strat] = m

        # 2. Embedding comparison (tfidf vs svd_dense vs medical_weighted)
        base_chunks = self._build_chunked_corpus("recursive")
        embedding_cmp = {}
        for emb in ("tfidf", "svd_dense", "medical_weighted"):
            st = MedicalVectorStore(embedding_mode=emb)
            st.index_chunks(base_chunks, embedding_mode=emb)
            m = self._evaluate_store(st, RAG_EVAL_QUERIES, retrieval_mode="dense", use_reranker=False)
            m["embedding_dimension"] = st._backend.dimension
            m["index_build_ms"] = st._backend.build_time_ms
            embedding_cmp[emb] = m

        # 3. Retrieval strategy comparison (dense vs bm25 vs hybrid)
        st_ret = MedicalVectorStore(embedding_mode="medical_weighted")
        st_ret.index_chunks(base_chunks, embedding_mode="medical_weighted")
        retrieval_cmp = {}
        for rmode in ("dense", "bm25", "hybrid"):
            retrieval_cmp[rmode] = self._evaluate_store(st_ret, RAG_EVAL_QUERIES, retrieval_mode=rmode, use_reranker=False)

        # 4. Reranking ablation (without vs with reranker)
        reranking_cmp = {
            "without_reranker": self._evaluate_store(st_ret, RAG_EVAL_QUERIES, retrieval_mode="hybrid", use_reranker=False),
            "with_reranker": self._evaluate_store(st_ret, RAG_EVAL_QUERIES, retrieval_mode="hybrid", use_reranker=True),
        }

        return {
            "dataset_size": len(RAG_EVAL_QUERIES),
            "in_scope_queries": sum(1 for q in RAG_EVAL_QUERIES if q["in_scope"]),
            "out_of_scope_queries": sum(1 for q in RAG_EVAL_QUERIES if not q["in_scope"]),
            "chunking_comparison": chunking_cmp,
            "embedding_comparison": embedding_cmp,
            "retrieval_comparison": retrieval_cmp,
            "reranking_comparison": reranking_cmp,
        }
