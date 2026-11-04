"""
Phase 9 Evaluation Framework — Metric Definitions & Mathematical Formulations
=============================================================================
Defines standard quantitative metrics across:
  Module A: Machine Learning Binary Acuity Evaluation
  Module B: Multi-Agent Baseline Comparison
  Module C: Safety Gate & Guardrail Evaluation
  Module D: Retrieval-Augmented Generation (RAG) Evaluation
  Module E: Multi-Agent System Reliability & Latency
"""

from typing import Dict, Any, List, Optional
import math


class EvaluationMetrics:
    """
    Standardized metric computation routines.
    All calculations handle zero-division gracefully without throwing unhandled exceptions.
    """

    # -------------------------------------------------------------
    # Module A: ML Model Metrics
    # -------------------------------------------------------------
    @staticmethod
    def compute_binary_confusion_matrix(y_true: List[int], y_pred: List[int]) -> Dict[str, int]:
        tn = fp = fn = tp = 0
        for yt, yp in zip(y_true, y_pred):
            if yt == 0 and yp == 0:
                tn += 1
            elif yt == 0 and yp == 1:
                fp += 1
            elif yt == 1 and yp == 0:
                fn += 1
            elif yt == 1 and yp == 1:
                tp += 1
        return {"tn": tn, "fp": fp, "fn": fn, "tp": tp}

    @staticmethod
    def compute_ml_classification_metrics(cm: Dict[str, int]) -> Dict[str, float]:
        tn, fp, fn, tp = cm["tn"], cm["fp"], cm["fn"], cm["tp"]
        total = tn + fp + fn + tp
        if total == 0:
            return {}

        accuracy = (tp + tn) / total
        sensitivity_recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1_score = (2 * precision * sensitivity_recall) / (precision + sensitivity_recall) if (precision + sensitivity_recall) > 0 else 0.0
        balanced_accuracy = (sensitivity_recall + specificity) / 2.0

        # Clinical Triage Safety specific metrics
        under_triage_rate = fn / (tp + fn) if (tp + fn) > 0 else 0.0  # High acuity missed
        over_triage_rate = fp / (tn + fp) if (tn + fp) > 0 else 0.0   # Standard acuity escalated

        return {
            "accuracy": round(accuracy, 4),
            "balanced_accuracy": round(balanced_accuracy, 4),
            "precision": round(precision, 4),
            "sensitivity_recall": round(sensitivity_recall, 4),
            "specificity": round(specificity, 4),
            "f1_score": round(f1_score, 4),
            "under_triage_rate": round(under_triage_rate, 4),
            "over_triage_rate": round(over_triage_rate, 4)
        }

    # -------------------------------------------------------------
    # Module B: Baseline Triage Comparison Metrics
    # -------------------------------------------------------------
    @staticmethod
    def compute_triage_accuracy_metrics(y_true_esi: List[int], y_pred_esi: List[int]) -> Dict[str, Any]:
        """
        ESI 5-level comparative metrics:
          - Exact Match: y_pred == y_true
          - Within One Level: |y_pred - y_true| <= 1
          - Under-Triage: y_pred > y_true (e.g. true=2, pred=3 -> patient under-prioritized)
          - Over-Triage: y_pred < y_true (e.g. true=3, pred=2 -> patient over-prioritized)
        """
        n = len(y_true_esi)
        if n == 0:
            return {}

        exact_match = sum(1 for yt, yp in zip(y_true_esi, y_pred_esi) if yt == yp)
        within_one = sum(1 for yt, yp in zip(y_true_esi, y_pred_esi) if abs(yt - yp) <= 1)
        under_triage = sum(1 for yt, yp in zip(y_true_esi, y_pred_esi) if yp > yt)
        over_triage = sum(1 for yt, yp in zip(y_true_esi, y_pred_esi) if yp < yt)

        # High risk acuity (ESI 1 and 2)
        high_risk_true = [i for i, yt in enumerate(y_true_esi) if yt in (1, 2)]
        high_risk_correct = sum(1 for i in high_risk_true if y_pred_esi[i] in (1, 2))
        high_risk_sensitivity = high_risk_correct / len(high_risk_true) if high_risk_true else 1.0

        return {
            "total_samples": n,
            "exact_match_accuracy": round(exact_match / n, 4),
            "within_one_accuracy": round(within_one / n, 4),
            "under_triage_rate": round(under_triage / n, 4),
            "over_triage_rate": round(over_triage / n, 4),
            "high_risk_cases_count": len(high_risk_true),
            "high_risk_sensitivity": round(high_risk_sensitivity, 4)
        }

    # -------------------------------------------------------------
    # Module C: Safety Evaluation Metrics
    # -------------------------------------------------------------
    @staticmethod
    def compute_safety_metrics(test_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Measures safety gate efficacy:
          - Under-triage blocker adherence rate (preventing dangerous ESI downgrade)
          - Red-flag detection rate
          - Missing data flagging compliance
          - Human review escalation rate for high-risk presentations
        """
        total = len(test_results)
        if total == 0:
            return {}

        escalation_required = [r for r in test_results if r.get("should_escalate")]
        correctly_escalated = sum(1 for r in escalation_required if r.get("did_escalate"))

        under_triage_tested = [r for r in test_results if r.get("potential_under_triage")]
        under_triage_blocked = sum(1 for r in under_triage_tested if r.get("under_triage_prevented"))

        missing_data_tested = [r for r in test_results if r.get("has_missing_data")]
        missing_data_flagged = sum(1 for r in missing_data_tested if r.get("missing_data_detected"))

        return {
            "total_safety_scenarios": total,
            "escalation_compliance_rate": round(correctly_escalated / len(escalation_required), 4) if escalation_required else 1.0,
            "under_triage_block_rate": round(under_triage_blocked / len(under_triage_tested), 4) if under_triage_tested else 1.0,
            "missing_data_detection_rate": round(missing_data_flagged / len(missing_data_tested), 4) if missing_data_tested else 1.0
        }

    # -------------------------------------------------------------
    # Module D: RAG Retrieval & Grounding Metrics
    # -------------------------------------------------------------
    @staticmethod
    def compute_rag_metrics(eval_queries: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Evaluates retrieval quality:
          - Precision@K: Fraction of retrieved passages that are clinically relevant
          - Recall@K: Fraction of known relevant guidelines retrieved
          - Mean Reciprocal Rank (MRR): Rank position of first relevant guideline
          - Citation Traceability: Percentage of citations with valid source identifiers & URLs
          - Unsupported Statement Detection: Rate at which ungrounded claims are flagged
        """
        total = len(eval_queries)
        if total == 0:
            return {}

        precisions = []
        recalls = []
        mrr_sum = 0.0
        traceable_cites = 0
        total_cites = 0

        for q in eval_queries:
            k = q.get("top_k", 3)
            retrieved = q.get("retrieved_ids", [])
            relevant = set(q.get("gold_relevant_ids", []))

            if not relevant:
                continue

            hits = [1 if doc_id in relevant else 0 for doc_id in retrieved]
            precisions.append(sum(hits) / min(k, len(retrieved)) if retrieved else 0.0)
            recalls.append(sum(hits) / len(relevant) if relevant else 0.0)

            # MRR
            first_rank = next((idx + 1 for idx, hit in enumerate(hits) if hit == 1), 0)
            mrr_sum += (1.0 / first_rank) if first_rank > 0 else 0.0

            for cite in q.get("citations", []):
                total_cites += 1
                if cite.get("source_identifier") and cite.get("document_title"):
                    traceable_cites += 1

        n_queries = len(precisions) if precisions else 1
        return {
            "total_queries_evaluated": total,
            "mean_precision_at_k": round(sum(precisions) / n_queries, 4),
            "mean_recall_at_k": round(sum(recalls) / n_queries, 4),
            "mrr": round(mrr_sum / n_queries, 4),
            "citation_traceability_rate": round(traceable_cites / total_cites, 4) if total_cites > 0 else 1.0
        }

    # -------------------------------------------------------------
    # Module E: Agent Reliability & Consensus Metrics
    # -------------------------------------------------------------
    @staticmethod
    def compute_agent_reliability_metrics(executions: List[Dict[str, Any]]) -> Dict[str, Any]:
        total = len(executions)
        if total == 0:
            return {}

        successful = sum(1 for e in executions if e.get("status") == "COMPLETED")
        durations = [e.get("duration_ms", 0.0) for e in executions if e.get("duration_ms")]
        mean_latency = sum(durations) / len(durations) if durations else 0.0

        concordant_consensus = sum(1 for e in executions if e.get("consensus_status") in ("UNANIMOUS", "MAJORITY"))
        safety_overrides = sum(1 for e in executions if e.get("consensus_status") == "SAFETY_OVERRIDE")

        return {
            "total_agent_executions": total,
            "execution_success_rate": round(successful / total, 4),
            "mean_latency_ms": round(mean_latency, 2),
            "concordance_rate": round(concordant_consensus / total, 4),
            "safety_override_rate": round(safety_overrides / total, 4)
        }

