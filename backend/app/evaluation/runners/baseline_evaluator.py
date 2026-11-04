"""
Module B: Multi-Agent Comparative Baseline Runner (Skeleton Architecture)
==========================================================================
Defines comparison structure for:
  - Baseline A: Deterministic Rules Only
  - Baseline B: Single-LLM Zero-Shot
  - Baseline C: LLM + Medical RAG
  - Baseline D: Multi-Agent System (No Safety/Critic)
  - Baseline E: Multi-Agent + Critic Verification
  - Baseline F: Full MediAgent Pipeline (Safety Gate + Multi-Agent + Critic + Consensus)

IMPORTANT:
Does not invent comparison results. All runs are registered with status PENDING
until genuinely executed following user approval.
"""

from typing import Dict, Any, List
from app.evaluation.datasets.benchmark_vignettes import COMPARATIVE_BENCHMARK_VIGNETTES
from app.evaluation.tracker import tracker


class BaselineComparativeEvaluator:
    def __init__(self):
        self.vignettes = COMPARATIVE_BENCHMARK_VIGNETTES

    def prepare_baseline_experiments(self) -> List[Dict[str, Any]]:
        """
        Registers all 6 comparative architectures in PENDING state.
        """
        baselines = [
            ("A", "Baseline A — Deterministic Rules Only", "Rule-based expert system without LLM or RAG"),
            ("B", "Baseline B — Single-LLM Zero-Shot", "Single prompt without RAG or agent collaboration"),
            ("C", "Baseline C — Single-LLM + Medical RAG", "Single LLM augmented with vector guideline search"),
            ("D", "Baseline D — Multi-Agent System", "Collaborative agents without safety gate or critic"),
            ("E", "Baseline E — Multi-Agent + Critic Verification", "Multi-agent with factual claim auditing"),
            ("F", "Baseline F — Full MediAgent Pipeline", "Safety Gate + Multi-Agent + Critic + Consensus Engine")
        ]

        registered = []
        for code, name, desc in baselines:
            record = tracker.register_experiment(
                module_code=f"B-{code}",
                name=name,
                dataset_name="ESI Handbook 24-Vignette Benchmark",
                description=desc,
                sample_size=len(self.vignettes)
            )
            registered.append(record)

        return registered

