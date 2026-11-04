"""
Phase 9 Evaluation Framework — Experiment Lifecycle & Status Tracker
=====================================================================
Ensures:
- Experiments are initialized with status "PENDING"
- Results are only recorded upon genuine execution
- Zero fabrication: no simulated metrics are recorded as completed experiments
- Persists run metadata and outputs to JSON in `evaluation/results/`
"""

import json
import uuid
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional
from pathlib import Path
from app.evaluation.config import RESULTS_OUTPUT_DIR, RESEARCH_DISCLAIMER


class ExperimentTracker:
    def __init__(self, output_dir: Optional[Path] = None):
        self.output_dir = output_dir or RESULTS_OUTPUT_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.registry_file = self.output_dir / "experiment_registry.json"
        self._ensure_registry()

    def _ensure_registry(self):
        if not self.registry_file.exists():
            self._save_registry({
                "initialized_at": datetime.now(timezone.utc).isoformat(),
                "experiments": {}
            })

    def _load_registry(self) -> Dict[str, Any]:
        try:
            with open(self.registry_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {"experiments": {}}

    def _save_registry(self, data: Dict[str, Any]):
        with open(self.registry_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def register_experiment(
        self,
        module_code: str,
        name: str,
        dataset_name: str,
        description: str,
        sample_size: int = 0
    ) -> Dict[str, Any]:
        """
        Creates a new experiment entry strictly in PENDING state.
        """
        exp_id = f"EXP-{module_code}-{uuid.uuid4().hex[:8]}"
        record = {
            "experiment_id": exp_id,
            "experiment_name": name,
            "module_code": module_code,
            "status": "PENDING",  # Strictly PENDING until genuinely executed
            "dataset_name": dataset_name,
            "sample_size": sample_size,
            "description": description,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "completed_at": None,
            "metrics": None,
            "research_disclaimer": RESEARCH_DISCLAIMER
        }

        registry = self._load_registry()
        registry["experiments"][exp_id] = record
        self._save_registry(registry)
        return record

    def update_status(self, experiment_id: str, status: str, metrics: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        registry = self._load_registry()
        if experiment_id not in registry["experiments"]:
            return None

        exp = registry["experiments"][experiment_id]
        exp["status"] = status
        if status in ("COMPLETED", "FAILED"):
            exp["completed_at"] = datetime.now(timezone.utc).isoformat()
        if metrics is not None:
            exp["metrics"] = metrics

        self._save_registry(registry)

        # Save individual experiment output file
        exp_file = self.output_dir / f"{experiment_id}.json"
        with open(exp_file, "w", encoding="utf-8") as f:
            json.dump(exp, f, indent=2)

        return exp

    def list_experiments(self) -> List[Dict[str, Any]]:
        registry = self._load_registry()
        return list(registry.get("experiments", {}).values())

    def get_experiment(self, experiment_id: str) -> Optional[Dict[str, Any]]:
        registry = self._load_registry()
        return registry.get("experiments", {}).get(experiment_id)


tracker = ExperimentTracker()

