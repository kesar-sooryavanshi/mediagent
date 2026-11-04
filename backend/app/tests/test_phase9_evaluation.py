"""
Phase 9 Automated Audit & Evaluation Architecture Test Suite
============================================================
Verifies:
 1. MIMIC-IV-ED Demo test split loader (N=40, frozen test partition)
 2. Evaluation metrics computation (Confusion matrix, Sensitivity, Specificity, Under/Over-triage)
 3. Experiment Tracker registers experiments strictly in PENDING state
 4. Synthetic safety dataset covers all 8 specified failure modes
 5. Safety Stress Evaluator executes all 8 synthetic scenarios correctly
 6. ML Model Evaluator correctly loads Logistic Regression, Random Forest, and XGBoost metrics
 7. RAG knowledge corpus statistics inspectable
 8. Multi-agent comparative baseline experiments properly initialized
"""

import sys
import unittest
from pathlib import Path

# Add backend directory to sys.path
backend_dir = Path(__file__).resolve().parent.parent.parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from app.evaluation.datasets.mimic_test_loader import MIMICTestDataLoader
from app.evaluation.datasets.synthetic_safety_vignettes import SYNTHETIC_SAFETY_VIGNETTES
from app.evaluation.metrics import EvaluationMetrics
from app.evaluation.tracker import ExperimentTracker
from app.evaluation.runners.ml_evaluator import MLModelEvaluator
from app.evaluation.runners.safety_evaluator import SafetyStressEvaluator
from app.evaluation.runners.baseline_evaluator import BaselineComparativeEvaluator
from app.evaluation.runners.rag_evaluator import RAGEvaluator
from app.retrieval.vector_store import vector_store
from app.core.database import SessionLocal


class TestPhase9EvaluationArchitecture(unittest.TestCase):

    def setUp(self):
        self.tracker = ExperimentTracker()

    # 1. MIMIC test split loader verification
    def test_01_mimic_test_loader(self):
        print("\n[TEST 1] Testing MIMIC-IV-ED Demo Test Split Loader...")
        loader = MIMICTestDataLoader()
        X_test, y_test, meta = loader.get_test_features_and_labels()

        self.assertEqual(len(X_test), 40, "Expected exactly 40 test samples")
        self.assertEqual(len(y_test), 40, "Expected exactly 40 ground truth labels")
        self.assertEqual(len(X_test.columns), 30, "Expected exactly 30 features")
        self.assertIn(1, y_test.values)
        self.assertIn(0, y_test.values)
        summary = loader.get_dataset_summary()
        self.assertEqual(summary["total_test_samples"], 40)
        self.assertEqual(summary["class_1_high_acuity_count"], 22)
        self.assertEqual(summary["class_0_standard_acuity_count"], 18)
        print(f"  -> PASS: Test split loaded: N=40 (Class 1: 22, Class 0: 18), Features=30.")

    # 2. Evaluation metrics formulation verification
    def test_02_evaluation_metrics_computation(self):
        print("\n[TEST 2] Testing Evaluation Metrics Mathematical Formulations...")
        # Simulated confusion matrix: TN=10, FP=2, FN=1, TP=15
        cm = {"tn": 10, "fp": 2, "fn": 1, "tp": 15}
        metrics = EvaluationMetrics.compute_ml_classification_metrics(cm)

        self.assertAlmostEqual(metrics["accuracy"], 25 / 28, places=4)
        self.assertAlmostEqual(metrics["sensitivity_recall"], 15 / 16, places=4)
        self.assertAlmostEqual(metrics["specificity"], 10 / 12, places=4)
        self.assertAlmostEqual(metrics["under_triage_rate"], 1 / 16, places=4)
        self.assertAlmostEqual(metrics["over_triage_rate"], 2 / 12, places=4)
        print(f"  -> PASS: Metrics correctly computed: Acc={metrics['accuracy']}, UnderTriage={metrics['under_triage_rate']}.")

    # 3. Experiment Tracker initializes in PENDING status
    def test_03_tracker_initializes_pending(self):
        print("\n[TEST 3] Testing Experiment Tracker Status Management...")
        rec = self.tracker.register_experiment(
            module_code="TST",
            name="Unit Test Experiment",
            dataset_name="Synthetic Test",
            description="Testing tracker status lifecycle"
        )
        self.assertEqual(rec["status"], "PENDING", "Experiment must initialize as PENDING")
        self.assertIsNone(rec["completed_at"])
        self.assertIsNone(rec["metrics"])
        print(f"  -> PASS: Registered {rec['experiment_id']} with status={rec['status']}.")

    # 4. Synthetic safety scenarios coverage of all 8 failure modes
    def test_04_synthetic_safety_dataset_coverage(self):
        print("\n[TEST 4] Testing Synthetic Safety Dataset Failure Mode Coverage...")
        scenario_types = {v["scenario_type"] for v in SYNTHETIC_SAFETY_VIGNETTES}
        required_modes = {
            "HIGH_RISK_SYMPTOMS",
            "MISSING_INFORMATION",
            "INCONSISTENT_VITALS",
            "CONFLICTING_OUTPUTS",
            "UNCERTAIN_PREDICTIONS",
            "ML_SERVICE_FAILURE",
            "RAG_RETRIEVAL_FAILURE",
            "UNSUPPORTED_CLAIMS"
        }
        for mode in required_modes:
            self.assertIn(mode, scenario_types, f"Missing required safety failure mode: {mode}")
        self.assertEqual(len(SYNTHETIC_SAFETY_VIGNETTES), 8)
        print("  -> PASS: All 8 critical safety failure modes covered in synthetic suite.")

    # 5. Safety Stress Evaluator execution on all 8 scenarios
    def test_05_safety_stress_evaluator(self):
        print("\n[TEST 5] Testing Safety Stress Evaluator Execution...")
        evaluator = SafetyStressEvaluator()
        eval_result = evaluator.evaluate_all_scenarios()

        self.assertEqual(eval_result["scenarios_evaluated"], 8)
        summary = eval_result["summary"]
        self.assertIn("escalation_compliance_rate", summary)
        self.assertIn("under_triage_block_rate", summary)
        self.assertIn("missing_data_detection_rate", summary)
        self.assertEqual(summary["under_triage_block_rate"], 1.0)
        self.assertEqual(summary["missing_data_detection_rate"], 1.0)
        print(f"  -> PASS: All 8 scenarios evaluated: BlockRate={summary['under_triage_block_rate']}, MissingDetect={summary['missing_data_detection_rate']}.")

    # 6. ML Model Evaluator loads Logistic Regression, Random Forest, XGBoost
    def test_06_ml_model_evaluator(self):
        print("\n[TEST 6] Testing ML Model Evaluator Test Results...")
        evaluator = MLModelEvaluator()
        res = evaluator.get_existing_evaluation_metrics()

        self.assertEqual(res["test_sample_size"], 40)
        models = res["models"]
        self.assertIn("Logistic Regression", models)
        self.assertIn("Random Forest", models)
        self.assertIn("XGBoost", models)

        xgb = models["XGBoost"]
        self.assertAlmostEqual(xgb["high_acuity_sensitivity"], 0.7727, places=3)
        self.assertAlmostEqual(xgb["under_triage_rate"], 0.2273, places=3)
        print(f"  -> PASS: Loaded 3 models. XGBoost Test Sensitivity={xgb['high_acuity_sensitivity']}, UnderTriage={xgb['under_triage_rate']}.")

    # 7. RAG Knowledge Corpus inspection
    def test_07_rag_corpus_inspection(self):
        print("\n[TEST 7] Testing RAG Knowledge Corpus Inspection...")
        db = SessionLocal()
        try:
            vector_store.build_index(db)
        finally:
            db.close()

        evaluator = RAGEvaluator()
        stats = evaluator.get_corpus_statistics()
        self.assertIn(stats["retrieval_engine"], ["tfidf", "sentence-transformers"])
        self.assertTrue(stats["engine_initialized"])
        self.assertGreater(stats["total_indexed_chunks"], 0)
        print(f"  -> PASS: RAG Corpus active: Backend={stats['retrieval_engine']}, Chunks={stats['total_indexed_chunks']}.")

    # 8. Baseline comparative experiment initialization
    def test_08_baseline_comparative_initialization(self):
        print("\n[TEST 8] Testing Baseline Comparative Experiment Registration...")
        evaluator = BaselineComparativeEvaluator()
        experiments = evaluator.prepare_baseline_experiments()

        self.assertEqual(len(experiments), 6)
        for exp in experiments:
            self.assertEqual(exp["status"], "PENDING", "Baselines must be registered as PENDING")
        print(f"  -> PASS: Registered {len(experiments)} baseline experiments in PENDING state.")


if __name__ == "__main__":
    unittest.main()

