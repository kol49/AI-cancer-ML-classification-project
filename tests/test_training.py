from pathlib import Path

from src.breast_cancer_ml.config import ProjectConfig
from src.breast_cancer_ml.data_loader import BreastCancerDataLoader
from src.breast_cancer_ml.preprocessing import DataPreprocessor
from src.breast_cancer_ml.training import ModelTrainer


def test_training_produces_metrics_and_model_file(tmp_path: Path) -> None:
    config = ProjectConfig(output_dir=tmp_path)
    data, _ = BreastCancerDataLoader().load()
    prepared = DataPreprocessor(config).prepare(data)

    results = ModelTrainer(config).train_and_evaluate(prepared)

    assert results.best_accuracy >= 0.90
    assert results.best_model_name in results.metrics
    assert (tmp_path / "model_metrics.json").exists()
    assert (tmp_path / "model_comparison.csv").exists()
    assert (tmp_path / "best_model.joblib").exists()
