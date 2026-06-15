from dataclasses import dataclass

from src.breast_cancer_ml.analysis import DataAnalyzer
from src.breast_cancer_ml.config import ProjectConfig
from src.breast_cancer_ml.data_loader import BreastCancerDataLoader, DatasetInfo
from src.breast_cancer_ml.preprocessing import DataPreprocessor
from src.breast_cancer_ml.training import ModelTrainer, TrainingResults


@dataclass
class PipelineResults:
    dataset_info: DatasetInfo
    best_model_name: str
    best_accuracy: float


class BreastCancerPipeline:
    def __init__(self, config: ProjectConfig | None = None) -> None:
        self.config = config or ProjectConfig()
        self.loader = BreastCancerDataLoader()
        self.analyzer = DataAnalyzer(self.config.output_dir, self.config.target_column)
        self.preprocessor = DataPreprocessor(self.config)
        self.trainer = ModelTrainer(self.config)

    def run(self) -> PipelineResults:
        data, dataset_info = self.loader.load()
        self.analyzer.save_analysis(data)
        prepared_data = self.preprocessor.prepare(data)
        training_results: TrainingResults = self.trainer.train_and_evaluate(prepared_data)

        return PipelineResults(
            dataset_info=dataset_info,
            best_model_name=training_results.best_model_name,
            best_accuracy=training_results.best_accuracy,
        )
