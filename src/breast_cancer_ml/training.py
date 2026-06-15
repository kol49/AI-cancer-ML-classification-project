import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.breast_cancer_ml.config import ProjectConfig
from src.breast_cancer_ml.preprocessing import PreparedData


@dataclass
class TrainingResults:
    best_model_name: str
    best_accuracy: float
    metrics: dict[str, dict]


class ModelTrainer:
    def __init__(self, config: ProjectConfig) -> None:
        self.config = config

    def train_and_evaluate(self, prepared_data: PreparedData) -> TrainingResults:
        models = self._build_models()
        metrics: dict[str, dict] = {}
        best_name = ""
        best_accuracy = -1.0
        best_model: GridSearchCV | None = None

        for name, model in models.items():
            model.fit(prepared_data.x_train, prepared_data.y_train)
            predictions = model.predict(prepared_data.x_test)
            accuracy = accuracy_score(prepared_data.y_test, predictions)

            metrics[name] = {
                "best_parameters": model.best_params_,
                "accuracy": accuracy,
                "classification_report": classification_report(
                    prepared_data.y_test,
                    predictions,
                    output_dict=True,
                    zero_division=0,
                ),
                "confusion_matrix": confusion_matrix(prepared_data.y_test, predictions).tolist(),
            }

            if accuracy > best_accuracy:
                best_name = name
                best_accuracy = accuracy
                best_model = model

        self._save_metrics(metrics, prepared_data)
        self._save_best_model(best_model)

        return TrainingResults(
            best_model_name=best_name,
            best_accuracy=best_accuracy,
            metrics=metrics,
        )

    def _build_models(self) -> dict[str, GridSearchCV]:
        return {
            "logistic_regression": GridSearchCV(
                Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        ("classifier", LogisticRegression(max_iter=3000, random_state=self.config.random_state)),
                    ]
                ),
                param_grid={
                    "classifier__C": [0.1, 1.0, 10.0],
                    "classifier__solver": ["liblinear", "lbfgs"],
                },
                cv=5,
                scoring="accuracy",
            ),
            "random_forest": GridSearchCV(
                RandomForestClassifier(random_state=self.config.random_state),
                param_grid={
                    "n_estimators": [100, 200],
                    "max_depth": [None, 4, 8],
                    "min_samples_split": [2, 4],
                },
                cv=5,
                scoring="accuracy",
            ),
            "support_vector_machine": GridSearchCV(
                Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        ("classifier", SVC(random_state=self.config.random_state)),
                    ]
                ),
                param_grid={
                    "classifier__C": [0.5, 1.0, 2.0],
                    "classifier__kernel": ["linear", "rbf"],
                },
                cv=5,
                scoring="accuracy",
            ),
        }

    def _save_metrics(self, metrics: dict[str, dict], prepared_data: PreparedData) -> None:
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "selected_features": prepared_data.selected_features,
            "dropped_high_correlation_features": prepared_data.dropped_features,
            "train_size": len(prepared_data.x_train),
            "test_size": len(prepared_data.x_test),
            "models": metrics,
        }

        with (self.config.output_dir / "model_metrics.json").open("w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2)

        summary = pd.DataFrame(
            [
                {
                    "model": name,
                    "accuracy": values["accuracy"],
                    "best_parameters": values["best_parameters"],
                }
                for name, values in metrics.items()
            ]
        ).sort_values("accuracy", ascending=False)
        summary.to_csv(self.config.output_dir / "model_comparison.csv", index=False)

    def _save_best_model(self, best_model: GridSearchCV | None) -> None:
        if best_model is None:
            raise RuntimeError("No trained model was available to save.")

        model_path = Path(self.config.output_dir) / self.config.model_file
        joblib.dump(best_model, model_path)
