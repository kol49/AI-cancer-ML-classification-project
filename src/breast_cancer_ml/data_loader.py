from dataclasses import dataclass

import pandas as pd
from sklearn.datasets import load_breast_cancer


@dataclass(frozen=True)
class DatasetInfo:
    name: str
    source: str
    target_names: list[str]
    feature_names: list[str]


class BreastCancerDataLoader:
    def load(self) -> tuple[pd.DataFrame, DatasetInfo]:
        dataset = load_breast_cancer(as_frame=True)
        frame = dataset.frame.copy()

        info = DatasetInfo(
            name="Breast Cancer Wisconsin Diagnostic",
            source="UCI Machine Learning Repository / scikit-learn built-in dataset",
            target_names=list(dataset.target_names),
            feature_names=list(dataset.feature_names),
        )
        return frame, info
