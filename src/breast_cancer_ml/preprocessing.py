from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from src.breast_cancer_ml.config import ProjectConfig


@dataclass
class PreparedData:
    x_train: pd.DataFrame
    x_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    selected_features: list[str]
    dropped_features: list[str]


class DataPreprocessor:
    def __init__(self, config: ProjectConfig) -> None:
        self.config = config

    def prepare(self, data: pd.DataFrame) -> PreparedData:
        x = data.drop(columns=[self.config.target_column])
        y = data[self.config.target_column]
        x = self._filter_correlated_features(x)

        x_train, x_test, y_train, y_test = train_test_split(
            x,
            y,
            test_size=self.config.test_size,
            random_state=self.config.random_state,
            shuffle=True,
            stratify=y,
        )

        dropped = [column for column in data.columns if column not in x.columns and column != self.config.target_column]
        return PreparedData(
            x_train=x_train,
            x_test=x_test,
            y_train=y_train,
            y_test=y_test,
            selected_features=list(x.columns),
            dropped_features=dropped,
        )

    def _filter_correlated_features(self, features: pd.DataFrame) -> pd.DataFrame:
        correlation = features.corr(numeric_only=True).abs()
        columns_to_drop: set[str] = set()

        for index, column in enumerate(correlation.columns):
            if column in columns_to_drop:
                continue
            compared_columns = correlation.columns[index + 1 :]
            for other_column in compared_columns:
                if correlation.loc[column, other_column] > self.config.correlation_threshold:
                    columns_to_drop.add(other_column)

        return features.drop(columns=sorted(columns_to_drop))
