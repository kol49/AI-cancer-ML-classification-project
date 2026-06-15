from src.breast_cancer_ml.config import ProjectConfig
from src.breast_cancer_ml.data_loader import BreastCancerDataLoader
from src.breast_cancer_ml.preprocessing import DataPreprocessor


def test_preprocessor_creates_stratified_train_test_sets() -> None:
    data, _ = BreastCancerDataLoader().load()
    prepared = DataPreprocessor(ProjectConfig()).prepare(data)

    total_rows = len(prepared.x_train) + len(prepared.x_test)
    assert total_rows == len(data)
    assert len(prepared.x_test) == 114
    assert "target" not in prepared.x_train.columns
    assert set(prepared.y_train.unique()) == {0, 1}
    assert set(prepared.y_test.unique()) == {0, 1}


def test_preprocessor_drops_highly_correlated_features() -> None:
    data, _ = BreastCancerDataLoader().load()
    prepared = DataPreprocessor(ProjectConfig(correlation_threshold=0.95)).prepare(data)

    assert len(prepared.dropped_features) > 0
    assert len(prepared.selected_features) < data.shape[1] - 1
