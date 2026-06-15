from src.breast_cancer_ml.data_loader import BreastCancerDataLoader


def test_loader_returns_dataset_with_target_column() -> None:
    data, info = BreastCancerDataLoader().load()

    assert "target" in data.columns
    assert len(data) > 500
    assert len(info.feature_names) > 20
    assert info.name == "Breast Cancer Wisconsin Diagnostic"
