from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectConfig:
    target_column: str = "target"
    test_size: float = 0.2
    random_state: int = 42
    correlation_threshold: float = 0.95
    output_dir: Path = Path("outputs")
    model_file: str = "best_model.joblib"
