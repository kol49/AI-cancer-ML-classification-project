from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


class DataAnalyzer:
    def __init__(self, output_dir: Path, target_column: str) -> None:
        self.output_dir = output_dir
        self.target_column = target_column

    def save_analysis(self, data: pd.DataFrame) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._save_basic_statistics(data)
        self._save_correlation_matrix(data)
        self._save_distribution_plots(data)
        self._save_class_distribution(data)

    def _save_basic_statistics(self, data: pd.DataFrame) -> None:
        data.describe().to_csv(self.output_dir / "statistical_parameters.csv")

        info_frame = pd.DataFrame(
            {
                "column": data.columns,
                "dtype": [str(dtype) for dtype in data.dtypes],
                "missing_values": data.isna().sum().values,
                "non_null_count": data.notna().sum().values,
            }
        )
        info_frame.to_csv(self.output_dir / "data_info.csv", index=False)

    def _save_correlation_matrix(self, data: pd.DataFrame) -> None:
        correlation = data.corr(numeric_only=True)
        correlation.to_csv(self.output_dir / "correlation_matrix.csv")

        fig, ax = plt.subplots(figsize=(12, 10))
        image = ax.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_title("Correlation Matrix")
        ax.set_xticks(range(len(correlation.columns)))
        ax.set_yticks(range(len(correlation.columns)))
        ax.set_xticklabels(correlation.columns, rotation=90, fontsize=6)
        ax.set_yticklabels(correlation.columns, fontsize=6)
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(self.output_dir / "correlation_matrix.png", dpi=180)
        plt.close(fig)

    def _save_distribution_plots(self, data: pd.DataFrame) -> None:
        selected_features = [
            "mean radius",
            "mean texture",
            "mean area",
            "mean smoothness",
        ]

        data[selected_features].hist(figsize=(10, 8), bins=20)
        plt.suptitle("Selected Feature Distributions")
        plt.tight_layout()
        plt.savefig(self.output_dir / "feature_histograms.png", dpi=180)
        plt.close()

        fig, ax = plt.subplots(figsize=(10, 6))
        data[selected_features].plot(kind="box", ax=ax)
        ax.set_title("Box Plot of Selected Features")
        ax.tick_params(axis="x", rotation=25)
        fig.tight_layout()
        fig.savefig(self.output_dir / "feature_boxplots.png", dpi=180)
        plt.close(fig)

    def _save_class_distribution(self, data: pd.DataFrame) -> None:
        counts = data[self.target_column].value_counts().sort_index()
        counts.to_csv(self.output_dir / "class_distribution.csv")

        fig, ax = plt.subplots(figsize=(6, 4))
        counts.plot(kind="bar", ax=ax, color=["#bf3f3f", "#3f7fbf"])
        ax.set_title("Class Distribution")
        ax.set_xlabel("Class")
        ax.set_ylabel("Count")
        fig.tight_layout()
        fig.savefig(self.output_dir / "class_distribution.png", dpi=180)
        plt.close(fig)
