from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
PDF_PATH = OUTPUTS / "AI-cancer-ML-classification-project-presentation.pdf"

BG = "#f7f9fb"
INK = "#1f2a37"
MUTED = "#5f6b7a"
BLUE = "#2563eb"
GREEN = "#16a34a"
RED = "#dc2626"
LINE = "#d7dde5"


def add_title(ax, title: str, subtitle: str | None = None) -> None:
    ax.text(0.06, 0.90, title, fontsize=24, fontweight="bold", color=INK, va="top")
    if subtitle:
        ax.text(0.06, 0.84, subtitle, fontsize=12, color=MUTED, va="top")
    ax.plot([0.06, 0.94], [0.79, 0.79], color=LINE, linewidth=1.2)


def add_bullets(ax, bullets: list[str], x: float = 0.08, y: float = 0.72, size: int = 13) -> None:
    cursor = y
    for bullet in bullets:
        wrapped = textwrap.wrap(bullet, width=78)
        ax.text(x, cursor, f"- {wrapped[0]}", fontsize=size, color=INK, va="top")
        cursor -= 0.052
        for continuation in wrapped[1:]:
            ax.text(x + 0.025, cursor, continuation, fontsize=size, color=INK, va="top")
            cursor -= 0.052
        cursor -= 0.018


def new_slide() -> tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=(13.333, 7.5))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return fig, ax


def save_slide(pdf: PdfPages, fig: plt.Figure) -> None:
    pdf.savefig(fig, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def read_metrics() -> tuple[pd.DataFrame, dict]:
    comparison = pd.read_csv(OUTPUTS / "model_comparison.csv")
    with (OUTPUTS / "model_metrics.json").open(encoding="utf-8") as file:
        metrics = json.load(file)
    return comparison, metrics


def add_image_slide(pdf: PdfPages, title: str, image_path: Path, caption: str) -> None:
    fig, ax = new_slide()
    add_title(ax, title, caption)
    image = plt.imread(image_path)
    ax.imshow(image, extent=(0.08, 0.92, 0.08, 0.74), aspect="auto")
    save_slide(pdf, fig)


def create_pdf() -> Path:
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    comparison, metrics = read_metrics()
    best = comparison.iloc[0]

    with PdfPages(PDF_PATH) as pdf:
        fig, ax = new_slide()
        ax.text(0.06, 0.70, "AI Cancer ML Classification Project", fontsize=34, fontweight="bold", color=INK)
        ax.text(0.06, 0.61, "Breast Cancer Wisconsin Diagnostic dataset", fontsize=18, color=MUTED)
        ax.text(0.06, 0.48, "Goal: classify tumors as malignant or benign from diagnostic cell measurements.", fontsize=16, color=INK)
        ax.text(0.06, 0.38, f"Best model: {best['model'].replace('_', ' ').title()}", fontsize=18, fontweight="bold", color=BLUE)
        ax.text(0.06, 0.31, f"Accuracy: {best['accuracy']:.4f}", fontsize=18, fontweight="bold", color=GREEN)
        ax.text(0.06, 0.12, "Source: UCI Machine Learning Repository / scikit-learn built-in dataset", fontsize=10, color=MUTED)
        save_slide(pdf, fig)

        fig, ax = new_slide()
        add_title(ax, "Dataset and Task", "Selected supervised classification dataset")
        add_bullets(
            ax,
            [
                "Dataset: Breast Cancer Wisconsin Diagnostic.",
                "Target feature: target, where classes represent malignant and benign tumor diagnosis.",
                "Input features: 30 numerical measurements such as radius, texture, perimeter, area, smoothness, compactness and symmetry.",
                "The dataset is suitable for binary classification and model evaluation with accuracy, precision, recall and F1-score.",
            ],
        )
        save_slide(pdf, fig)

        fig, ax = new_slide()
        add_title(ax, "OOP Program Structure", "The program is split into focused classes")
        add_bullets(
            ax,
            [
                "BreastCancerDataLoader loads the dataset and metadata.",
                "DataAnalyzer creates statistical parameters, correlation matrix, class distribution and plots.",
                "DataPreprocessor performs feature engineering and prepares train/test sets.",
                "ModelTrainer trains alternative classifiers with GridSearchCV fine tuning.",
                "BreastCancerPipeline connects all steps into one runnable program.",
            ],
        )
        save_slide(pdf, fig)

        fig, ax = new_slide()
        add_title(ax, "Data Processing", "Normalization, filtering and formatting")
        dropped = ", ".join(metrics["dropped_high_correlation_features"][:8])
        add_bullets(
            ax,
            [
                "Highly correlated features are removed using a correlation threshold of 0.95.",
                "Numerical features are scaled inside Logistic Regression and SVM pipelines with StandardScaler.",
                "Training and test sets are created with shuffling, stratification and an 80/20 split.",
                f"Examples of dropped correlated features: {dropped}.",
                f"Training rows: {metrics['train_size']}; test rows: {metrics['test_size']}.",
            ],
        )
        save_slide(pdf, fig)

        add_image_slide(
            pdf,
            "Preliminary Data Analysis",
            OUTPUTS / "correlation_matrix.png",
            "Correlation matrix generated by the program",
        )

        add_image_slide(
            pdf,
            "Feature Distributions",
            OUTPUTS / "feature_histograms.png",
            "Histograms for selected diagnostic features",
        )

        fig, ax = new_slide()
        add_title(ax, "Model Comparison", "Alternative classifiers and fine tuning")
        models = comparison["model"].str.replace("_", " ").str.title()
        values = comparison["accuracy"]
        colors = [GREEN, BLUE, RED]
        ax.barh(models, values, color=colors[: len(values)])
        ax.set_xlim(0.90, 1.00)
        ax.set_xlabel("Accuracy")
        ax.tick_params(axis="both", labelsize=12)
        ax.grid(axis="x", color=LINE)
        for index, value in enumerate(values):
            ax.text(value + 0.002, index, f"{value:.4f}", va="center", fontsize=12, color=INK)
        ax.set_position([0.14, 0.18, 0.76, 0.52])
        save_slide(pdf, fig)

        fig, ax = new_slide()
        add_title(ax, "Evaluation Results", "Metrics saved to outputs/model_metrics.json")
        best_report = metrics["models"][best["model"]]["classification_report"]
        weighted = best_report["weighted avg"]
        add_bullets(
            ax,
            [
                f"Best classifier: {best['model'].replace('_', ' ').title()}.",
                f"Best parameters: {best['best_parameters']}.",
                f"Accuracy: {best['accuracy']:.4f}.",
                f"Weighted precision: {weighted['precision']:.4f}.",
                f"Weighted recall: {weighted['recall']:.4f}.",
                f"Weighted F1-score: {weighted['f1-score']:.4f}.",
                "The model reaches strong classification performance and satisfies the project requirement for model evaluation.",
            ],
        )
        save_slide(pdf, fig)

        fig, ax = new_slide()
        add_title(ax, "Project Checklist", "Evaluation requirements")
        add_bullets(
            ax,
            [
                "Working program: python3 -m src.main.",
                "OOP implementation: loader, analyzer, preprocessor, trainer and pipeline classes.",
                "Version control: Git repository prepared for GitHub.",
                "Preliminary analysis: statistical parameters, correlation matrix and plots.",
                "Feature engineering: correlated feature filtering and scaling.",
                "Train/test sets: 80/20 split with stratification.",
                "Model training and fine tuning: Logistic Regression, Random Forest and SVM.",
                "Unit testing: pytest test suite.",
            ],
        )
        save_slide(pdf, fig)

    return PDF_PATH


if __name__ == "__main__":
    path = create_pdf()
    print(f"Presentation saved to {path}")
