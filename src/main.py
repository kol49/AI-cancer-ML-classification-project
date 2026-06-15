from src.breast_cancer_ml.pipeline import BreastCancerPipeline


def main() -> None:
    pipeline = BreastCancerPipeline()
    results = pipeline.run()

    print("Project finished successfully.")
    print(f"Best model: {results.best_model_name}")
    print(f"Best accuracy: {results.best_accuracy:.4f}")
    print("Generated files are saved in the outputs directory.")


if __name__ == "__main__":
    main()
