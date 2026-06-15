# AI-cancer-ML-classification-project

# Breast Cancer Classification ML Project

This project is an object-oriented supervised machine learning program based on the
UCI Breast Cancer Wisconsin Diagnostic dataset available through `scikit-learn`.
The goal is to classify a tumor as malignant or benign using numerical cell-nuclei
features.

## Dataset

- Name: Breast Cancer Wisconsin Diagnostic
- Source: UCI Machine Learning Repository / scikit-learn built-in dataset
- Target column: `target`
- Classes: `malignant`, `benign`
- Feature examples: `mean radius`, `mean texture`, `mean perimeter`, `mean area`,
  `mean smoothness`, and other computed diagnostic measurements.

## What The Program Does

1. Loads the selected dataset.
2. Performs preliminary data analysis:
   - `info()`-style summary
   - descriptive statistics
   - correlation matrix
   - class distribution
   - feature distribution plots
3. Performs feature engineering:
   - filters very strongly correlated features
   - scales numerical features
   - formats the data for model training
4. Prepares training and test sets using an 80/20 split with shuffling.
5. Trains multiple classifiers:
   - Logistic Regression
   - Random Forest
   - Support Vector Machine
6. Applies alternative parameters with `GridSearchCV`.
7. Evaluates models using:
   - accuracy
   - precision
   - recall
   - F1-score
   - confusion matrix
8. Saves the best trained model and result files to `outputs/`.

## Installation

```bash
python3 -m pip install -r requirements.txt
```

## Run

```bash
python3 -m src.main
```

After running, check the `outputs/` directory.

## Tests

```bash
python3 -m pytest
```

## Presentation

The project presentation is generated as a PDF:

```bash
python3 scripts/create_presentation.py
```

Output file:

```text
outputs/AI-cancer-ML-classification-project-presentation.pdf
```

## Evaluation Checklist

- Working program: yes
- OOP: yes, implemented with dedicated loader, analyzer, preprocessor, trainer, and pipeline classes
- Version control: ready for GitHub or Bitbucket
- Preliminary data analysis: yes
- Feature engineering: yes
- Training/test sets: yes
- Model training: yes
- Alternative classifiers and fine tuning: yes
- Unit testing: yes
- Metrics and result evaluation: yes
