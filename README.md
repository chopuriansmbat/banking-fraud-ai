# AI Fraud Investigation Assistant

### Explainable Card Payment Analysis with Hybrid RAG

## Project Overview

An AI-powered fraud investigation assistant designed to support banking fraud analysts in detecting, explaining, and investigating suspicious card transactions.

The system combines machine learning, explainable AI, historical transaction retrieval, banking guideline retrieval, and large language models to generate evidence-grounded investigation reports.

## Business Objectives

- Detect potentially fraudulent card transactions.
- Reduce unnecessary fraud alerts.
- Explain individual model predictions.
- Retrieve similar historical transactions.
- Retrieve relevant banking investigation guidelines.
- Generate structured investigation reports.
- Support human analysts in decision-making.

## System Architecture

```text
Card Transaction
       |
Feature Engineering
       |
XGBoost Fraud Detection
       |
SHAP Explainability
       |
Hybrid RAG
  |             |
Historical    Banking
Cases         Guidelines
       |
Qwen LLM
       |
Investigation Report
       |
Streamlit Dashboard
```

The fraud detection model has been implemented. Explainability, retrieval, LLM integration, and the dashboard are planned development stages.

## Dataset

The project uses the synthetic Credit Card Fraud Detection dataset generated using Sparkov.

| Dataset | Transactions |
|---|---:|
| Original Training Dataset | 1,296,675 |
| Model Training Split | 1,037,340 |
| Validation Split | 259,335 |
| Independent Test Dataset | 555,719 |

A chronological split is used to preserve the temporal order of transactions.

The independent test dataset is reserved for final evaluation.

## Exploratory Data Analysis

Completed analyses include:

- Class imbalance analysis
- Transaction amount analysis
- Temporal fraud patterns
- Customer demographic analysis
- Feature distribution analysis
- Correlation analysis
- Geographic distance analysis
- Transaction velocity analysis
- Behavioral analysis
- Fraud concentration analysis
- First observed fraud analysis
- Data quality validation

## Feature Engineering

The fraud detection model uses 17 features.

### Original Features

- amt
- city_pop
- category
- gender

### Temporal and Geographic Features

- hour
- day_of_week
- month
- is_weekend
- age
- distance_km

### Behavioral Features

- previous_tx_count
- previous_avg_amt
- amount_ratio
- minutes_since_last_tx
- tx_count_last_1h
- tx_count_last_24h
- amount_sum_last_24h

Behavioral features are calculated using strictly earlier transactions to prevent future information leakage.

## Model Development

Two machine learning algorithms were implemented:

- Logistic Regression — baseline model
- XGBoost — advanced fraud detection model

### Validation Performance

| Metric | Logistic Regression | Initial XGBoost | Final XGBoost |
|---|---:|---:|---:|
| PR-AUC (Average Precision) | 0.4044 | 0.9834 | 0.9850 |
| ROC-AUC | 0.9806 | 0.9998 | 0.9998 |
| Precision | 0.2032 | 0.8330 | 0.9494 |
| Recall | 0.9018 | 0.9727 | 0.9525 |
| F1-score | 0.3317 | 0.8974 | 0.9510 |
| False Positives | 5,439 | 300 | 78 |
| False Negatives | 151 | 42 | 73 |

## Model Evaluation and Optimization

The following experiments were conducted:

- Feature ablation analysis
- Individual feature performance analysis
- Class weight comparison
- Classification threshold optimization
- First versus subsequent observed fraud analysis
- Data leakage auditing
- Final model selection

## Final Model

The selected model is an XGBoost classifier with equal class weights and an optimized classification threshold.

| Parameter | Value |
|---|---:|
| Scale Positive Weight | 1 |
| Classification Threshold | 0.17042460 |
| Target Validation Recall | 95% |
| Validation Precision | 94.94% |
| Validation Recall | 95.25% |
| Validation F1-score | 95.10% |

### Validation Confusion Matrix

| Actual / Predicted | Legitimate | Fraud |
|---|---:|---:|
| Legitimate | 257,719 | 78 |
| Fraud | 73 | 1,465 |

The final model reduces false positives by 74% compared with the initial XGBoost configuration, with a corresponding reduction in recall.

### Saved Model Artifacts

```text
models/
    final_xgboost.json
    model_config.json
    xgboost_fraud.json
```

The final model and its configuration are saved separately. The exact classification threshold and feature definitions are stored in the configuration file.

## Data Leakage Audit

The extended leakage audit included:

- Chronological separation verification
- Transaction ID overlap verification
- Target and identifier exclusion
- Independent behavioral feature recalculation

A total of 7,000 behavioral feature checks were performed across 1,000 sampled transactions, with zero mismatches.

These checks support the correctness of the tested feature calculations but do not guarantee the absence of every possible source of leakage.

## Explainable AI

Status: In development.

Planned components:

- Global SHAP feature importance
- SHAP beeswarm visualization
- Individual transaction explanations
- Waterfall plots
- Feature dependence analysis
- Prediction error explanations
- Structured explanation outputs

## Hybrid RAG

Status: Planned.

The retrieval system will combine two complementary sources of evidence:

- Similar historical transactions
- Relevant banking investigation guidelines

## LLM Integration

Status: Planned.

A Qwen large language model will generate structured investigation reports grounded in model explanations and retrieved evidence.

The LLM will support investigation rather than replace the fraud detection model or human decision-makers.

## Project Structure

```text
banking-fraud-ai/
    data/
    models/
    results/
    src/
        audits/
        eda/
        evaluation/
        explainability/
        llm/
        preprocessing/
        rag/
        training/
        visualization/
        main.py
    .gitignore
    README.md
    requirements.txt
```

## Technologies

- Python
- NumPy
- Pandas
- Scikit-learn
- XGBoost
- Matplotlib
- SHAP
- Git
- Visual Studio Code

Planned technologies:

- FAISS
- Qwen
- Streamlit

## Installation

Python version used during development: 3.14.3.

Create a virtual environment:

```powershell
python -m venv .venv
```

Activate the environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Place the dataset files inside the data directory:

```text
data/fraudTrain.csv
data/fraudTest.csv
```

## Usage

Run commands from the project root.

Train the baseline model:

```powershell
python -m src.training.train_baseline
```

Train the initial XGBoost model:

```powershell
python -m src.training.train_xgboost
```

Run the extended leakage audit:

```powershell
python -m src.audits.check_leakage
```

Compare model configurations:

```powershell
python -m src.evaluation.select_best_model
```

Verify the saved final model:

```powershell
python -m src.evaluation.verify_final_model
```

Generate presentation visualizations:

```powershell
python -m src.visualization.presentation_plots
```

## Limitations

- The dataset contains synthetic rather than real banking transactions.
- High validation performance may reflect patterns specific to the synthetic data generation process.
- Validation results are not equivalent to independent test results.
- Model scores have not been calibrated as real-world fraud probabilities.
- SHAP explanations describe model behavior rather than establish causality.
- Production deployment would require additional security, privacy, fairness, and operational validation.

## Development Roadmap

- [x] Project initialization
- [x] Data quality assessment
- [x] Exploratory data analysis
- [x] Feature engineering
- [x] Baseline model
- [x] XGBoost model
- [x] Data leakage audit
- [x] Feature ablation analysis
- [x] Class weight optimization
- [x] Threshold optimization
- [x] Final model selection
- [x] Model serialization
- [x] Project restructuring
- [x] Final model verification
- [ ] SHAP explainability
- [ ] Historical transaction retrieval
- [ ] Banking guideline retrieval
- [ ] Hybrid RAG
- [ ] Qwen LLM integration
- [ ] Investigation report generation
- [ ] Streamlit dashboard
- [ ] Independent test evaluation
- [ ] Final product demonstration