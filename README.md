# AI Fraud Investigation Assistant

### Explainable Card Payment Analysis with Hybrid RAG

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Fraud_Detection-orange)
![SHAP](https://img.shields.io/badge/SHAP-Explainable_AI-purple)
![FAISS](https://img.shields.io/badge/FAISS-Vector_Search-blue)
![Qwen](https://img.shields.io/badge/Qwen3--8B-LLM-6366F1)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?logo=docker&logoColor=white)
![Modal](https://img.shields.io/badge/Modal-Cloud_Inference-green)

> An explainable AI decision-support system for investigating suspicious card payments through machine learning, historical transaction retrieval, banking knowledge retrieval, and evidence-grounded Armenian investigation reports.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Key Results](#key-results)
- [Business Problem](#business-problem)
- [System Architecture](#system-architecture)
- [Technology Stack](#technology-stack)
- [Dataset](#dataset)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Feature Engineering](#feature-engineering)
- [Model Development](#model-development)
- [Final Model Performance](#final-model-performance)
- [Explainable AI](#explainable-ai)
- [Historical Transaction Retrieval](#historical-transaction-retrieval)
- [Knowledge Base](#knowledge-base)
- [Hybrid RAG](#hybrid-rag)
- [Retrieval Evaluation](#retrieval-evaluation)
- [LLM Integration](#llm-integration)
- [Security and Privacy](#security-and-privacy)
- [Dark FinTech Dashboard](#dark-fintech-dashboard)
- [Docker Integration](#docker-integration)
- [Installation and Usage](#installation-and-usage)
- [End-to-End Validation](#end-to-end-validation)
- [Project Structure](#project-structure)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)
- [References](#references)

---

## Project Overview

The AI Fraud Investigation Assistant is an end-to-end machine learning and retrieval-augmented generation system designed to support banking fraud analysts in investigating potentially fraudulent card transactions.

Traditional fraud detection systems frequently produce risk scores or classification decisions without providing sufficient investigation context.

This project addresses that limitation by combining:

- Machine learning-based fraud detection.
- Transaction-level SHAP explanations.
- Similar historical transaction retrieval.
- Semantic retrieval of banking investigation guidelines.
- Structured evidence generation.
- LLM-assisted evidence selection.
- Armenian-language investigation reports.
- An interactive investigation dashboard.
- Cross-platform Docker execution.

The system is designed as a decision-support assistant rather than an autonomous fraud decision-maker.

Human review remains mandatory.

## Key Results

| Metric | Result |
|---|---:|
| Independent Test PR-AUC | 96.84% |
| Independent Test ROC-AUC | 99.94% |
| Fraud Detection Recall | 94.17% |
| Precision | 85.30% |
| F1-score | 89.52% |
| Fraud Amount Recall | 97.18% |
| Knowledge Retrieval Hit@1 | 88.16% |
| Knowledge Retrieval Recall@5 | 80.81% |
| Knowledge Retrieval MRR@5 | 93.64% |
| Docker Pipeline Verification | 48/48 |
| Docker Pipeline Execution | 20.07 seconds |
| Generated Investigation Reports | 6 |

The classification metrics are calculated on the independent synthetic test dataset.

Retrieval metrics are calculated on the development evaluation dataset with partially judged relevance labels.

The Docker execution time represents a single validated investigation run.

## Business Problem

Financial institutions process large volumes of card transactions and must identify potentially fraudulent activity while minimizing unnecessary customer disruptions.

A fraud analyst must often investigate:

- Unusual transaction amounts.
- Unexpected payment behavior.
- Abnormal transaction frequency.
- Geographic inconsistencies.
- Previously unseen merchants.
- Similar historical fraud cases.
- Relevant investigation procedures.

The proposed system consolidates these sources of information into a structured investigation workflow.

### Business Objectives

1. Identify potentially fraudulent card transactions.
2. Maintain high fraud detection recall.
3. Control false-positive alerts.
4. Improve model transparency.
5. Retrieve relevant historical evidence.
6. Retrieve relevant investigation guidelines.
7. Generate structured Armenian investigation reports.
8. Support consistent and evidence-based human review.

## System Architecture

```mermaid
flowchart TD
    A[Card Transaction] --> B[Historical Data Preparation]
    B --> C[Feature Engineering - 32 Features]
    C --> D[XGBoost Fraud Detection]
    D --> E[Adaptive Classification Threshold]
    E --> F[SHAP Explainability]
    F --> G[Structured Evidence Builder]

    G --> H[Historical FAISS Retriever]
    G --> I[Investigation Query Builder]

    I --> J[Semantic Knowledge Retriever]
    K[Banking Knowledge Base] --> J
    L[Historical Transaction Indexes] --> H

    H --> M[Hybrid RAG Context]
    J --> M
    G --> M

    M --> N[Privacy and Integrity Validation]
    N --> O[Qwen3-8B on Modal Cloud]
    O --> P[Validated Evidence Selection]
    P --> Q[Armenian Report Rendering]
    Q --> R[Dark FinTech Dashboard]
    R --> S[PDF and JSON Reports]
    S --> T[Human Review]
```

### Architectural Principles

- Chronologically valid historical data.
- Separation of classification and explanation.
- Preservation of original model decisions.
- Evidence-grounded LLM outputs.
- Deterministic report rendering.
- Explicit uncertainty and limitations.
- Privacy-aware context construction.
- Artifact integrity verification.
- Human-in-the-loop investigation.

## Technology Stack

| Layer | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | XGBoost, Scikit-learn |
| Neural Network Experiments | PyTorch |
| Hyperparameter Optimization | Optuna |
| Explainable AI | SHAP |
| Vector Search | FAISS |
| Semantic Embeddings | BAAI/bge-base-en-v1.5 |
| Embedding Framework | Sentence Transformers |
| Transformer Framework | Hugging Face Transformers |
| Large Language Model | Qwen3-8B |
| GPU Cloud Execution | Modal |
| Dashboard | Streamlit, Plotly |
| Visualization | Matplotlib |
| PDF Generation | ReportLab |
| Data Serialization | JSON, CSV, Parquet, Joblib |
| Containerization | Docker, Docker Compose |
| Cloud Development | GitHub Codespaces |
| Version Control | Git, GitHub |
| Development Environment | Visual Studio Code |

## Dataset

The project uses a synthetic credit card fraud detection dataset generated using Sparkov.

The dataset contains legitimate and fraudulent card transactions, including transaction amounts, timestamps, merchant information, demographic attributes, and geographic coordinates.

### Dataset Distribution

| Dataset | Transactions |
|---|---:|
| Original Training Dataset | 1,296,675 |
| Model Training Split | 1,037,340 |
| Validation Split | 259,335 |
| Independent Test Dataset | 555,719 |
| Total Original Transactions | 1,852,394 |

### Class Imbalance

| Class | Original Training Dataset |
|---|---:|
| Legitimate Transactions | 1,289,169 |
| Fraudulent Transactions | 7,506 |
| Fraud Rate | 0.579% |

The substantial class imbalance makes accuracy alone an unsuitable primary evaluation metric.

Average Precision, recall, precision, false-positive rate, and fraud amount recall are used to provide a more informative assessment.

### Chronological Separation

The training and independent test datasets are chronologically separated.

Behavioral features are calculated using strictly earlier transactions.

Future transaction information and fraud labels are excluded from inference features.

## Exploratory Data Analysis

The exploratory data analysis stage examined:

- Class imbalance.
- Transaction amount distributions.
- Hourly and daily fraud patterns.
- Customer demographic distributions.
- Merchant and category behavior.
- Geographic distance.
- Transaction velocity.
- Historical spending patterns.
- Fraud concentration.
- First observed fraud events.
- Correlations and feature distributions.
- Dataset quality and temporal consistency.

These analyses informed the feature engineering and model optimization stages.

## Feature Engineering

The final XGBoost V2 model uses 32 features.

The original 17-feature representation was extended with 15 additional behavioral features.

| Feature Group | Features |
|---|---|
| Transaction | amt, city_pop, category, gender |
| Temporal and Geographic | hour, day_of_week, month, is_weekend, age, distance_km |
| Historical Behavior | previous_tx_count, previous_avg_amt, amount_ratio, minutes_since_last_tx |
| Transaction Velocity | tx_count_last_1h, tx_count_last_24h, amount_sum_last_24h |
| Advanced Amount Statistics | previous_std_amt, amount_zscore, previous_max_amt, amount_to_max_ratio |
| Category Behavior | previous_category_count, category_frequency, category_avg_amt, category_amount_ratio |
| Merchant Behavior | previous_merchant_count, merchant_frequency, is_new_merchant |
| Extended Temporal Behavior | amount_sum_last_1h, amount_sum_last_7d, tx_count_last_7d, hour_frequency |

### Feature Validation

The feature engineering pipeline verifies:

- Transaction ordering.
- Target exclusion.
- Feature alignment.
- Numerical consistency.
- Historical count consistency.
- Frequency ranges.
- Rolling-window relationships.
- Expected feature definitions.

The final Docker investigation passed all 16 advanced feature validation checks.

## Model Development

Multiple modeling and optimization experiments were implemented.

### Evaluated Approaches

- Logistic Regression baseline.
- Initial XGBoost classifier.
- Optimized XGBoost V1.
- Advanced-feature XGBoost V2.
- Multilayer Perceptron neural network.
- Class-weight experiments.
- Feature ablation analysis.
- Sample-weighting experiments.
- Demographic subgroup evaluation.
- Hyperparameter optimization.
- Small-amount fraud analysis.
- Adaptive threshold optimization.

The final deployed classifier is XGBoost V2.

Its primary objective is to provide strong fraud detection performance while maintaining a controlled alert burden.

### Adaptive Threshold Strategy

The model uses different classification thresholds depending on the transaction amount.

| Configuration | Value |
|---|---:|
| Global Threshold | 0.1243685335 |
| Small-Amount Threshold | 0.0447016060 |
| Small-Amount Boundary | USD 250 |
| Number of Features | 32 |

A lower threshold for smaller transactions is intended to improve detection sensitivity for low-value fraud.

The thresholds are stored in the model configuration and are not modified by the LLM.

### Final Model Artifacts

```text
models/
    final_xgboost_v2.json
    model_config_v2.json
```

Earlier model versions and experimental artifacts are retained for comparison and research traceability.

## Final Model Performance

### Independent Test Results

| Metric | Result |
|---|---:|
| Average Precision / PR-AUC | 0.968397 |
| ROC-AUC | 0.999440 |
| Precision | 0.853041 |
| Recall | 0.941725 |
| F1-score | 0.895192 |
| False Positive Rate | 0.062864% |
| False Negative Rate | 5.827506% |
| Alert Rate | 0.426115% |

### Confusion Matrix

| Actual / Predicted | Not Flagged | Flagged |
|---|---:|---:|
| Legitimate | 553,226 | 348 |
| Fraudulent | 125 | 2,020 |

- Independent test transactions: 555,719.
- Actual fraud transactions: 2,145.
- Generated alerts: 2,368.

![Independent Test Confusion Matrix](results/test_evaluation/02_confusion_matrix.png)

### Precision-Recall Performance

![Precision Recall Curve](results/test_evaluation/03_precision_recall_curve.png)

### ROC Performance

![ROC Curve](results/test_evaluation/04_roc_curve.png)

### Fraud Amount Analysis

| Metric | Result |
|---|---:|
| Total Fraudulent Transaction Amount | USD 1,133,324.68 |
| Detected Fraudulent Transaction Amount | USD 1,101,386.82 |
| Missed Fraudulent Transaction Amount | USD 31,937.86 |
| Fraud Amount Recall | 97.18% |

These amounts describe detection coverage within the synthetic test dataset. They do not represent verified prevented financial losses or realized savings.

### Amount-Based Recall

| Transaction Group | Recall |
|---|---:|
| Small Amount | 84.37% |
| Tiny Amount | 87.44% |
| Large Amount | 97.66% |

![Amount Group Recall](results/test_evaluation/06_amount_group_recall.png)

The results demonstrate strong detection performance within the synthetic benchmark, while smaller fraudulent transactions remain more challenging.


## Additional Independent Test Analysis

All configurations were evaluated on the same 555,719 test transactions without retraining or threshold tuning.

| Metric | V1 Global | V2 Global | V2 Adaptive |
|---|---:|---:|---:|
| PR-AUC | 0.971551 | 0.968397 | 0.968397 |
| Precision | 0.929406 | 0.906022 | 0.853041 |
| Recall | 0.926807 | 0.925874 | 0.941725 |
| F1 | 0.928105 | 0.915840 | 0.895192 |
| Small Amount Recall | 0.790409 | 0.783304 | 0.843694 |
| TP | 1988 | 1986 | 2020 |
| FP | 151 | 206 | 348 |
| FN | 157 | 159 | 125 |
| Missed Fraud Amount | 36812.01 | 33579.58 | 31937.86 |

![Model Comparison](results/statistical_analysis/01_model_comparison.png)

### Statistical Analysis

- Paired bootstrap: 1000 repetitions.
- Card-level cluster bootstrap: 1000 repetitions.
- Unique card groups: 924.
- Overall recall improvement: 1.49 pp.
- Small-amount recall improvement: 5.33 pp.
- Small-amount recall 95% CI: [2.35, 8.25] pp.
- Precision and F1 decreased significantly.
- PR-AUC and missed fraud amount differences versus V1 were not statistically significant.
- Confidence intervals are individual and unadjusted.

![Bootstrap Results](results/statistical_analysis/bootstrap_ci_03.png)

### Failure Analysis

- Recovered fraud: 63.
- Regressed fraud: 31.
- Persistent missed fraud: 94.
- New false alarms: 253.
- Resolved false alarms: 56.
- Persistent false alarms: 95.
- Representative cases selected: 20.

![Failure Analysis](results/failure_analysis/01_failure_case_comparison.png)

V2 Adaptive improves detection sensitivity at the cost of additional false positives. Detected amounts do not represent verified prevented losses.

### Reproduction

With the required original datasets, model artifacts and reference prediction files available, execute:

    python -m src.evaluation.compare_test_models
    python -m src.evaluation.bootstrap_analysis
    python -m src.evaluation.analyze_failure_cases

Results are stored in results/statistical_analysis/ and results/failure_analysis/.

No model retraining or threshold modification was performed. Future tuning based on these results requires a new independent test dataset.

## Explainable AI

The system integrates SHAP to explain individual XGBoost predictions.

### Implemented Explainability Components

- Global feature importance.
- SHAP beeswarm plots.
- Local transaction explanations.
- Waterfall plots.
- Positive and negative feature contributions.
- Feature dependence analysis.
- Classification error analysis.
- Structured explanation evidence.
- Raw margin reconstruction.
- Model score reconstruction.

### Global Feature Importance

![SHAP Global Importance](results/shap_v2/global_shap_importance.png)

### Individual Transaction Explanation

![SHAP Local Explanation](results/shap_v2/local/TP_waterfall.png)

SHAP contributions explain the behavior of the model rather than establish causal relationships.

For the final classifier, the contribution values are interpreted in the raw model margin space.

### Evidence Builder

The evidence builder converts model predictions and SHAP contributions into structured investigation evidence.

It preserves:

- The original fraud score.
- The applicable threshold.
- The original classification decision.
- Risk-increasing indicators.
- Score-reducing indicators.
- Evidence reference identifiers.
- Investigation limitations.

Sensitive raw transaction fields are excluded from the LLM context.

## Historical Transaction Retrieval

The historical retrieval component identifies similar transactions using engineered feature representations and FAISS vector indexes.

### Retrieval Architecture

```mermaid
flowchart LR
    A[Target Transaction] --> B[Feature Preprocessing]
    B --> C[Vector Representation]
    C --> D[All Transactions Index]
    C --> E[Fraud Transactions Index]
    C --> F[Legitimate Transactions Index]
    D --> G[Deduplicated Historical Evidence]
    E --> G
    F --> G
```

The retrieval strategy searches across three complementary historical groups:

- All indexed transactions.
- Historically fraudulent transactions.
- Historically legitimate transactions.

The results are deduplicated before being included in the investigation evidence.

### Historical Index Artifacts

```text
indexes/historical/
    all.faiss
    fraud.faiss
    legitimate.faiss
    config.json
    metadata.parquet
    preprocessor.joblib
```

Historical retrieval includes temporal validation to prevent retrieval from an invalid future corpus.

Similarity is supporting evidence only. It does not prove fraud or establish identity.

## Knowledge Base

The knowledge base contains structured investigation guidance derived from selected external sources and project-specific investigation rules.

| Component | Documents |
|---|---:|
| Source-Based Documents | 32 |
| Project-Derived Documents | 12 |
| Total | 44 |

The knowledge processing workflow includes:

1. Source registration.
2. Information extraction.
3. Knowledge unit construction.
4. Semantic cleaning.
5. Metadata validation.
6. Document organization.
7. Embedding generation.
8. FAISS indexing.
9. Retrieval evaluation.

### Embedding Configuration

| Parameter | Value |
|---|---|
| Embedding Model | BAAI/bge-base-en-v1.5 |
| Embedding Dimension | 768 |
| Maximum Sequence Length | 512 |
| Normalized Embeddings | Yes |
| FAISS Index | IndexFlatIP |
| Similarity Method | Cosine similarity through normalized inner product |

### Knowledge Index Artifacts

```text
indexes/knowledge/
    knowledge.faiss
    metadata.json
    config.json
```

Source-derived guidance and project-derived rules are distinguished through document metadata.

The knowledge base is not a substitute for an institution's current approved investigation procedures.

## Hybrid RAG

The Hybrid Retrieval-Augmented Generation architecture combines two independent evidence sources:

1. Historical transaction similarity.
2. Semantic investigation knowledge retrieval.

In this project, hybrid retrieval refers to the combination of historical and knowledge evidence rather than a conventional keyword and vector search combination.

### Investigation Query Builder

Queries are constructed from:

- Transaction characteristics.
- Model predictions.
- SHAP indicators.
- Historical behavior.
- Relevant investigation conditions.

The query builder applies validation rules before semantic retrieval.

### Hybrid Context Construction

```mermaid
flowchart TD
    A[Model Prediction] --> D[Hybrid Context]
    B[SHAP Evidence] --> D
    C[Historical Cases] --> D
    E[Knowledge Documents] --> D
    F[Mandatory Privacy Policy] --> D
    D --> G[Schema Validation]
    G --> H[Validated LLM Input]
```

The context builder preserves the classifier decision and includes evidence references, retrieval status, uncertainty, and mandatory privacy requirements.

## Retrieval Evaluation

The semantic retriever was evaluated using a structured development and holdout evaluation dataset.

### Evaluation Dataset

| Component | Count |
|---|---:|
| Total Evaluation Queries | 120 |
| Development Queries | 84 |
| Holdout Queries | 36 |
| In-Domain Development Queries | 76 |
| Out-of-Domain Development Queries | 8 |

The relevance assessment is partial and includes project-generated and model-assisted labels.

The holdout evaluation has not been independently completed for the final reporting system.

### Retrieval Mode Comparison

The following results are from the development retrieval comparison.

| Retrieval Mode | Hit@1 | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| Dense | 0.8816 | 0.8081 | 0.9364 | 0.8208 |
| Reranker | 0.8553 | 0.7763 | 0.9044 | 0.7764 |
| Rank Fusion | 0.8684 | 0.8015 | 0.9287 | 0.8018 |

The dense retrieval configuration was selected based on the measured development ranking performance and computational efficiency.

### Evaluation Metrics

- **Hit@1:** Whether a relevant document appears in the first position.
- **Recall@5:** Fraction of known relevant documents retrieved within the first five positions.
- **MRR@5:** Mean reciprocal rank of the first known relevant document.
- **nDCG@5:** Discounted ranking quality relative to the available relevance judgments.

Approximately 63.95% of dense top-five retrieved query-document pairs were unjudged in the reported comparison.

Therefore, these results should not be interpreted as fully adjudicated retrieval accuracy or independent real-world generalization.

## LLM Integration

The system integrates Qwen3-8B through Modal Cloud.

The local or Docker CPU pipeline prepares a validated evidence context. The cloud LLM performs structured evidence selection.

### Report Generation Workflow

```mermaid
flowchart LR
    A[Validated Hybrid Context] --> B[Evidence Candidates]
    B --> C[Qwen3-8B]
    C --> D[Candidate ID Validation]
    D --> E[Armenian Templates]
    E --> F[Structured Investigation Report]
```

The report generation approach combines LLM-assisted candidate selection with deterministic Armenian-language rendering.

The LLM does not freely replace the classifier decision or create unrestricted investigation conclusions.

### Report Components

- Investigation summary.
- Selected evidence-based findings.
- Recommended investigation checks.
- Evidence reference identifiers.
- Knowledge source information.
- Model decision and limitations.
- Human review requirement.

Six investigation reports have been generated across the project experiments.

### Report Artifacts

```text
results/llm/qwen_reports_v2/
    CASE-001_report.json
    CASE-002_report.json
    CASE-003_report.json
    CASE-004_report.json
    CASE-005_report.json
    CASE-006_report.json
```

Successful schema and reference validation does not establish independent factual accuracy or eliminate every possible interpretation error.

## Security and Privacy

The system implements several defensive validation mechanisms.

### Data Protection

- Synthetic-only investigation execution.
- Exclusion of raw sensitive transaction fields from LLM contexts.
- Structured evidence schemas.
- Restricted evidence candidate selection.
- Mandatory privacy policy preservation.
- Human review requirements.

### Integrity Protection

SHA-256 checks are used to verify selected artifacts and their relationships.

These include:

- Knowledge base integrity.
- FAISS index integrity.
- Metadata integrity.
- Context-to-report integrity.
- Protected model artifacts.
- Existing investigation outputs.

### Validation Tests

The pipeline includes:

- Privacy field injection tests.
- Unapproved-field invariance checks.
- Strict JSON compatibility.
- Forbidden-field checks.
- Model decision preservation.
- Historical chronology validation.
- Evidence reference validation.
- Protected artifact verification.

### Cross-Platform Integrity

Git line-ending conversion can modify the byte representation of JSON artifacts without changing their parsed content.

The project uses `.gitattributes` to preserve exact bytes for selected integrity-protected artifacts.

Windows-style relative paths are normalized when validating retrieval inputs in Linux.

The integrity checks remain enabled.

These measures support research prototype integrity but do not constitute a complete production security audit.

## Dark FinTech Dashboard

The investigation interface is implemented using Streamlit and Plotly.

The dashboard provides a centralized interface for reviewing stored investigation contexts and generated reports.

### Dashboard Modules

| Module | Purpose |
|---|---|
| Overview | Investigation portfolio and summary indicators |
| Transaction Analysis | Transaction details and model decision |
| SHAP Explainability | Feature contribution analysis |
| Historical Cases | Similar historical transaction evidence |
| Knowledge RAG | Retrieved investigation guidance |
| Investigation Report | Structured Armenian report |
| Model Performance | Independent test evaluation |
| RAG & AI Evaluation | Retrieval and generation evaluation |

### Export Options

- Armenian PDF investigation report.
- JSON investigation report.

The application validates context-report relationships before displaying investigation cases.

The final dashboard implementation is:

```text
app_dark_fintech.py
```

## Docker Integration

The project contains two separate Docker images.

| Container | Purpose | Observed Image Size |
|---|---|---:|
| Dashboard | Streamlit investigation interface | 1.16 GB |
| Pipeline | CPU-only ML and Hybrid RAG processing | Approximately 3.1 GB before subsequent updates |

### Container Configuration

```text
Dockerfile
Dockerfile.pipeline
docker-compose.yml
.dockerignore
requirements-dashboard.txt
requirements-pipeline.txt
```

The dashboard and ML pipeline are separated to avoid installing unnecessary machine learning dependencies in the interface container.

### Tested Cloud Environment

| Resource | Configuration |
|---|---|
| Platform | GitHub Codespaces |
| Operating System | Linux |
| CPU | 4 cores |
| RAM | Approximately 15 GiB |
| Docker | 29.9.2-2 |
| Docker Compose | 5.6.1 |

The dashboard container passed its health check and the five existing context integrity checks.

The CPU-only investigation pipeline subsequently passed 48 of 48 validation checks for CASE-006.

Qwen inference remains external to Docker and executes on Modal Cloud.

## Installation and Usage

### Prerequisites

- Git.
- Python 3.14 for the tested ML pipeline.
- Required model artifacts.
- Required dataset files for new investigations.
- Compatible historical and knowledge FAISS indexes.
- Compatible cached embedding model for offline retrieval.
- Modal credentials for generating new LLM reports.
- Docker and Docker Compose for optional container execution.

The dashboard can be launched without Docker.

### Clone the Repository

Repository access is required if the repository is private.

```bash
git clone https://github.com/chopuriansmbat/banking-fraud-ai.git
cd banking-fraud-ai
```

### Windows Development Environment

Create a virtual environment using the installed compatible Python interpreter.

```powershell
python -m venv .venv
```

Install the required dependencies.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-dashboard.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-pipeline.txt
.\.venv\Scripts\python.exe -m pip install modal
```

For CPU-only PyTorch installation, use the official PyTorch CPU package index as appropriate for the target platform.

The existing development environment uses `.venv-old` instead of `.venv`.

The original Windows project is located at:

```text
D:\banking-fraud-ai
```

### Dashboard Only

Using the newly created virtual environment:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app_dark_fintech.py
```

Open:

```text
http://localhost:8501
```

Existing validated investigation reports can be reviewed without running a new investigation.

### Data and External Artifacts

Large datasets, vector indexes, embedding caches, and transaction-level predictions are excluded from Git.

For full pipeline execution, provide the matching original artifacts:

```text
data/fraudTrain.csv
data/fraudTest.csv
indexes/historical/
indexes/knowledge/
.cache/huggingface/
results/test_evaluation/test_predictions.csv
```

The indexes, preprocessing objects, knowledge documents, model configuration, and embedding model must correspond to the validated artifact versions.

Arbitrarily rebuilding or replacing these artifacts may invalidate their recorded SHA-256 checksums.

The repository alone is therefore sufficient for reviewing stored results and the dashboard, but not for fully reproducing new investigations without the external artifacts.

### Configure the Existing Windows Embedding Cache

```powershell
$env:HF_HOME = "$PWD\.cache\huggingface"
$env:HF_HUB_CACHE = "$env:HF_HOME\hub"
$env:TRANSFORMERS_CACHE = $env:HF_HUB_CACHE
$env:SENTENCE_TRANSFORMERS_HOME = $env:HF_HUB_CACHE
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
```

Offline execution assumes that the required embedding model is already present.

### Run a New Local Investigation

Use an unused case identifier to avoid overwriting existing validated cases.

```powershell
.\.venv\Scripts\python.exe -m src.main --case-id CASE-007 --test-index 2 --synthetic-only
```

This command executes:

- Historical transaction preparation.
- Feature engineering.
- XGBoost inference.
- Independent test reproduction checks.
- SHAP explanation.
- Structured evidence generation.
- Historical retrieval.
- Knowledge retrieval.
- Hybrid context construction.
- Security and integrity verification.

The command does not generate the Qwen report automatically.

### Generate the Armenian Investigation Report

Configure an authorized Modal account before executing the following command:

```powershell
.\.venv\Scripts\python.exe -m modal run modal_reports_v2.py --case-id CASE-007 --synthetic-only
```

The report generation stage requires internet access and available Modal compute resources.

After successful generation, refresh the dashboard to review the new investigation.

The CASE-007 commands are illustrative examples for a new unused case.

### Docker Dashboard

Execute from the project root in a Docker-compatible Linux environment.

```bash
docker compose build
docker compose up -d
```

Verify container status:

```bash
docker compose ps
curl -fsS http://localhost:8501/_stcore/health
```

Open:

```text
http://localhost:8501
```

For GitHub Codespaces, forward port 8501 using the private port visibility setting.

Stop the dashboard container:

```bash
docker compose down
```

### Docker ML Pipeline

Build the CPU-only pipeline image:

```bash
docker build -f Dockerfile.pipeline -t fraud-investigation-pipeline:1.0 .
```

Verify the command-line interface:

```bash
docker run --rm \
  fraud-investigation-pipeline:1.0 --help
```

Run a new synthetic investigation with the required external artifacts mounted into the container:

```bash
docker run --rm \
  --name fraud-pipeline-test \
  --memory=12g \
  --cpus=4 \
  -e HF_HUB_OFFLINE=1 \
  -e TRANSFORMERS_OFFLINE=1 \
  -e HF_HUB_CACHE=/app/.cache/huggingface/hub \
  -v "$PWD/data:/app/data:ro" \
  -v "$PWD/indexes:/app/indexes:ro" \
  -v "$PWD/.cache/huggingface:/app/.cache/huggingface" \
  -v "$PWD/results:/app/results" \
  fraud-investigation-pipeline:1.0 \
  --case-id CASE-007 \
  --test-index 2 \
  --synthetic-only
```

Datasets and indexes are mounted as read-only volumes.

Generated investigation artifacts are persisted in the host results directory.

Generate the LLM report separately through the Modal integration.

The existing Docker dashboard image contains the results available at build time. Rebuild the dashboard image after adding new investigation reports if they are not already available inside the container.

## End-to-End Validation

Two additional end-to-end investigations were executed to validate the integration beyond the original four demonstration cases.

### CASE-005: Local Windows Investigation

| Metric | Result |
|---|---:|
| Test Index | 0 |
| Pipeline Verification | 48/48 |
| Local Pipeline Execution | 39.09 seconds |
| Modal Report Execution | 25.71 seconds |
| Historical Cases Retrieved | 8 |
| Knowledge Documents Retrieved | 8 |
| Classification Result | True Negative |

### CASE-006: Docker and Modal Investigation

| Metric | Result |
|---|---:|
| Test Index | 1 |
| Transaction Amount | USD 29.84 |
| Fraud Score | 0.00010913 |
| Classification Threshold | 0.04470161 |
| Actual Synthetic Label | 0 |
| Predicted Label | 0 |
| Classification Result | True Negative |
| Prior Transactions | 1,296,676 |
| Feature Validation | 16/16 |
| SHAP Validation | 8/8 |
| Historical Cases Retrieved | 8 |
| Knowledge Documents Retrieved | 8 |
| Accepted Queries | 3 |
| Rejected Queries | 0 |
| Pipeline Verification | 48/48 |
| Docker Pipeline Execution | 20.07 seconds |
| Modal Report Execution | 24.70 seconds |
| Combined Recorded Execution | 44.77 seconds |

Combined execution is the sum of the recorded pipeline and report generation durations. It excludes manual actions and intermediate file transfer time.

The CASE-006 workflow demonstrates:

1. CPU-only investigation inside Docker.
2. Successful historical and semantic retrieval.
3. Security and privacy validation.
4. Preservation of protected artifacts.
5. Transfer of validated context through GitHub.
6. Successful context verification on Windows.
7. Qwen3-8B report generation through Modal.

No model retraining or threshold modification was required during the investigation.

### Validation Artifacts

```text
results/end_to_end/CASE-005/
results/end_to_end/CASE-006/
results/rag/hybrid_context_v2/
results/llm/qwen_reports_v2/
```

These investigations are functional integration tests rather than a statistically representative latency or report-quality benchmark.

## Project Structure

```text
banking-fraud-ai/
    data/
    indexes/
        historical/
        knowledge/
    knowledge_base/
        processed/
        evaluation/
    models/
        final_xgboost_v2.json
        model_config_v2.json
    results/
        advanced_features/
        final_model_v2/
        test_evaluation/
        shap_v2/
        evidence/
        rag/
        llm/
        end_to_end/
    src/
        audits/
        eda/
        evaluation/
        evidence/
        explainability/
        inference/
        llm/
        preprocessing/
        rag/
        training/
        visualization/
        main.py
    .streamlit/
    app_dark_fintech.py
    modal_reports_v2.py
    Dockerfile
    Dockerfile.pipeline
    docker-compose.yml
    requirements.txt
    requirements-dashboard.txt
    requirements-pipeline.txt
    .dockerignore
    .gitattributes
    .gitignore
    README.md
```

Large data, index, and cache directories are local runtime artifacts and are not distributed through Git.

## Limitations

The project is an academic research prototype.

Its main limitations include:

- Synthetic rather than real banking transaction data.
- Potentially optimistic performance caused by synthetic data generation patterns.
- Limited external generalization evidence.
- Uncalibrated fraud scores.
- Reduced recall for some small-amount fraud transactions.
- SHAP explanations that describe model behavior rather than causality.
- Historical similarity that does not establish fraudulent intent.
- Partially judged retrieval relevance labels.
- Development-set retrieval optimization.
- Limited investigation report evaluation.
- No completed independent expert assessment of final LLM report accuracy.
- Dependence on external Modal infrastructure for new LLM reports.
- Dependence on matching external model, index, and dataset artifacts.
- Unpinned versions of some additional runtime dependencies.
- No completed production-scale security or regulatory compliance assessment.

The system must not be used as the sole basis for blocking transactions, accusing customers of fraud, or making other consequential banking decisions.

## Future Improvements

Potential future research directions include:

- Evaluation on authorized real-world transaction data.
- Fraud score calibration.
- Improved low-value fraud detection.
- Independent retrieval relevance annotation.
- Frozen holdout retrieval evaluation.
- Expert-led investigation report evaluation.
- Systematic adversarial testing.
- Production-grade authentication and authorization.
- Automated artifact versioning.
- Dependency locking and reproducible builds.
- Monitoring for data and model drift.
- Integration with approved banking investigation workflows.

These improvements are outside the current prototype scope.

## Development Status

- [x] Data quality assessment
- [x] Exploratory data analysis
- [x] Feature engineering
- [x] Machine learning baselines
- [x] Advanced XGBoost model
- [x] Neural network comparison
- [x] Hyperparameter optimization
- [x] Threshold optimization
- [x] Independent test evaluation
- [x] SHAP explainability
- [x] Historical FAISS retrieval
- [x] Knowledge base development
- [x] Semantic retrieval evaluation
- [x] Hybrid RAG
- [x] Qwen3-8B integration
- [x] Armenian report generation
- [x] Dark FinTech dashboard implementation
- [x] Docker dashboard integration
- [x] CPU-only Docker pipeline
- [x] Cross-platform integrity preservation
- [x] End-to-end integration testing
- [ ] Independent expert report evaluation
- [ ] Production deployment

## References

### Dataset and Project Artifacts

- Sparkov synthetic credit card fraud detection dataset.
- Project knowledge base source registry and document metadata.
- `results/test_evaluation/test_metrics.csv`
- `results/rag/retriever_v2/comparison.csv`
- `results/end_to_end/`

### Technical References

- [XGBoost Documentation](https://xgboost.readthedocs.io/)
- [Scikit-learn Documentation](https://scikit-learn.org/)
- [SHAP Documentation](https://shap.readthedocs.io/)
- [FAISS](https://github.com/facebookresearch/faiss)
- [BAAI/bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5)
- [Sentence Transformers](https://www.sbert.net/)
- [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B)
- [PyTorch](https://pytorch.org/)
- [Modal Documentation](https://modal.com/docs)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Docker Documentation](https://docs.docker.com/)
- [GitHub Codespaces Documentation](https://docs.github.com/en/codespaces)

---

## Project Purpose

Developed as a machine learning and artificial intelligence capstone project focused on explainable financial fraud investigation, retrieval-augmented generation, and practical AI system integration.

**Research prototype. Evidence-grounded decision support. Human review required.**
