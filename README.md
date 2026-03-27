# Quantifying Semantic Shift in Financial NLP: An MLOps Evaluation Framework

<!-- PROJECT SHIELDS -->
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Python Version](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![arXiv](https://img.shields.io/badge/arXiv-2510.0205-b31b1b.svg)](https://arxiv.org/abs/2510.00205v1)
[![Prefect](https://img.shields.io/badge/Prefect-Orchestration-blue)](https://www.prefect.io/)
[![MLflow](https://img.shields.io/badge/MLflow-Tracking-0194E2)](https://mlflow.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=flat&logo=PyTorch&logoColor=white)](https://pytorch.org/)
[![HuggingFace](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-blue)](https://huggingface.co/)
--

This repository provides a production-ready, modular MLOps pipeline implementation of the research methodology from the 2025 paper: **"Quantifying Semantic Shift in Financial NLP: Robust Metrics for Market Prediction Stability"** by Zhongtian Sun, Chenghao Xiao, Anoushka Harit, and Jongmin Yu.

The project delivers an end-to-end computational framework for evaluating financial NLP models against macroeconomic regime shifts. Engineered for robustness and reproducibility, it features Prefect for workflow orchestration, MLflow for experiment tracking, and a strictly modularized Python architecture.

## Table of Contents

- [Introduction](#introduction)
- [Methodology & Architecture](#methodology--architecture)
- [Key Features](#key-features)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Usage (CLI)](#usage)
- [Configuration](#configuration)
- [Diagnostic Metrics Implemented](#diagnostic-metrics-implemented)
- [License](#license)
- [Citation](#citation)

## Introduction

Standard metrics like Mean Squared Error (MSE) often fail to capture how financial NLP models degrade when underlying macroeconomic conditions (regimes) shift. This pipeline operationalizes a structured evaluation framework that explicitly tests models across different temporal regimes.

Using a configuration-driven approach, the pipeline automatically:
1. Validates and cleanses time-series financial news and market data.
2. Partitions data chronologically into macroeconomic regimes (e.g., Pre-COVID, COVID) to prevent lookahead bias.
3. Extracts TF-IDF and Transformer-based sentence embeddings.
4. Trains multiple model architectures (LSTM, Text Transformer, Feature-Enhanced MLP) per regime.
5. Computes four advanced diagnostic metrics linking financial causal attribution to semantic perturbation.
6. Quantifies linguistic shift via Jensen-Shannon Divergence.

## Methodology & Architecture

The pipeline is organized into explicit functional stages managed by **Prefect**:

- **Ingestion (`src/ingestion/`)**: Strict quality assessment distinguishing genuine missing data from intentional structural nulls.
- **Preprocessing (`src/preprocessing/`)**: Validated temporal regime assignment and chronological train/val/test splits.
- **Features (`src/features/`)**: Hybrid generation of TF-IDF matrices and `sentence-transformers` embeddings.
- **Training (`src/training/`)**: Scalable, idempotent model training loops configured for LSTMs, HuggingFace transformers, and MLPs. Integrates **MLflow** for hyperparameter and artifact tracking.
- **Explainability (`src/explainability/`)**: Execution engine for complex metrics (FCAS, PCS, NLICS).
- **Monitoring (`src/monitoring/`)**: Continuous semantic drift quantification and cross-regime correlation analysis.

## Key Features

- **End-to-end MLOps Orchestration:** Managed entirely by Prefect flows, ensuring observable, resumable, and auditable execution.
- **Configuration-Driven:** All experimental parameters (regime dates, architectures, hyperparameters) live in `config.yaml`. No code modifications required for new experiments.
- **Idempotent Execution:** The training pipeline detects existing checkpoints and skips redundant training unless `FORCE_RETRAIN` is enabled.
- **Test Mode:** A robust smoke-testing toggle (`TEST_MODE=True`) allows rapid pipeline validation on a subset of architectures.
- **Centralized Tracking:** MLflow automatically logs all model checkpoints, parameters, and loss metrics.
- **Headless Compatibility:** Fully automated report generation without blocking interactive GUI calls (e.g., safe diagnostic plotting).

## Project Structure

```
quantifying_semantic_shift_financial_nlp/
│
├── config.yaml             # Master configuration file (regimes, models, splits)
├── run_pipeline.py         # Main CLI entrypoint and Prefect Flow definition
├── requirements.txt        # Python package dependencies
├── src/                    # Core modularized source code
│   ├── ingestion/          # Data validation and cleansing
│   ├── preprocessing/      # Regime assignment and splitting
│   ├── features/           # TF-IDF and embeddings
│   ├── training/           # Model definitions and training loops
│   ├── explainability/     # Diagnostic metrics (FCAS, PCS, etc.)
│   └── monitoring/         # Drift detection
├── notebooks/              # Exploratory and legacy draft notebooks
├── scripts/                # Synthetic data generation utilities
└── reports/                # Pipeline-generated artifacts and visualizations
```

## Prerequisites

- Python 3.9+
- An OpenAI API key set as an environment variable (`OPENAI_API_KEY`) for the NLICS metric.

## Installation

1. **Clone the repository:**
   ```sh
   git clone https://github.com/arnav-chauhan-kgpian/macro-semantix.git
   cd macro-semantix   ```

2. **Create and activate a virtual environment:**
   ```sh
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```sh
   pip install -r requirements.txt
   ```

4. **Set Environment Variable:**
   ```sh
   export OPENAI_API_KEY="your_api_key_here"  # On Windows: set OPENAI_API_KEY=your_api_key_here
   ```

## Usage

The primary workflow is executed via the `run_pipeline.py` Command Line Interface. 

1. Ensure your processed data is available (the script defaults to `data/processed/financial_data.pkl`). If absent, a synthetic generator will be invoked.
2. Run the pipeline:

```sh
python run_pipeline.py
```

### Modes of Execution

Inside `run_pipeline.py`, two key constants control execution:

- `TEST_MODE`: When `True`, the pipeline truncates architectures to run a rapid end-to-end smoke test. Set to `False` for production research.
- `FORCE_RETRAIN`: When `True`, ignores existing checkpoints in the `checkpoints/` directory and re-trains all models from scratch.

### Viewing MLflow Tracking

To view your trained models and metrics:

```sh
mlflow ui
```
Then open `http://127.0.0.1:5000` in your web browser.

## Configuration

The `config.yaml` file controls the entire study. 

- **`experimental_design`**: Define regimes (`start_date`, `end_date`), target return horizons, and chronological split ratios (e.g., 70/15/15).
- **`model_training`**: Define epochs, batch sizes, learning rates, and fine-grained architecture kwargs for LSTMs and Transformers.
- **`explainability`**: Configure NLP boundaries (like the `pcs_perturbation_map`) and LLM usage.

## Diagnostic Metrics Implemented

The pipeline computes four novel robustness metrics:

- **FCAS (Financial Causal Attribution Score):** Alignment of prediction direction with simple causal keywords.
- **PCS (Patent Cliff Sensitivity):** Magnitude of prediction change under controlled semantic perturbation.
- **TSV (Temporal Semantic Volatility):** Average Euclidean distance drift between embeddings of consecutive documents.
- **NLICS (NLI-based Logical Consistency Score):** Uses LLM entailment to assess if a prediction logically follows the raw news text.

## License

This project is licensed under the MIT License. See the `LICENSE` file for details.

## Citation

If you use this code or the methodology in your research, please cite the original paper:

```bibtex
@inproceedings{sun2025quantifying,
  author    = {Sun, Zhongtian and Xiao, Chenghao and Harit, Anoushka and Yu, Jongmin},
  title     = {Quantifying Semantic Shift in Financial NLP: Robust Metrics for Market Prediction Stability},
  booktitle = {Proceedings of the 6th ACM International Conference on AI in Finance},
  series    = {ICAIF '25},
  year      = {2025},
  publisher = {ACM}
}
```
