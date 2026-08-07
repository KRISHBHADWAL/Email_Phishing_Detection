# 🛡️ Phishing Email Detection using ML, Deep Learning & Transformers

A comprehensive benchmarking pipeline that compares **18 models** across three paradigms — Classical Machine Learning, Deep Learning, and Transformer-based architectures — for email phishing detection.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Models](#models)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Setup & Installation](#setup--installation)
- [How to Run](#how-to-run)
- [Configuration](#configuration)
- [Output & Results](#output--results)
- [Research Papers](#research-papers)
- [Author](#author)

---

## Overview

Phishing emails remain one of the most prevalent cyber threats. This project provides a rigorous, end-to-end pipeline to benchmark **18 classification models** on a balanced dataset of legitimate (ham) and phishing emails. The pipeline includes:

- **Data preprocessing** with balanced sampling from two public datasets
- **Exploratory Data Analysis** with word clouds and distribution plots
- **9 Classical ML models** using TF-IDF features
- **2 Deep Learning baselines** (FNN and BiLSTM)
- **7 Transformer architectures** with hyperparameter grid search, early stopping, and mixed-precision training
- **Statistical significance testing** (McNemar's test)
- **Adversarial robustness evaluation** (character-level perturbations)
- **LIME explainability** for model interpretability
- **Comprehensive final verdict** with paradigm-level analysis

---

## Architecture

The pipeline is organized into **5 phases**:

```
Phase 1 ──→ Data Loading & Preprocessing (Enron + Nazario → Balanced 10k samples)
Phase 1.5 ─→ Exploratory Data Analysis (Class balance, word clouds, distributions)
Phase 2 ──→ Classical ML (9 models × TF-IDF features)
Phase 3 ──→ Deep Learning (FNN on TF-IDF + BiLSTM on sequences)
Phase 4 ──→ Transformers (7 models × 6 hyperparameter configs × 20 epochs)
Phase 5 ──→ Analysis & Verdict (comparison charts, statistical tests, LIME, adversarial)
```

---

## Models

### Classical Machine Learning (9 models)
| # | Model | Feature Extraction |
|---|-------|--------------------|
| 1 | Logistic Regression | TF-IDF |
| 2 | Multinomial Naive Bayes | TF-IDF |
| 3 | Linear SVM | TF-IDF |
| 4 | Decision Tree | TF-IDF |
| 5 | Random Forest | TF-IDF |
| 6 | SGD Classifier | TF-IDF |
| 7 | XGBoost | TF-IDF |
| 8 | LightGBM | TF-IDF |
| 9 | CatBoost | TF-IDF |

### Deep Learning (2 models)
| # | Model | Input |
|---|-------|-------|
| 1 | Feed-Forward Neural Network (FNN) | TF-IDF dense vectors |
| 2 | Bidirectional LSTM (BiLSTM) | Keras text sequences |

### Transformers (7 models)
| # | Model | HuggingFace Identifier |
|---|-------|------------------------|
| 1 | DistilBERT | `distilbert-base-uncased` |
| 2 | BERT | `bert-base-uncased` |
| 3 | RoBERTa | `roberta-base` |
| 4 | ALBERT | `albert-base-v2` |
| 5 | ELECTRA | `google/electra-small-discriminator` |
| 6 | XLNet | `xlnet-base-cased` |
| 7 | DeBERTa | `microsoft/deberta-v3-small` |

Each transformer is trained with a **hyperparameter grid search** (3 learning rates × 2 batch sizes = 6 configs per model) and up to **20 epochs** with early stopping (patience=3).

---

## Dataset

The pipeline uses two publicly available email datasets:

| Dataset | Description | Source |
|---------|-------------|--------|
| **Enron** | Legitimate corporate emails from the Enron corpus | [Mendeley Data (ID: 8339691)](https://data.mendeley.com/) |
| **Nazario** | Known phishing emails collected by Jose Nazario | [Mendeley Data (ID: 8339691)](https://data.mendeley.com/) |

- **Combined**: ~36,000+ emails
- **Balanced sample**: 5,000 ham + 5,000 phishing = **10,000 emails**
- **Split**: 80% train / 20% test (stratified)

The CSV files are stored via **Git LFS** due to their size.

---

## Project Structure

```
Email_Phishing/
│
├── README.md                              # This file
├── run_full_pipeline.py                   # Standalone Python pipeline script
├── phishing_model_validation.ipynb        # Jupyter notebook (V1)
├── phishing_model_validation_v2.ipynb     # Jupyter notebook (V2 — enhanced)
├── requirements.txt                       # Pip dependencies
├── environment.yml                        # Conda environment (email-phishing)
├── .gitignore                             # Git exclusion rules
├── .gitattributes                         # Git LFS tracking rules
│
├── Data_set/
│   └── datasets/
│       └── 8339691/
│           ├── Enron.csv                  # Legitimate emails (~45 MB, LFS)
│           └── Nazario.csv               # Phishing emails (~8 MB, LFS)
│
└── Research_papers/                       # Referenced academic papers
    ├── 1242572.1242660.pdf
    ├── 1907.11692v1.pdf                   # RoBERTa
    ├── 2024_IC3Report.pdf                 # FBI IC3 Report
    ├── 2511.12085v2.pdf
    ├── 2939672.2939778.pdf
    ├── 978-3-540-30115-8_22.pdf
    ├── N19-1423.pdf                       # BERT for NLP
    ├── NIPS-2017-a-unified-approach-to-interpreting-model-predictions-Paper.pdf  # SHAP
    ├── NIPS-2017-attention-is-all-you-need-Paper.pdf  # Attention / Transformers
    ├── applsci-15-03396-v2.pdf
    └── electronics-13-04877-with-cover.pdf
```

> **Note:** Generated directories (`models/`, `output/`, `catboost_info/`) are created at runtime and excluded from version control.

---

## Setup & Installation

### Option 1: Conda (Recommended)

```bash
# Clone the repository
git clone https://github.com/KRISHBHADWAL/Email_Phishing_Detection.git
cd Email_phising

# Create the conda environment
conda env create -f environment.yml

# Activate it
conda activate email-phishing
```

### Option 2: Pip

```bash
# Clone the repository
git clone https://github.com/KRISHBHADWAL/Email_Phishing_Detection.git
cd Email_phising

# Install dependencies
pip install -r requirements.txt
```

> **GPU Support:** For CUDA-accelerated training, ensure you have the appropriate PyTorch version for your GPU. Visit [pytorch.org](https://pytorch.org/get-started/locally/) for installation commands specific to your CUDA version.

---

## How to Run

### Jupyter Notebook (Interactive)

```bash
jupyter notebook phishing_model_validation_v2.ipynb
# Then: Kernel → Restart & Run All
```

### Python Script (Headless)

```bash
python run_full_pipeline.py
```

**Estimated Runtime:**
- 🚀 **GPU (RTX 2060):** ~3–6 hours
- 🐢 **CPU only:** ~12–24+ hours (transformer training will be very slow)

---

## Configuration

Key hyperparameters can be adjusted in the script/notebook header:

```python
# Transformer training
MAX_EPOCHS = 20              # Maximum epochs per config
EARLY_STOP_PATIENCE = 3      # Stop if val F1 doesn't improve for N epochs
LEARNING_RATES = [2e-5, 3e-5, 5e-5]
BATCH_SIZES = [16, 32]
MAX_SEQ_LEN = 128            # Token sequence length
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1

# Data sizes for transformer training
TRANSFORMER_TRAIN_SIZE = 2000
TRANSFORMER_VAL_SIZE = 500
```

---

## Output & Results

After a full pipeline run, the following directories and files are generated:

```
models/
├── ml/                         # 9 ML models + TF-IDF vectorizer (.joblib)
├── dl/                         # FNN + BiLSTM models (.h5)
└── transformers/               # 7 transformer models + tokenizers
    ├── distilbert/
    ├── bert/
    ├── roberta/
    ├── albert/
    ├── electra/
    ├── xlnet/
    └── deberta/

output/
├── full_comparison_table.csv   # All 18 models with metrics
├── final_verdict.txt           # Comprehensive analysis & recommendations
├── all_results.json            # Raw results in JSON format
└── plots/
    ├── eda_class_balance_wordcount.png
    ├── eda_wordclouds.png
    ├── ml_comparison.png
    ├── transformer_training_curves.png
    ├── grand_comparison_paradigm.png
    ├── efficiency_frontier.png
    └── radar_chart_paradigm.png
```

---

## Research Papers

The `Research_papers/` folder contains key academic references used in this project:

| Paper | Topic |
|-------|-------|
| Attention Is All You Need (NIPS 2017) | Transformer architecture |
| BERT: Pre-training of Deep Bidirectional Transformers (N19-1423) | BERT model |
| RoBERTa (1907.11692) | Robustly optimized BERT |
| A Unified Approach to Interpreting Model Predictions (NIPS 2017) | SHAP explainability |
| FBI IC3 Report 2024 | Phishing threat landscape |
| Additional papers on phishing detection and NLP methods | Various |

---

## License

This project is for academic and research purposes.
