# Phishing Email Detection: Benchmarking ML, Deep Learning & Transformers

An end-to-end research pipeline for classifying email messages as **legitimate (ham)** or **phishing**. The project compares classical machine-learning models, neural-network baselines, and transformer language models under a shared evaluation workflow.

The central research question is practical as well as technical:

> Do transformer models provide a meaningful detection improvement over classical machine learning, and does that improvement justify their additional computational cost?

[View the repository](https://github.com/KRISHBHADWAL/Email_Phishing_Detection)

---

## Project at a glance

| Area | Implementation |
|---|---|
| Task | Binary email classification: ham vs. phishing |
| Data sources | Enron email corpus and Nazario phishing corpus |
| Experimental sample | Balanced sample of 10,000 emails (5,000 per class), as configured in the pipeline |
| Classical ML | 9 algorithms using TF-IDF features |
| Deep learning | Feed-forward neural network (FNN) and bidirectional LSTM (BiLSTM) |
| Transformers | DistilBERT, BERT, RoBERTa, ALBERT, ELECTRA, XLNet and DeBERTa |
| Evaluation | Accuracy, macro precision, macro recall, macro F1 and inference latency |
| Further analysis | McNemar's test, character-level perturbation tests and LIME explanations |
| Main entry points | `run_full_pipeline.py` and `phishing_model_validation_v2.ipynb` |

*The figures above describe the intended/configured experiment. Actual scores and runtime depend on the environment and should be taken from a completed run's output files.*

## Recorded benchmark results

The repository currently includes a completed result snapshot in [`output/all_results.json`](output/all_results.json). The table below highlights the best recorded model in each model family.

| Model family | Best model | Accuracy | Macro F1 | Inference latency |
|---|---|---:|---:|---:|
| Classical ML | SGD Classifier | 98.43% | 0.9843 | 0.05 ms/email |
| Deep learning | FNN | 98.20% | 0.9820 | 0.095 ms/email |
| Transformers | BERT | **98.80%** | **0.9880** | 4.39 ms/email |

In this saved run, BERT achieves the highest macro F1, while the SGD Classifier offers a strong score with substantially lower measured inference latency. These are results from the committed experiment—not guarantees of performance on other datasets or in a live email environment. Consult the JSON file for all 18 model entries and the full set of recorded metrics.

### Model comparison visualisations

**Overall comparison across all 18 models**

![Overall model comparison](output/evaluation_charts/chart_grand_comparison.png)

**Classical machine-learning models**

![Classical machine-learning comparison](output/evaluation_charts/chart_classical_ml.png)

**Transformer models**

![Transformer comparison](output/evaluation_charts/chart_transformers.png)

The comparison charts are stored in `output/evaluation_charts/`. The accompanying `verify_charts.py` contains consistency checks against the saved JSON metrics.

## What the pipeline does

The full workflow is organised into five stages:

1. **Data preparation** – loads the Enron and Nazario datasets, combines email subject/body text, removes unsuitable records, creates a balanced sample and performs a stratified train/test split.
2. **Exploratory analysis** – examines class distribution and message length, and generates word-cloud visualisations for the two classes.
3. **Classical machine learning** – vectorises text with TF-IDF (including unigrams and bigrams) and trains nine traditional classifiers.
4. **Deep learning and transformers** – trains FNN and BiLSTM baselines, then fine-tunes seven pretrained transformer architectures using the configured hyperparameter search and early-stopping strategy.
5. **Evaluation and interpretation** – compares model metrics and inference latency, performs statistical and perturbation-based analysis, generates LIME explanations, and writes a final summary.

## Models compared

### Classical machine learning

All classical models use TF-IDF text features.

| Model | Family |
|---|---|
| Logistic Regression | Linear classifier |
| Multinomial Naive Bayes | Probabilistic |
| Linear Support Vector Machine | Linear classifier |
| Decision Tree | Tree-based |
| Random Forest | Ensemble |
| SGD Classifier | Linear / stochastic optimisation |
| XGBoost | Gradient boosting |
| LightGBM | Gradient boosting |
| CatBoost | Gradient boosting |

### Deep learning

| Model | Input representation |
|---|---|
| Feed-Forward Neural Network (FNN) | TF-IDF feature vectors |
| Bidirectional LSTM (BiLSTM) | Tokenised email text |

### Transformer architectures

| Model | Hugging Face checkpoint |
|---|---|
| DistilBERT | `distilbert-base-uncased` |
| BERT | `bert-base-uncased` |
| RoBERTa | `roberta-base` |
| ALBERT | `albert-base-v2` |
| ELECTRA | `google/electra-small-discriminator` |
| XLNet | `xlnet-base-cased` |
| DeBERTa | `microsoft/deberta-v3-small` |

The current pipeline configures a search over three learning rates and two batch sizes for each transformer, with a maximum of 20 epochs and early stopping. See the script/notebook for the exact settings used by a run.

## Dataset

The experiment uses two email corpora:

- **Enron** – a corpus of legitimate business email.
- **Nazario** – a collection of phishing email.

The pipeline combines the sources and samples a balanced working dataset of 5,000 legitimate and 5,000 phishing messages. It uses a stratified 80/20 train/test split so both classes are represented in each partition.

The repository includes a `Data_set/` directory. Check the dataset directory and Git LFS configuration before running the project; large dataset files may be stored using Git LFS. The original source attribution and dataset-specific terms should be retained when redistributing the data.

## Repository structure

```text
Email_Phishing_Detection/
├── Data_set/                         # Email datasets
├── Research_papers/                  # Background and related research
├── models/                            # Generated model artefacts (runtime)
├── output/
│   ├── all_results.json               # Recorded metrics for all 18 models
│   ├── final_verdict.txt              # Recorded experiment summary
│   └── evaluation_charts/             # Model comparison visualisations

├── README.md                          # Project documentation
├── PROJECT_BREAKDOWN.md               # Detailed implementation walkthrough
├── environment.yml                    # Conda environment definition
├── requirements.txt                   # Python dependencies
├── run_full_pipeline.py               # Standalone pipeline
└── phishing_model_validation_v2.ipynb # Interactive validation notebook
```

The `models/` and `output/` directories are generated by the pipeline and may not exist until a run has completed. The repository also contains a detailed [project breakdown](PROJECT_BREAKDOWN.md).

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/KRISHBHADWAL/Email_Phishing_Detection.git
cd Email_Phishing_Detection
```

### 2. Get the dataset files

If the dataset files are tracked with Git LFS, install Git LFS and pull the tracked objects:

```bash
git lfs install
git lfs pull
```

Make sure the expected CSV files are present in the dataset directory before starting the pipeline.

### 3. Install dependencies

**Option A – Conda (recommended)**

```bash
conda env create -f environment.yml
conda activate email-phishing
```

**Option B – pip**

```bash
python -m venv .venv

# Linux / macOS
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
```

Use a Python version compatible with the packages pinned in `environment.yml` / `requirements.txt`. For GPU training, install a PyTorch build compatible with your CUDA setup by following the [official PyTorch installation guide](https://pytorch.org/get-started/locally/).

## Run the project

### Run the complete pipeline

```bash
python run_full_pipeline.py
```

### Use the notebook

```bash
jupyter lab phishing_model_validation_v2.ipynb
```

Run the notebook cells in order. The standalone script is the convenient entry point for a full run; the notebook is useful for inspecting and experimenting with individual stages.

**Compute note:** Training seven transformer architectures across multiple configurations is computationally intensive. A CUDA-capable GPU is strongly recommended. Actual runtime varies with GPU/CPU, memory, dataset I/O and configuration; no fixed runtime is guaranteed.

## Evaluation approach

The pipeline records several complementary metrics:

- **Accuracy** – overall proportion of correctly classified emails.
- **Macro precision, recall and F1** – class-balanced metrics that treat ham and phishing equally.
- **Inference latency** – measured prediction time, useful for comparing practical deployment trade-offs.
- **McNemar's test** – compares paired classification outcomes for selected models.
- **Character-level perturbations** – probes how selected models respond to typo-like and character-substitution changes.
- **LIME** – provides local feature explanations for selected predictions.

These analyses are intended to support model comparison, not to establish production-grade phishing protection. Results should be interpreted alongside the dataset composition, possible source bias, test methodology and the limitations of synthetic perturbations.

## Outputs

After a successful full run, the pipeline writes artefacts under `models/` and `output/`. The documented outputs include:

```text
models/
├── ml/               # Classical ML models and TF-IDF vectoriser
├── dl/               # FNN and BiLSTM artefacts
└── transformers/     # Fine-tuned transformer models/tokenisers

output/
├── all_results.json
├── final_verdict.txt
├── full_comparison_table.csv
└── evaluation_charts/
    ├── chart_grand_comparison.png
    ├── chart_classical_ml.png
    ├── chart_transformers.png
    ├── chart_adversarial.png
    └── verify_charts.py

<!-- Additional plots may be generated by the full pipeline under its configured output directory. -->

<!--
    ├── eda_class_balance_wordcount.png
    ├── eda_wordclouds.png
    ├── ml_comparison.png
    ├── transformer_training_curves.png
    ├── grand_comparison_paradigm.png
    ├── efficiency_frontier.png
    └── radar_chart_paradigm.png
```

The exact files produced can vary by execution path and successful completion of each stage. Use `full_comparison_table.csv` and `all_results.json` as the primary machine-readable results, and `final_verdict.txt` for the generated textual summary.

## Research material

The `Research_papers/` directory contains papers and supporting material related to phishing detection, language models and interpretability. It includes references such as:

- *Attention Is All You Need* – transformer architecture.
- *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*.
- *RoBERTa: A Robustly Optimized BERT Pretraining Approach*.
- *A Unified Approach to Interpreting Model Predictions* – LIME/SHAP-related interpretability background.
- FBI Internet Crime Complaint Center (IC3) reporting and additional phishing/NLP research.

Refer to the individual papers for complete bibliographic details and use the original publishers' versions when citing them in academic work.

## Limitations and responsible use

- The dataset is a curated sample and may not represent the distribution or diversity of email encountered in a live organisation.
- Dataset provenance, collection period, duplicates, and source-specific vocabulary can influence measured performance.
- A balanced test set is useful for model comparison but does not directly represent real-world phishing prevalence.
- Character-level perturbations are only a limited proxy for adaptive attacker behaviour.
- Model scores do not guarantee detection of new, targeted or sophisticated phishing campaigns.

This project is intended for academic experimentation and research. Do not use its predictions as the sole basis for security decisions or as a replacement for layered email security controls and human review.

## Author

**Krish Bhadwal**

- GitHub: [@KRISHBHADWAL](https://github.com/KRISHBHADWAL)
- Project: [Email Phishing Detection](https://github.com/KRISHBHADWAL/Email_Phishing_Detection)

---

If you use or build on this work, please cite the original datasets and research papers appropriately.
