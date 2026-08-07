# 📖 Project Breakdown: Phishing Email Detection Pipeline

> A detailed walkthrough of what this project does, how the code is organized, and what changed between V1 and V2.

---

## 🎯 What We Are Doing

We are building a **phishing email detection system** that classifies emails as either **legitimate (ham)** or **phishing**. Instead of relying on a single model, we benchmark **18 different models** across three paradigms:

1. **Classical Machine Learning** — Fast, lightweight models using TF-IDF text features
2. **Deep Learning** — Neural networks that learn sequential patterns in text
3. **Transformers** — State-of-the-art pre-trained language models fine-tuned for phishing detection

The goal is to answer: *Do transformer models actually outperform traditional ML for phishing detection, and is the extra computational cost worth it?*

---

## 🔄 Pipeline Overview (5 Phases)

```
┌─────────────────────────────────────────────────────────────────────┐
│                    PHASE 1: DATA PREPROCESSING                      │
│  Load Enron (legitimate) + Nazario (phishing) CSVs                  │
│  → Combine subject + body into single text field                    │
│  → Balance: 5,000 ham + 5,000 phishing = 10,000 emails              │
│  → 80/20 stratified train-test split                                │
└─────────────────────────┬───────────────────────────────────────────┘
                          ▼
┌─────────────────────────────────────────────────────────────────────┐
│                  PHASE 1.5: EXPLORATORY DATA ANALYSIS               │
│  → Class distribution bar chart                                     │
│  → Word count distribution by class                                 │
│  → Word clouds (ham vs phishing vocabulary comparison)              │
└─────────────────────────┬───────────────────────────────────────────┘
                          ▼
┌─────────────────────────────────────────────────────────────────────┐
│                 PHASE 2: CLASSICAL MACHINE LEARNING                 │
│  TF-IDF Vectorization (15,000 features, bigrams)                    │
│  → Train 9 models: LR, NB, SVM, DT, RF, SGD, XGBoost, LGB, CB       │
│  → Measure: Accuracy, Precision, Recall, F1, Latency                │
└─────────────────────────┬───────────────────────────────────────────┘
                          ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    PHASE 3: DEEP LEARNING                           │
│  → FNN: Feed-forward network on TF-IDF dense vectors (5 epochs)     │
│  → BiLSTM: Bidirectional LSTM on token sequences (3 epochs)         │
└─────────────────────────┬───────────────────────────────────────────┘
                          ▼
┌─────────────────────────────────────────────────────────────────────┐
│                   PHASE 4: TRANSFORMERS                             │
│  7 pre-trained models × hyperparameter grid × up to 20 epochs       │
│  → DistilBERT, BERT, RoBERTa, ALBERT, ELECTRA, XLNet, DeBERTa       │
│  → Grid search: 3 learning rates × 2 batch sizes = 6 configs each   │
│  → Early stopping (patience=3), mixed-precision, warmup scheduling  │
└─────────────────────────┬───────────────────────────────────────────┘
                          ▼
┌─────────────────────────────────────────────────────────────────────┐
│               PHASE 5: ANALYSIS & FINAL VERDICT                     │
│  → Grand comparison table (all 18 models ranked by F1)              │
│  → Paradigm bar chart (ML=green, DL=blue, Transformers=red)         │
│  → Efficiency frontier (F1 vs latency scatter, log scale)           │
│  → Radar chart (best model per paradigm)                            │
│  → McNemar's statistical significance test                          │
│  → Adversarial robustness (character-level perturbations)           │
│  → LIME explainability (feature importance for predictions)         │
│  → Final verdict with paradigm averages and recommendations         │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 📓 Version 1 — `phishing_model_validation.ipynb`

**32 cells** | The original baseline notebook.

### Cell-by-Cell Breakdown

| Cell | Type | Section | What It Does |
|------|------|---------|--------------|
| 0 | Markdown | Title | Project title, objectives, and overview |
| 1–2 | Markdown + Code | **Setup** | Import all libraries: pandas, sklearn, matplotlib, seaborn, wordcloud, tensorflow, torch, transformers |
| 3–4 | Markdown + Code | **Data Loading** | Load `Enron.csv` (legitimate) and `Nazario.csv` (phishing) from `Data_set/datasets/8339691/` |
| 5–6 | Markdown + Code | **Preprocessing** | Combine subject + body → single `text` column, drop empty rows, balance to 5,000 per class |
| 7–8 | Markdown + Code | **EDA** | Compute word/character counts, plot class balance bar chart and word count histograms by class |
| 9–10 | Markdown + Code | **Word Clouds** | Generate side-by-side word clouds for ham (blue) and phishing (red) vocabulary |
| 11–12 | Markdown + Code | **Train-Test Split** | 80/20 stratified split, TF-IDF vectorization (10,000 features, bigrams) |
| 13–14 | Markdown + Code | **Classical ML** | Train 9 models (LR, NB, SVM, DT, RF, SGD, XGBoost, LightGBM, CatBoost), collect accuracy/F1/latency |
| 15–16 | Markdown + Code | **Deep Learning** | Train FNN (5 epochs on TF-IDF dense) + BiLSTM (3 epochs on token sequences) |
| 17–18 | Markdown + Code | **Transformer** | Fine-tune **DistilBERT only** (1 model, single config, 3 epochs) |
| 19–20 | Markdown + Code | **Results Table** | Combine all results into a single DataFrame, display ranked by F1-Macro |
| 21–22 | Markdown + Code | **Bar Chart** | Grouped bar chart comparing Accuracy and F1 across all models |
| 23–24 | Markdown + Code | **Latency Plot** | Scatter plot of F1 vs inference latency (accuracy-efficiency trade-off) |
| 25–26 | Markdown + Code | **McNemar's Test** | Statistical significance test between best ML vs DistilBERT |
| 27–28 | Markdown + Code | **Adversarial Test** | Inject character-level typos (swaps, l33t speak) and re-evaluate robustness |
| 29–30 | Markdown + Code | **LIME** | LIME explainability for best ML model and DistilBERT on a sample email |
| 31 | Markdown | **Verdict** | Summary of findings, paradigm comparison, and recommendations |

### V1 Limitations
- Only **1 transformer** (DistilBERT) — not enough to generalize about transformers as a paradigm
- **3 epochs** — too few for convergence, no hyperparameter tuning
- No model saving — everything lives only in notebook memory
- No radar chart or efficiency frontier visualization
- No automated final verdict generation

---

## 📓 Version 2 — `phishing_model_validation_v2.ipynb`

**45 cells** | The enhanced version with 7 transformers, hyperparameter tuning, and full artifact saving.

### Cell-by-Cell Breakdown

| Cell | Type | Section | What It Does |
|------|------|---------|--------------|
| 0 | Markdown | Title | Enhanced V2 title with changelog |
| 1–2 | Markdown + Code | **Setup** | Same imports as V1, plus `OrderedDict` for transformer configs, `gc` for memory management |
| 3–4 | Markdown + Code | **Data Loading** | Same as V1 — load Enron + Nazario CSVs |
| 5–6 | Markdown + Code | **Preprocessing** | Same as V1 — combine, clean, balance to 5k per class |
| 7–8 | Markdown + Code | **🆕 Save Preprocessed Data** | Save `balanced_emails.csv` and `full_combined_emails.csv` to `Data_set/datasets/preprocessed/` |
| 9–10 | Markdown + Code | **EDA** | Same as V1 — class balance, word count distributions |
| 11–12 | Markdown + Code | **Word Clouds** | Same as V1 — ham vs phishing word clouds |
| 13–14 | Markdown + Code | **Train-Test Split** | Same as V1 — TF-IDF with 15,000 features (upgraded from 10,000) |
| 15–16 | Markdown + Code | **Classical ML** | Same 9 models, same training, but with comparison chart generation |
| 17–18 | Markdown + Code | **🆕 Save ML Models** | Save all 9 ML models + TF-IDF vectorizer as `.joblib` files to `models/ml/` |
| 19–20 | Markdown + Code | **Deep Learning** | Same FNN + BiLSTM as V1 |
| 21–22 | Markdown + Code | **🆕 Save DL Models** | Save FNN and BiLSTM as `.h5` files + vocabulary JSON to `models/dl/` |
| 23–24 | Markdown + Code | **🆕 Transformer Config** | Define 7 transformer architectures, hyperparameter grid (3 LRs × 2 batch sizes), PyTorch Dataset class |
| 25 | Code | **🆕 Training Functions** | `train_one_config()` — trains one transformer with one hyperparameter config, includes mixed-precision (AMP), linear warmup, gradient clipping, early stopping |
| 26 | Code | **🆕 Full Transformer Loop** | Loop over all 7 models × 6 configs each = 42 training runs, track best config per model, evaluate on full test set, save model + tokenizer to `models/transformers/{name}/` |
| 27–28 | Markdown + Code | **🆕 Training Curves** | Plot training loss and validation F1 per epoch for all 7 transformers |
| 29–30 | Markdown + Code | **Results Table** | Grand comparison with all 18 models (9 ML + 2 DL + 7 Transformer) |
| 31–32 | Markdown + Code | **🆕 Paradigm Bar Chart** | Color-coded bar chart: ML (green), DL (blue), Transformers (red) with value labels |
| 33–34 | Markdown + Code | **🆕 Efficiency Frontier** | Scatter plot with log-scale latency axis, different markers per paradigm |
| 35–36 | Markdown + Code | **🆕 Radar Chart** | Multi-metric radar comparing best model from each paradigm (Accuracy, Precision, Recall, F1) |
| 37–38 | Markdown + Code | **McNemar's Test** | Same as V1, but now compares best ML vs best transformer (not just DistilBERT) |
| 39–40 | Markdown + Code | **Adversarial Test** | Same perturbation method, now tests best transformer + best ML model |
| 41–42 | Markdown + Code | **LIME** | Same LIME analysis, now uses the actual best transformer (not hardcoded DistilBERT) |
| 43–44 | Markdown + Code | **🆕 Automated Verdict** | Programmatically generates final verdict with paradigm averages, rankings, key findings, and recommendations; saves to `output/final_verdict.txt` and `output/all_results.json` |

---

## 🆚 V1 vs V2 Comparison

| Feature | V1 (32 cells) | V2 (45 cells) |
|---------|---------------|---------------|
| **Transformer models** | 1 (DistilBERT only) | 7 (DistilBERT, BERT, RoBERTa, ALBERT, ELECTRA, XLNet, DeBERTa) |
| **Max epochs** | 3 | 20 (with early stopping, patience=3) |
| **Hyperparameter tuning** | ❌ None (single config) | ✅ Grid search: 3 LRs × 2 batch sizes = 6 configs per model |
| **Training configs total** | 1 | 42 (7 models × 6 configs) |
| **Mixed precision (AMP)** | ❌ | ✅ Automatic on GPU |
| **Learning rate warmup** | ❌ | ✅ Linear warmup scheduling |
| **Gradient clipping** | ❌ | ✅ Max norm = 1.0 |
| **Model saving** | ❌ Nothing saved | ✅ All models saved (joblib, h5, HuggingFace format) |
| **Preprocessed data saving** | ❌ | ✅ CSVs saved to `preprocessed/` |
| **TF-IDF features** | 10,000 | 15,000 |
| **Radar chart** | ❌ | ✅ |
| **Efficiency frontier** | Basic scatter | ✅ Log-scale with paradigm markers |
| **Paradigm-colored charts** | ❌ | ✅ ML=green, DL=blue, Transformer=red |
| **Training curves** | ❌ | ✅ Loss + Val F1 per epoch for all transformers |
| **Automated verdict** | ❌ (markdown only) | ✅ Programmatic verdict with saved artifacts |
| **Memory management** | Basic | ✅ Aggressive `gc.collect()` + `torch.cuda.empty_cache()` |
| **Estimated runtime (GPU)** | ~30 min | ~3–6 hours |

---

## 🐍 `run_full_pipeline.py` — Standalone Script

This is a **single-file Python script** that runs the same pipeline as V2 without needing Jupyter. It contains 1,211 lines organized into the same 5 phases.

### Function Map

| Function | Lines | Phase | What It Does |
|----------|-------|-------|--------------|
| `run_preprocessing()` | 137–192 | Phase 1 | Load, clean, combine, and balance the dataset |
| `run_eda()` | 198–243 | Phase 1.5 | Generate EDA plots (class balance, word count, word clouds) |
| `run_classical_ml()` | 249–326 | Phase 2 | Train 9 ML models on TF-IDF features, save models, plot comparison |
| `run_deep_learning()` | 332–428 | Phase 3 | Train FNN + BiLSTM, save models |
| `EmailDataset` (class) | 435–463 | Phase 4 | PyTorch Dataset class for tokenizing emails |
| `evaluate_transformer()` | 466–492 | Phase 4 | Evaluate transformer on a DataLoader, return predictions + metrics |
| `train_one_config()` | 495–594 | Phase 4 | Train one transformer with one hyperparameter config (full training loop) |
| `run_transformers()` | 597–773 | Phase 4 | Loop over 7 models × 6 configs, find best, evaluate on test set |
| `run_final_analysis()` | 779–1145 | Phase 5 | All analysis: comparison table, charts, McNemar, adversarial, LIME, verdict |
| `main()` | 1151–1210 | Entry | Orchestrates all phases, prints system info, measures total time |

### Key Configuration Variables (Lines 77–123)

```python
BASE_DIR        = Path(__file__).parent     # Project root
DATA_DIR        = BASE_DIR / "Data_set" / "datasets"
MAX_EPOCHS      = 20
EARLY_STOP_PATIENCE = 3
LEARNING_RATES  = [2e-5, 3e-5, 5e-5]
BATCH_SIZES     = [16, 32]
MAX_SEQ_LEN     = 128
TRANSFORMER_TRAIN_SIZE = 2000              # Subset for transformer training
SEED            = 42
```

---

## 📊 What Gets Generated After Running

```
output/
├── full_comparison_table.csv    # 18 models × 7 metrics
├── final_verdict.txt            # Human-readable analysis
├── all_results.json             # Machine-readable results
└── plots/
    ├── eda_class_balance_wordcount.png
    ├── eda_wordclouds.png
    ├── ml_comparison.png
    ├── transformer_training_curves.png
    ├── grand_comparison_paradigm.png
    ├── efficiency_frontier.png
    └── radar_chart_paradigm.png

models/
├── ml/                          # 9 .joblib files + tfidf_vectorizer.joblib
├── dl/                          # fnn_model.h5, bilstm_model.h5, vocab.json
└── transformers/                # 7 directories with model weights + tokenizer + config
```

---

## 🔑 Key Techniques Used in the Code

| Technique | Where | Why |
|-----------|-------|-----|
| **TF-IDF** (Term Frequency–Inverse Document Frequency) | Phase 2 | Converts text to numerical feature vectors based on word importance |
| **Stratified Split** | Data prep | Ensures equal class proportions in train and test sets |
| **Early Stopping** | Phase 3–4 | Prevents overfitting by stopping when validation performance plateaus |
| **Mixed Precision (AMP)** | Phase 4 | Speeds up GPU training by using float16 where possible |
| **Linear Warmup** | Phase 4 | Gradually increases learning rate to prevent early training instability |
| **Gradient Clipping** | Phase 4 | Prevents exploding gradients during transformer fine-tuning |
| **McNemar's Test** | Phase 5 | Determines if the performance difference between two models is statistically significant |
| **Adversarial Perturbation** | Phase 5 | Tests robustness by injecting realistic typos (character swaps, l33t substitutions) |
| **LIME** (Local Interpretable Model-agnostic Explanations) | Phase 5 | Shows which words in an email most influenced the model's prediction |

---
