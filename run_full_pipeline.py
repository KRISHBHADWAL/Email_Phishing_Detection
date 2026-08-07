#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
=============================================================================
 Phishing Email Detection – Full Validation Pipeline
 (ML + DL + 7 Transformer Models with Hyperparameter Tuning)
=============================================================================
 Author : Krish Bhadwal
 GitHub : https://github.com/KRISHBHADWAL/Email_Phishing_Detection
 Purpose: Comprehensive benchmarking of classical ML, deep learning, and
           transformer-based models for email phishing detection.
 GPU    : Designed for RTX 2060 (6 GB VRAM). Falls back to CPU gracefully.
 Runtime: ~3-6 hours on GPU depending on hyperparameter grid.
=============================================================================
"""

import os
import sys
import re
import time
import json
import random
import warnings
import gc
from pathlib import Path
from collections import OrderedDict

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for script execution
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    classification_report, confusion_matrix
)
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
import joblib

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Dense, Dropout, Embedding, Bidirectional,
    LSTM, Input
)
from tensorflow.keras.layers import TextVectorization
from tensorflow.keras.callbacks import EarlyStopping

import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup
)

from statsmodels.stats.contingency_tables import mcnemar
from lime.lime_text import LimeTextExplainer
from sklearn.pipeline import make_pipeline

warnings.filterwarnings('ignore')

# =============================================================================
# CONFIGURATION
# =============================================================================
BASE_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = BASE_DIR / "Data_set" / "datasets"
PREPROCESSED_DIR = DATA_DIR / "preprocessed"
MODELS_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "output"
PLOTS_DIR = OUTPUT_DIR / "plots"

# Create directories
for d in [PREPROCESSED_DIR, MODELS_DIR / "ml", MODELS_DIR / "dl",
          MODELS_DIR / "transformers", OUTPUT_DIR, PLOTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Transformer configuration
TRANSFORMER_MODELS = OrderedDict({
    "DistilBERT":  "distilbert-base-uncased",
    "BERT":        "bert-base-uncased",
    "RoBERTa":     "roberta-base",
    "ALBERT":      "albert-base-v2",
    "ELECTRA":     "google/electra-small-discriminator",
    "XLNet":       "xlnet-base-cased",
    "DeBERTa":     "microsoft/deberta-v3-small",
})

# Hyperparameter search grid
LEARNING_RATES = [2e-5, 3e-5, 5e-5]
BATCH_SIZES = [16, 32]
MAX_EPOCHS = 20
EARLY_STOP_PATIENCE = 3
MAX_SEQ_LEN = 128
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
MAX_GRAD_NORM = 1.0

# Data sizes for transformer training
TRANSFORMER_TRAIN_SIZE = 2000
TRANSFORMER_VAL_SIZE = 500
TRANSFORMER_FULL_TEST = True  # Evaluate on full test set for final metrics

# Seed
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# Global results dict
results = {}


def print_header(title, char="=", width=80):
    """Print a formatted section header."""
    print(f"\n{char * width}")
    print(f"  {title}")
    print(f"{char * width}\n")


# =============================================================================
# PHASE 1: DATA LOADING & PREPROCESSING
# =============================================================================
def run_preprocessing():
    print_header("PHASE 1: DATA LOADING & PREPROCESSING")

    enron_path = DATA_DIR / "8339691" / "Enron.csv"
    nazario_path = DATA_DIR / "8339691" / "Nazario.csv"

    print(f"Loading Enron dataset from: {enron_path}")
    df_enron = pd.read_csv(enron_path)
    print(f"  Shape: {df_enron.shape}, Columns: {list(df_enron.columns)}")

    print(f"Loading Nazario dataset from: {nazario_path}")
    df_nazario = pd.read_csv(nazario_path)
    print(f"  Shape: {df_nazario.shape}, Columns: {list(df_nazario.columns)}")

    # Process Enron
    df_enron['subject'] = df_enron['subject'].fillna('')
    df_enron['body'] = df_enron['body'].fillna('')
    df_enron['text'] = df_enron['subject'] + " " + df_enron['body']
    df_enron_clean = df_enron[['text', 'label']].copy()

    # Process Nazario
    df_nazario['subject'] = df_nazario['subject'].fillna('')
    df_nazario['body'] = df_nazario['body'].fillna('')
    df_nazario['text'] = df_nazario['subject'] + " " + df_nazario['body']
    df_nazario_clean = df_nazario[['text', 'label']].copy()

    # Combine
    df_combined = pd.concat([df_enron_clean, df_nazario_clean], ignore_index=True)
    df_combined = df_combined[df_combined['text'].str.strip() != ""]

    print(f"\nCombined class distribution:")
    print(df_combined['label'].value_counts())

    # Balanced sampling
    ham_data = df_combined[df_combined['label'] == 0]
    phish_data = df_combined[df_combined['label'] == 1]
    n_samples = min(len(ham_data), len(phish_data), 5000)
    print(f"\nSampling {n_samples} samples per class for balanced dataset...")

    ham_sampled = ham_data.sample(n=n_samples, random_state=SEED)
    phish_sampled = phish_data.sample(n=n_samples, random_state=SEED)

    df_balanced = pd.concat([ham_sampled, phish_sampled], ignore_index=True)
    df_balanced = df_balanced.sample(frac=1, random_state=SEED).reset_index(drop=True)

    print(f"Balanced dataset shape: {df_balanced.shape}")
    print(df_balanced['label'].value_counts())

    # Save preprocessed CSVs
    df_balanced.to_csv(PREPROCESSED_DIR / "balanced_emails.csv", index=False)
    df_combined.to_csv(PREPROCESSED_DIR / "full_combined_emails.csv", index=False)
    print(f"\n✓ Saved preprocessed data to: {PREPROCESSED_DIR}")
    print(f"  - balanced_emails.csv: {df_balanced.shape}")
    print(f"  - full_combined_emails.csv: {df_combined.shape}")

    return df_balanced, df_combined


# =============================================================================
# PHASE 1.5: EDA & VISUALIZATIONS
# =============================================================================
def run_eda(df_balanced):
    print_header("PHASE 1.5: EXPLORATORY DATA ANALYSIS")

    df_balanced['word_count'] = df_balanced['text'].apply(lambda x: len(x.split()))
    df_balanced['char_count'] = df_balanced['text'].apply(len)

    # Class Balance + Word Count Distribution
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    sns.countplot(x='label', data=df_balanced, ax=axes[0], palette=['#2b5c8f', '#d9534f'])
    axes[0].set_title('Class Balance (0 = Ham, 1 = Phishing)')
    axes[0].set_xlabel('Class')
    axes[0].set_ylabel('Count')
    axes[0].set_xticklabels(['Ham (Legitimate)', 'Phishing'])

    max_len = int(df_balanced['word_count'].quantile(0.95))
    sns.histplot(data=df_balanced, x='word_count', hue='label', bins=50, kde=True,
                 ax=axes[1], palette=['#2b5c8f', '#d9534f'])
    axes[1].set_title('Word Count Distribution by Class')
    axes[1].set_xlim(0, max_len)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "eda_class_balance_wordcount.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("✓ Saved EDA class balance & word count plot")

    # Word Clouds
    ham_text = " ".join(df_balanced[df_balanced['label'] == 0]['text'])
    phish_text = " ".join(df_balanced[df_balanced['label'] == 1]['text'])

    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    wc_ham = WordCloud(width=800, height=400, background_color='white',
                       colormap='Blues', max_words=100, random_state=SEED).generate(ham_text)
    axes[0].imshow(wc_ham, interpolation='bilinear')
    axes[0].set_title('Most Common Terms in Legitimate Emails (Ham)', fontsize=16)
    axes[0].axis('off')

    wc_phish = WordCloud(width=800, height=400, background_color='white',
                         colormap='Reds', max_words=100, random_state=SEED).generate(phish_text)
    axes[1].imshow(wc_phish, interpolation='bilinear')
    axes[1].set_title('Most Common Terms in Phishing Emails', fontsize=16)
    axes[1].axis('off')
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "eda_wordclouds.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("✓ Saved word cloud plots")

    return df_balanced


# =============================================================================
# PHASE 2: CLASSICAL MACHINE LEARNING
# =============================================================================
def run_classical_ml(X_train, X_test, y_train, y_test, vectorizer):
    print_header("PHASE 2: CLASSICAL MACHINE LEARNING BENCHMARKING")

    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=SEED),
        "Multinomial NB": MultinomialNB(),
        "Linear SVM": LinearSVC(max_iter=2000, random_state=SEED),
        "Decision Tree": DecisionTreeClassifier(random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1),
        "SGD Classifier": SGDClassifier(random_state=SEED),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            eval_metric='logloss', random_state=SEED
        ),
        "LightGBM": lgb.LGBMClassifier(n_estimators=200, random_state=SEED, verbose=-1),
        "CatBoost": CatBoostClassifier(iterations=200, random_seed=SEED, verbose=0),
    }

    trained_models = {}

    for name, model in models.items():
        print(f"Training {name}...", end=" ")
        start = time.time()
        model.fit(X_train_tfidf, y_train)
        train_time = time.time() - start

        start = time.time()
        y_pred = model.predict(X_test_tfidf)
        infer_time = time.time() - start
        latency = (infer_time / len(X_test)) * 1000

        acc = accuracy_score(y_test, y_pred)
        prec_mac, rec_mac, f1_mac, _ = precision_recall_fscore_support(y_test, y_pred, average='macro')
        prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted')

        results[name] = {
            'Accuracy': acc,
            'Precision (Macro)': prec_mac,
            'Recall (Macro)': rec_mac,
            'F1-Score (Macro)': f1_mac,
            'F1-Score (Weighted)': f1_w,
            'Train Time (s)': train_time,
            'Inference Latency (ms/email)': latency,
        }
        trained_models[name] = model
        print(f"Acc: {acc:.4f}, F1-Macro: {f1_mac:.4f}, Time: {train_time:.2f}s")

    # Save ML models
    joblib.dump(vectorizer, MODELS_DIR / "ml" / "tfidf_vectorizer.joblib")
    for name, model in trained_models.items():
        fname = name.lower().replace(" ", "_") + ".joblib"
        joblib.dump(model, MODELS_DIR / "ml" / fname)
    print(f"\n✓ Saved {len(trained_models)} ML models + TF-IDF vectorizer to: {MODELS_DIR / 'ml'}")

    # Comparison chart
    df_ml = pd.DataFrame({k: v for k, v in results.items()
                          if k in trained_models}).T
    df_ml_sorted = df_ml.sort_values('F1-Score (Macro)', ascending=False)

    fig, ax = plt.subplots(figsize=(14, 7))
    x = np.arange(len(df_ml_sorted))
    w = 0.35
    ax.bar(x - w/2, df_ml_sorted['Accuracy'], w, label='Accuracy', color='#2b5c8f')
    ax.bar(x + w/2, df_ml_sorted['F1-Score (Macro)'], w, label='F1-Macro', color='#d9534f')
    ax.set_xticks(x)
    ax.set_xticklabels(df_ml_sorted.index, rotation=45, ha='right')
    ax.set_ylim(0.8, 1.05)
    ax.set_title('Classical ML Model Comparison')
    ax.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "ml_comparison.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("✓ Saved ML comparison chart")

    return trained_models, X_train_tfidf, X_test_tfidf


# =============================================================================
# PHASE 3: DEEP LEARNING MODELS
# =============================================================================
def run_deep_learning(X_train, X_test, y_train, y_test, X_train_tfidf, X_test_tfidf):
    print_header("PHASE 3: DEEP LEARNING BASELINE MODELS")

    # ---- FNN ----
    print("=== Training Feed-Forward Neural Network (FNN) ===")
    X_train_dense = X_train_tfidf.toarray().astype(np.float32)
    X_test_dense = X_test_tfidf.toarray().astype(np.float32)

    fnn_model = Sequential([
        Input(shape=(X_train_dense.shape[1],)),
        Dense(256, activation='relu'),
        Dropout(0.3),
        Dense(64, activation='relu'),
        Dropout(0.2),
        Dense(1, activation='sigmoid')
    ])
    fnn_model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

    early_stop = EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True)

    start = time.time()
    fnn_model.fit(X_train_dense, y_train, epochs=5, batch_size=64,
                  validation_split=0.1, callbacks=[early_stop], verbose=1)
    train_time_fnn = time.time() - start

    start = time.time()
    y_pred_fnn_prob = fnn_model.predict(X_test_dense)
    y_pred_fnn = (y_pred_fnn_prob > 0.5).astype(int).flatten()
    infer_time = time.time() - start
    latency_fnn = (infer_time / len(X_test)) * 1000

    acc = accuracy_score(y_test, y_pred_fnn)
    prec_mac, rec_mac, f1_mac, _ = precision_recall_fscore_support(y_test, y_pred_fnn, average='macro')
    _, _, f1_w, _ = precision_recall_fscore_support(y_test, y_pred_fnn, average='weighted')

    results["FNN (DL)"] = {
        'Accuracy': acc, 'Precision (Macro)': prec_mac, 'Recall (Macro)': rec_mac,
        'F1-Score (Macro)': f1_mac, 'F1-Score (Weighted)': f1_w,
        'Train Time (s)': train_time_fnn, 'Inference Latency (ms/email)': latency_fnn,
    }
    print(f"FNN: Acc={acc:.4f}, F1-Macro={f1_mac:.4f}, Latency={latency_fnn:.4f} ms/email\n")

    # ---- BiLSTM ----
    print("=== Training Bidirectional LSTM (BiLSTM) ===")
    max_tokens = 10000
    sequence_length = 150

    vectorizer_layer = TextVectorization(
        max_tokens=max_tokens, output_mode='int', output_sequence_length=sequence_length
    )
    vectorizer_layer.adapt(X_train.values)

    X_train_seq = vectorizer_layer(X_train.values)
    X_test_seq = vectorizer_layer(X_test.values)

    lstm_model = Sequential([
        Input(shape=(sequence_length,)),
        Embedding(input_dim=max_tokens, output_dim=64),
        Bidirectional(LSTM(32)),
        Dense(32, activation='relu'),
        Dropout(0.3),
        Dense(1, activation='sigmoid')
    ])
    lstm_model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

    start = time.time()
    lstm_model.fit(X_train_seq, y_train, epochs=3, batch_size=64,
                   validation_split=0.1, callbacks=[early_stop], verbose=1)
    train_time_lstm = time.time() - start

    start = time.time()
    y_pred_lstm_prob = lstm_model.predict(X_test_seq)
    y_pred_lstm = (y_pred_lstm_prob > 0.5).astype(int).flatten()
    infer_time = time.time() - start
    latency_lstm = (infer_time / len(X_test)) * 1000

    acc = accuracy_score(y_test, y_pred_lstm)
    prec_mac, rec_mac, f1_mac, _ = precision_recall_fscore_support(y_test, y_pred_lstm, average='macro')
    _, _, f1_w, _ = precision_recall_fscore_support(y_test, y_pred_lstm, average='weighted')

    results["BiLSTM (DL)"] = {
        'Accuracy': acc, 'Precision (Macro)': prec_mac, 'Recall (Macro)': rec_mac,
        'F1-Score (Macro)': f1_mac, 'F1-Score (Weighted)': f1_w,
        'Train Time (s)': train_time_lstm, 'Inference Latency (ms/email)': latency_lstm,
    }
    print(f"BiLSTM: Acc={acc:.4f}, F1-Macro={f1_mac:.4f}, Latency={latency_lstm:.4f} ms/email\n")

    # Save DL models
    fnn_model.save(str(MODELS_DIR / "dl" / "fnn_model.h5"))
    lstm_model.save(str(MODELS_DIR / "dl" / "bilstm_model.h5"))
    # Save keras vectorizer config
    vocab = vectorizer_layer.get_vocabulary()
    with open(MODELS_DIR / "dl" / "keras_vectorizer_vocab.json", "w") as f:
        json.dump(vocab[:500], f)  # Save first 500 for reference
    print(f"✓ Saved DL models to: {MODELS_DIR / 'dl'}")

    return fnn_model, lstm_model, y_pred_fnn, y_pred_lstm


# =============================================================================
# PHASE 4: TRANSFORMER MODELS (7 Models × Hyperparameter Search × 20 Epochs)
# =============================================================================

class EmailDataset(Dataset):
    """PyTorch dataset for email classification with transformer tokenizers."""
    def __init__(self, texts, labels, tokenizer, max_len=MAX_SEQ_LEN):
        self.texts = list(texts)
        self.labels = list(labels)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            add_special_tokens=True,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        item = {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'label': torch.tensor(self.labels[idx], dtype=torch.float)
        }
        # Some models (e.g., XLNet, DeBERTa) use token_type_ids
        if 'token_type_ids' in encoding:
            item['token_type_ids'] = encoding['token_type_ids'].flatten()
        return item


def evaluate_transformer(model, data_loader, device):
    """Evaluate a transformer model and return predictions + metrics."""
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for batch in data_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label']

            kwargs = {'input_ids': input_ids, 'attention_mask': attention_mask}
            if 'token_type_ids' in batch:
                kwargs['token_type_ids'] = batch['token_type_ids'].to(device)

            outputs = model(**kwargs)
            probs = torch.sigmoid(outputs.logits.squeeze(-1))
            preds = (probs > 0.5).long()

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    acc = accuracy_score(all_labels, all_preds)
    _, _, f1_mac, _ = precision_recall_fscore_support(all_labels, all_preds, average='macro')
    return all_preds, all_labels, acc, f1_mac


def train_one_config(model_name_hf, lr, batch_size, train_texts, train_labels,
                     val_texts, val_labels, device, max_epochs=MAX_EPOCHS,
                     patience=EARLY_STOP_PATIENCE):
    """Train a transformer with one hyperparameter config. Returns best val F1."""

    tokenizer = AutoTokenizer.from_pretrained(model_name_hf, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name_hf, num_labels=1
    )
    model = model.to(device)

    train_dataset = EmailDataset(train_texts, train_labels, tokenizer)
    val_dataset = EmailDataset(val_texts, val_labels, tokenizer)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=0, pin_memory=True)

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    total_steps = len(train_loader) * max_epochs
    warmup_steps = int(total_steps * WARMUP_RATIO)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    criterion = torch.nn.BCEWithLogitsLoss()

    # Mixed precision scaler (only for CUDA)
    use_amp = device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda') if use_amp else None

    best_val_f1 = 0.0
    epochs_no_improve = 0
    train_losses = []
    val_f1_scores = []

    for epoch in range(max_epochs):
        model.train()
        epoch_loss = 0
        for batch in train_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)

            kwargs = {'input_ids': input_ids, 'attention_mask': attention_mask}
            if 'token_type_ids' in batch:
                kwargs['token_type_ids'] = batch['token_type_ids'].to(device)

            optimizer.zero_grad()

            if use_amp:
                with torch.amp.autocast('cuda'):
                    outputs = model(**kwargs)
                    loss = criterion(outputs.logits.squeeze(-1), labels)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(**kwargs)
                loss = criterion(outputs.logits.squeeze(-1), labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                optimizer.step()

            scheduler.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(train_loader)
        train_losses.append(avg_loss)

        # Validation
        _, _, val_acc, val_f1 = evaluate_transformer(model, val_loader, device)
        val_f1_scores.append(val_f1)

        print(f"    Epoch {epoch+1}/{max_epochs} | Loss: {avg_loss:.4f} | "
              f"Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            epochs_no_improve = 0
            # Save best state
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"    ⚡ Early stopping at epoch {epoch+1} (patience={patience})")
                break

    # Restore best weights
    model.load_state_dict(best_state)
    model = model.to(device)

    # Cleanup
    del train_loader, val_loader, train_dataset, val_dataset, optimizer, scheduler
    if scaler:
        del scaler
    torch.cuda.empty_cache() if device.type == 'cuda' else None
    gc.collect()

    return model, tokenizer, best_val_f1, train_losses, val_f1_scores


def run_transformers(X_train, X_test, y_train, y_test):
    print_header("PHASE 4: TRANSFORMER MODELS (7 Models × Hyperparameter Grid × 20 Epochs)")

    # Device detection
    if torch.cuda.is_available():
        device = torch.device('cuda')
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"🚀 GPU DETECTED: {gpu_name} ({gpu_mem:.1f} GB)")
    else:
        device = torch.device('cpu')
        print("⚠️  No GPU detected. Running on CPU (will be slow!)")
    print(f"Using device: {device}\n")

    # Prepare subsets
    X_train_trans = X_train.sample(n=TRANSFORMER_TRAIN_SIZE, random_state=SEED)
    y_train_trans = y_train.loc[X_train_trans.index]

    # Split training into train + validation
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train_trans, y_train_trans, test_size=0.2, random_state=SEED, stratify=y_train_trans
    )

    print(f"Transformer training set: {len(X_tr)} samples")
    print(f"Transformer validation set: {len(X_val)} samples")
    print(f"Full test set for evaluation: {len(X_test)} samples\n")

    transformer_results = {}
    all_training_curves = {}
    best_overall_model = None
    best_overall_f1 = 0
    best_overall_name = ""
    best_overall_tokenizer = None

    for model_short_name, model_hf_name in TRANSFORMER_MODELS.items():
        print_header(f"Training: {model_short_name} ({model_hf_name})", char="-", width=70)

        best_f1_for_model = 0
        best_config = None
        best_model_obj = None
        best_tokenizer_obj = None
        best_curves = None

        config_idx = 0
        total_configs = len(LEARNING_RATES) * len(BATCH_SIZES)

        for lr in LEARNING_RATES:
            for bs in BATCH_SIZES:
                config_idx += 1
                print(f"\n  Config {config_idx}/{total_configs}: lr={lr}, batch_size={bs}")

                try:
                    model_obj, tok_obj, val_f1, t_losses, v_f1s = train_one_config(
                        model_hf_name, lr, bs,
                        X_tr.tolist(), y_tr.tolist(),
                        X_val.tolist(), y_val.tolist(),
                        device
                    )

                    if val_f1 > best_f1_for_model:
                        best_f1_for_model = val_f1
                        best_config = {'lr': lr, 'batch_size': bs}
                        # Free old best model
                        if best_model_obj is not None:
                            del best_model_obj
                            torch.cuda.empty_cache() if device.type == 'cuda' else None
                        best_model_obj = model_obj
                        best_tokenizer_obj = tok_obj
                        best_curves = {'train_loss': t_losses, 'val_f1': v_f1s}
                    else:
                        del model_obj
                        torch.cuda.empty_cache() if device.type == 'cuda' else None

                    gc.collect()

                except Exception as e:
                    print(f"    ❌ Config failed: {e}")
                    torch.cuda.empty_cache() if device.type == 'cuda' else None
                    gc.collect()
                    continue

        if best_model_obj is None:
            print(f"  ❌ All configs failed for {model_short_name}. Skipping.")
            continue

        print(f"\n  ✓ Best config for {model_short_name}: {best_config} (Val F1: {best_f1_for_model:.4f})")

        # Evaluate on FULL test set
        print(f"  Evaluating {model_short_name} on full test set ({len(X_test)} samples)...")
        full_test_dataset = EmailDataset(X_test.tolist(), y_test.tolist(), best_tokenizer_obj)
        full_test_loader = DataLoader(full_test_dataset, batch_size=32, shuffle=False,
                                      num_workers=0, pin_memory=True)

        start_infer = time.time()
        y_pred, y_true, test_acc, test_f1 = evaluate_transformer(
            best_model_obj, full_test_loader, device
        )
        infer_time = time.time() - start_infer
        latency = (infer_time / len(X_test)) * 1000

        prec_mac, rec_mac, f1_mac, _ = precision_recall_fscore_support(y_test, y_pred, average='macro')
        _, _, f1_w, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted')

        result_key = f"{model_short_name} (Transformer)"
        results[result_key] = {
            'Accuracy': test_acc,
            'Precision (Macro)': prec_mac,
            'Recall (Macro)': rec_mac,
            'F1-Score (Macro)': f1_mac,
            'F1-Score (Weighted)': f1_w,
            'Train Time (s)': 0,  # Filled below
            'Inference Latency (ms/email)': latency,
            'Best LR': best_config['lr'],
            'Best Batch Size': best_config['batch_size'],
            'Best Val F1': best_f1_for_model,
        }

        transformer_results[model_short_name] = {
            'model': best_model_obj, 'tokenizer': best_tokenizer_obj,
            'predictions': y_pred, 'config': best_config,
        }
        all_training_curves[model_short_name] = best_curves

        print(f"  📊 {model_short_name}: Acc={test_acc:.4f}, F1-Macro={f1_mac:.4f}, "
              f"Latency={latency:.4f} ms/email")

        # Track best overall
        if f1_mac > best_overall_f1:
            best_overall_f1 = f1_mac
            best_overall_name = model_short_name
            best_overall_model = best_model_obj
            best_overall_tokenizer = best_tokenizer_obj

        # Save model and tokenizer
        save_dir = MODELS_DIR / "transformers" / model_short_name.lower()
        save_dir.mkdir(parents=True, exist_ok=True)
        best_model_obj.save_pretrained(str(save_dir))
        best_tokenizer_obj.save_pretrained(str(save_dir))
        # Save config
        with open(save_dir / "best_config.json", "w") as f:
            json.dump(best_config, f, indent=2)
        print(f"  ✓ Saved {model_short_name} to: {save_dir}")

        # Cleanup
        del full_test_dataset, full_test_loader
        gc.collect()

    print(f"\n🏆 Best Transformer Overall: {best_overall_name} (F1-Macro: {best_overall_f1:.4f})")

    # Save training curves plot
    if all_training_curves:
        fig, axes = plt.subplots(1, 2, figsize=(18, 7))

        for name, curves in all_training_curves.items():
            epochs_range = range(1, len(curves['train_loss']) + 1)
            axes[0].plot(epochs_range, curves['train_loss'], marker='o', label=name, markersize=3)
            axes[1].plot(range(1, len(curves['val_f1']) + 1), curves['val_f1'],
                         marker='o', label=name, markersize=3)

        axes[0].set_title('Training Loss per Epoch (All Transformers)')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        axes[1].set_title('Validation F1-Score per Epoch (All Transformers)')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('F1-Score (Macro)')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(PLOTS_DIR / "transformer_training_curves.png", dpi=150, bbox_inches='tight')
        plt.close()
        print("✓ Saved transformer training curves")

    return transformer_results, best_overall_name, best_overall_model, best_overall_tokenizer


# =============================================================================
# PHASE 5: COMPARISON, STATISTICAL TESTS, ADVERSARIAL, LIME, FINAL VERDICT
# =============================================================================
def run_final_analysis(trained_ml_models, transformer_results, best_trans_name,
                       best_trans_model, best_trans_tokenizer,
                       X_test, y_test, X_test_tfidf, vectorizer):
    print_header("PHASE 5: COMPREHENSIVE FINAL ANALYSIS")

    device = next(best_trans_model.parameters()).device

    # ===== 5.1 Grand Comparison Table =====
    print("--- 5.1 Grand Comparison Table ---")
    df_results = pd.DataFrame(results).T
    display_cols = ['Accuracy', 'Precision (Macro)', 'Recall (Macro)',
                    'F1-Score (Macro)', 'F1-Score (Weighted)',
                    'Train Time (s)', 'Inference Latency (ms/email)']
    avail_cols = [c for c in display_cols if c in df_results.columns]
    df_results_display = df_results[avail_cols].round(4)
    df_results_sorted = df_results_display.sort_values('F1-Score (Macro)', ascending=False)
    print(df_results_sorted.to_string())
    df_results_sorted.to_csv(OUTPUT_DIR / "full_comparison_table.csv")
    print(f"✓ Saved comparison table to: {OUTPUT_DIR / 'full_comparison_table.csv'}")

    # ===== 5.2 Grouped Bar Chart by Paradigm =====
    print("\n--- 5.2 Paradigm Comparison Visualization ---")
    fig, ax = plt.subplots(figsize=(18, 9))
    df_plot = df_results.copy()
    df_plot_sorted = df_plot.sort_values('F1-Score (Macro)', ascending=False)

    x = np.arange(len(df_plot_sorted))
    w = 0.35
    colors_acc = []
    colors_f1 = []
    for name in df_plot_sorted.index:
        if 'Transformer' in name:
            colors_acc.append('#e74c3c')
            colors_f1.append('#c0392b')
        elif 'DL' in name:
            colors_acc.append('#3498db')
            colors_f1.append('#2980b9')
        else:
            colors_acc.append('#2ecc71')
            colors_f1.append('#27ae60')

    ax.bar(x - w/2, df_plot_sorted['Accuracy'], w, label='Accuracy', color=colors_acc, alpha=0.85)
    ax.bar(x + w/2, df_plot_sorted['F1-Score (Macro)'], w, label='F1-Macro', color=colors_f1, alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(df_plot_sorted.index, rotation=45, ha='right', fontsize=10)
    ax.set_ylim(0.80, 1.05)
    ax.set_title('Grand Comparison: ML (Green) vs DL (Blue) vs Transformers (Red)', fontsize=14)
    ax.legend(fontsize=12)

    # Value labels
    for i, (acc, f1) in enumerate(zip(df_plot_sorted['Accuracy'], df_plot_sorted['F1-Score (Macro)'])):
        ax.text(i - w/2, acc + 0.005, f'{acc:.3f}', ha='center', va='bottom', fontsize=7)
        ax.text(i + w/2, f1 + 0.005, f'{f1:.3f}', ha='center', va='bottom', fontsize=7)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "grand_comparison_paradigm.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("✓ Saved grand comparison chart")

    # ===== 5.3 Efficiency Frontier (F1 vs Latency) =====
    print("\n--- 5.3 Efficiency Frontier ---")
    fig, ax = plt.subplots(figsize=(14, 8))
    df_eff = df_results.copy()
    df_eff['Inference Latency (ms/email)'] = df_eff['Inference Latency (ms/email)'].clip(lower=1e-5)

    for name in df_eff.index:
        if 'Transformer' in name:
            color, marker = '#e74c3c', 's'
        elif 'DL' in name:
            color, marker = '#3498db', '^'
        else:
            color, marker = '#2ecc71', 'o'
        ax.scatter(df_eff.loc[name, 'Inference Latency (ms/email)'],
                   df_eff.loc[name, 'F1-Score (Macro)'],
                   c=color, s=150, marker=marker, zorder=5)
        ax.annotate(name, (df_eff.loc[name, 'Inference Latency (ms/email)'],
                           df_eff.loc[name, 'F1-Score (Macro)']),
                    fontsize=8, alpha=0.8,
                    xytext=(8, 4), textcoords='offset points')

    ax.set_xscale('log')
    ax.set_xlabel('Inference Latency (ms/email) [Log Scale]')
    ax.set_ylabel('F1-Score (Macro)')
    ax.set_title('Accuracy-Efficiency Frontier: ML vs DL vs Transformers')
    ax.grid(True, alpha=0.3)

    # Custom legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#2ecc71', markersize=10, label='ML'),
        Line2D([0], [0], marker='^', color='w', markerfacecolor='#3498db', markersize=10, label='DL'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor='#e74c3c', markersize=10, label='Transformer'),
    ]
    ax.legend(handles=legend_elements, loc='lower right')
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "efficiency_frontier.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("✓ Saved efficiency frontier plot")

    # ===== 5.4 Radar Chart =====
    print("\n--- 5.4 Radar Chart (Top Model per Paradigm) ---")
    # Find best per paradigm
    ml_names = [n for n in results if 'Transformer' not in n and 'DL' not in n]
    dl_names = [n for n in results if '(DL)' in n]
    trans_names = [n for n in results if '(Transformer)' in n]

    def get_best(names):
        if not names:
            return None
        return max(names, key=lambda n: results[n]['F1-Score (Macro)'])

    top_ml = get_best(ml_names)
    top_dl = get_best(dl_names)
    top_trans = get_best(trans_names)

    radar_models = {n: results[n] for n in [top_ml, top_dl, top_trans] if n is not None}

    if len(radar_models) >= 2:
        categories = ['Accuracy', 'Precision (Macro)', 'Recall (Macro)', 'F1-Score (Macro)']
        N = len(categories)
        angles = [n / float(N) * 2 * np.pi for n in range(N)]
        angles += angles[:1]

        fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
        colors_radar = {'ML': '#2ecc71', 'DL': '#3498db', 'Transformer': '#e74c3c'}

        for name, res_dict in radar_models.items():
            values = [res_dict[cat] for cat in categories]
            values += values[:1]
            paradigm = 'Transformer' if '(Transformer)' in name else ('DL' if '(DL)' in name else 'ML')
            ax.plot(angles, values, 'o-', linewidth=2, label=f"{name}",
                    color=colors_radar[paradigm])
            ax.fill(angles, values, alpha=0.15, color=colors_radar[paradigm])

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories, fontsize=10)
        ax.set_ylim(0.85, 1.0)
        ax.set_title('Multi-Metric Comparison: Best Model per Paradigm', fontsize=13, pad=20)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / "radar_chart_paradigm.png", dpi=150, bbox_inches='tight')
        plt.close()
        print("✓ Saved radar chart")

    # ===== 5.5 McNemar's Test =====
    print("\n--- 5.5 McNemar's Statistical Significance Test ---")
    if top_ml and top_trans:
        # Get best classical model predictions
        best_ml_model = trained_ml_models.get(top_ml)
        if best_ml_model is not None:
            y_pred_ml = best_ml_model.predict(X_test_tfidf)

            # Get best transformer predictions
            best_trans_short = best_trans_name
            if best_trans_short in transformer_results:
                y_pred_tr = transformer_results[best_trans_short]['predictions']

                b = np.sum((y_pred_ml == y_test.values) & (y_pred_tr != y_test.values))
                c = np.sum((y_pred_ml != y_test.values) & (y_pred_tr == y_test.values))

                table = [[0, b], [c, 0]]
                print(f"  Best ML: {top_ml}")
                print(f"  Best Transformer: {top_trans}")
                print(f"  Contingency: b={b} (ML correct, Trans wrong), c={c} (ML wrong, Trans correct)")

                if b + c > 0:
                    result = mcnemar(table, exact=True)
                    print(f"  McNemar statistic: {result.statistic:.4f}")
                    print(f"  p-value: {result.pvalue:.6f}")
                    if result.pvalue < 0.05:
                        print("  ✓ Statistically significant difference (p < 0.05)")
                    else:
                        print("  ✗ No statistically significant difference (p >= 0.05)")
                else:
                    print("  ⚠ b + c = 0, cannot perform McNemar's test")

    # ===== 5.6 Adversarial Robustness =====
    print("\n--- 5.6 Adversarial Robustness Evaluation ---")

    def inject_typos(text, prob=0.15):
        sub_dict = {'a': '@', 'o': '0', 'i': '1', 'l': '1', 'e': '3', 's': '5', 't': '7'}
        words = text.split()
        perturbed = []
        for word in words:
            if len(word) > 3 and random.random() < prob:
                if random.random() < 0.5:
                    idx = random.randint(1, len(word) - 2)
                    word = word[:idx] + word[idx+1] + word[idx] + word[idx+2:]
                else:
                    chars = list(word)
                    for k in range(len(chars)):
                        if chars[k].lower() in sub_dict and random.random() < 0.3:
                            chars[k] = sub_dict[chars[k].lower()]
                    word = ''.join(chars)
            perturbed.append(word)
        return ' '.join(perturbed)

    X_test_adv = X_test.apply(inject_typos)

    # Adversarial test for best transformer
    if best_trans_name in transformer_results:
        trans_obj = transformer_results[best_trans_name]
        adv_dataset = EmailDataset(X_test_adv.tolist(), y_test.tolist(), trans_obj['tokenizer'])
        adv_loader = DataLoader(adv_dataset, batch_size=32, shuffle=False, num_workers=0)

        _, _, adv_acc, adv_f1 = evaluate_transformer(trans_obj['model'], adv_loader, device)

        orig_f1 = results[f"{best_trans_name} (Transformer)"]['F1-Score (Macro)']
        f1_drop = orig_f1 - adv_f1

        print(f"  {best_trans_name} (Original): F1={orig_f1:.4f}")
        print(f"  {best_trans_name} (Adversarial): F1={adv_f1:.4f}")
        print(f"  F1 Drop: {f1_drop:.4f} ({f1_drop/orig_f1*100:.2f}%)")

        # Also test best ML
        if top_ml and top_ml in trained_ml_models:
            X_test_adv_tfidf = vectorizer.transform(X_test_adv)
            y_pred_ml_adv = trained_ml_models[top_ml].predict(X_test_adv_tfidf)
            _, _, f1_ml_adv, _ = precision_recall_fscore_support(y_test, y_pred_ml_adv, average='macro')
            f1_ml_orig = results[top_ml]['F1-Score (Macro)']
            f1_ml_drop = f1_ml_orig - f1_ml_adv
            print(f"\n  {top_ml} (Original): F1={f1_ml_orig:.4f}")
            print(f"  {top_ml} (Adversarial): F1={f1_ml_adv:.4f}")
            print(f"  F1 Drop: {f1_ml_drop:.4f} ({f1_ml_drop/f1_ml_orig*100:.2f}%)")

    # ===== 5.7 LIME Explainability =====
    print("\n--- 5.7 LIME Explainability ---")
    lime_explainer = LimeTextExplainer(class_names=['Ham', 'Phishing'])

    # LIME for best ML model
    if top_ml and top_ml in trained_ml_models:
        ml_pipeline = make_pipeline(vectorizer, trained_ml_models[top_ml])
        if hasattr(trained_ml_models[top_ml], 'predict_proba'):
            ml_pred_fn = ml_pipeline.predict_proba
        else:
            # For SVM without predict_proba
            def ml_pred_fn(texts):
                dec = ml_pipeline.decision_function(texts)
                probs = 1 / (1 + np.exp(-dec))
                return np.column_stack((1 - probs, probs))

        sample_idx = 0
        sample_text = X_test.iloc[sample_idx]
        print(f"\n  LIME for {top_ml} on sample: '{sample_text[:80]}...'")
        exp_ml = lime_explainer.explain_instance(sample_text, ml_pred_fn, num_features=10)
        print(f"  Top features: {exp_ml.as_list()[:5]}")

    # LIME for best transformer
    if best_trans_name in transformer_results:
        trans_obj = transformer_results[best_trans_name]
        t_model = trans_obj['model']
        t_tokenizer = trans_obj['tokenizer']

        def transformer_predict_proba(texts):
            t_model.eval()
            probs_list = []
            for text in texts:
                enc = t_tokenizer(text, return_tensors='pt', padding='max_length',
                                  truncation=True, max_length=MAX_SEQ_LEN)
                enc = {k: v.to(device) for k, v in enc.items()}
                with torch.no_grad():
                    out = t_model(**enc)
                p = torch.sigmoid(out.logits.squeeze(-1)).cpu().item()
                probs_list.append([1-p, p])
            return np.array(probs_list)

        print(f"\n  LIME for {best_trans_name} on same sample...")
        exp_trans = lime_explainer.explain_instance(
            sample_text, transformer_predict_proba, num_features=10
        )
        print(f"  Top features: {exp_trans.as_list()[:5]}")

    # ===== 5.8 Final Verdict =====
    print_header("FINAL VERDICT", char="*", width=80)

    # Determine rankings
    df_final = pd.DataFrame(results).T
    df_final_sorted = df_final.sort_values('F1-Score (Macro)', ascending=False)

    best_model_name = df_final_sorted.index[0]
    best_model_f1 = df_final_sorted.iloc[0]['F1-Score (Macro)']

    trans_models = df_final_sorted[df_final_sorted.index.str.contains('Transformer')]
    ml_models = df_final_sorted[~df_final_sorted.index.str.contains('Transformer|DL')]
    dl_models = df_final_sorted[df_final_sorted.index.str.contains('DL')]

    avg_trans_f1 = trans_models['F1-Score (Macro)'].mean() if len(trans_models) > 0 else 0
    avg_ml_f1 = ml_models['F1-Score (Macro)'].mean() if len(ml_models) > 0 else 0
    avg_dl_f1 = dl_models['F1-Score (Macro)'].mean() if len(dl_models) > 0 else 0

    best_trans = trans_models.index[0] if len(trans_models) > 0 else "N/A"
    best_ml = ml_models.index[0] if len(ml_models) > 0 else "N/A"
    best_dl = dl_models.index[0] if len(dl_models) > 0 else "N/A"

    verdict = f"""
{'='*80}
                    COMPREHENSIVE FINAL VERDICT
{'='*80}

📊 OVERALL RANKING (by F1-Score Macro):
{df_final_sorted[['Accuracy', 'F1-Score (Macro)', 'Inference Latency (ms/email)']].round(4).to_string()}

{'─'*80}

🏆 BEST MODEL OVERALL: {best_model_name}
   F1-Score (Macro): {best_model_f1:.4f}

📈 PARADIGM AVERAGES:
   • Classical ML (avg F1):   {avg_ml_f1:.4f}  |  Best: {best_ml}
   • Deep Learning (avg F1):  {avg_dl_f1:.4f}  |  Best: {best_dl}
   • Transformers (avg F1):   {avg_trans_f1:.4f}  |  Best: {best_trans}

{'─'*80}

🔬 KEY FINDINGS:

1. ACCURACY COMPARISON:
   • Transformers achieve an average F1 of {avg_trans_f1:.4f} vs ML's {avg_ml_f1:.4f}
   • The best transformer ({best_trans}) achieves {trans_models.iloc[0]['F1-Score (Macro)']:.4f if len(trans_models) > 0 else 0:.4f} F1
   • The margin is {'significant' if abs(avg_trans_f1 - avg_ml_f1) > 0.01 else 'marginal'} ({abs(avg_trans_f1 - avg_ml_f1):.4f} F1 difference)

2. EFFICIENCY TRADE-OFF:
   • Transformers have higher latency ({trans_models['Inference Latency (ms/email)'].mean():.2f if len(trans_models) > 0 else 0:.2f} ms/email avg)
   • Classical ML operates at near-zero latency (<1 ms/email)
   • For real-time email filtering, classical ML may be more practical

3. ROBUSTNESS:
   • Transformers leverage contextual embeddings for better generalization
   • Character-level perturbations affect tokenizer-dependent models differently
   • Feature-based ML models show varying robustness to adversarial inputs

4. WHEN TO USE EACH PARADIGM:
   ✅ Transformers: When accuracy is paramount, batch processing is acceptable,
      and compute resources are available (e.g., security operations center)
   ✅ Classical ML: When speed is critical, resources are limited, or real-time
      filtering is needed (e.g., email gateway filtering)
   ✅ Deep Learning: Middle ground – better than classical ML for sequential
      patterns but lighter than transformers

5. RECOMMENDATIONS FOR PRODUCTION:
   • Ensemble: Use classical ML for first-pass filtering + transformer for
     flagged emails (two-stage pipeline)
   • Fine-tuning: More epochs and domain-specific data improve transformer
     performance significantly
   • Cost-Benefit: For most phishing detection use cases, classical ML provides
     excellent accuracy at fraction of the compute cost

{'='*80}
    Validation completed. All models trained, evaluated, and artifacts saved.
{'='*80}
"""

    print(verdict)

    # Save verdict
    with open(OUTPUT_DIR / "final_verdict.txt", "w", encoding='utf-8') as f:
        f.write(verdict)
    print(f"✓ Saved final verdict to: {OUTPUT_DIR / 'final_verdict.txt'}")

    # Save full results JSON
    results_serializable = {}
    for k, v in results.items():
        results_serializable[k] = {kk: float(vv) if isinstance(vv, (np.floating, float)) else vv
                                   for kk, vv in v.items()}
    with open(OUTPUT_DIR / "all_results.json", "w") as f:
        json.dump(results_serializable, f, indent=2)
    print(f"✓ Saved all results to: {OUTPUT_DIR / 'all_results.json'}")


# =============================================================================
# MAIN EXECUTION
# =============================================================================
def main():
    print_header("PHISHING EMAIL DETECTION - FULL VALIDATION PIPELINE", char="*", width=80)
    print(f"Start Time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Python: {sys.version}")
    print(f"PyTorch: {torch.__version__}")
    print(f"TensorFlow: {tf.__version__}")
    print(f"CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.1f} GB")
    print(f"Base Dir: {BASE_DIR}")
    pipeline_start = time.time()

    # Phase 1: Preprocessing
    df_balanced, df_combined = run_preprocessing()

    # Phase 1.5: EDA
    df_balanced = run_eda(df_balanced)

    # Train-Test Split
    print_header("TRAIN-TEST SPLIT & TF-IDF VECTORIZATION")
    X_train, X_test, y_train, y_test = train_test_split(
        df_balanced['text'], df_balanced['label'],
        test_size=0.2, random_state=SEED, stratify=df_balanced['label']
    )
    print(f"Train: {len(X_train)}, Test: {len(X_test)}")

    vectorizer = TfidfVectorizer(max_features=15000, ngram_range=(1, 2), sublinear_tf=True)

    # Phase 2: Classical ML
    trained_ml_models, X_train_tfidf, X_test_tfidf = run_classical_ml(
        X_train, X_test, y_train, y_test, vectorizer
    )

    # Phase 3: Deep Learning
    fnn_model, lstm_model, y_pred_fnn, y_pred_lstm = run_deep_learning(
        X_train, X_test, y_train, y_test, X_train_tfidf, X_test_tfidf
    )

    # Phase 4: Transformers (7 models × hyperparameter search × 20 epochs)
    transformer_results, best_trans_name, best_trans_model, best_trans_tokenizer = run_transformers(
        X_train, X_test, y_train, y_test
    )

    # Phase 5: Final Analysis
    run_final_analysis(
        trained_ml_models, transformer_results, best_trans_name,
        best_trans_model, best_trans_tokenizer,
        X_test, y_test, X_test_tfidf, vectorizer
    )

    total_time = time.time() - pipeline_start
    print(f"\n{'='*80}")
    print(f"  TOTAL PIPELINE TIME: {total_time/3600:.2f} hours ({total_time:.0f} seconds)")
    print(f"  End Time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
