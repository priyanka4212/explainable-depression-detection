"""
Experiment 3: Multi-Architecture & Multimodal Benchmark Evaluation.
Trains and evaluates:
1. TF-IDF + Logistic Regression (Baseline)
2. BiLSTM + Self-Attention Pooling (PyTorch)
3. Gated Multimodal Fusion (BiLSTM text embeddings + 8 behavioral metadata features)
4. Fine-tuned Transformer (cached MiniLM-L6-v2 / BERT via TransformerDepressionClassifier)

Evaluates across:
- Twitter Kaggle (Strict User-Disjoint Split)
- Official LT-EDI-ACL 2022 Benchmark (Train -> Dev -> Test)

Saves real empirical results and inference latencies to:
results/benchmark_models_results.json
"""

import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

# Ensure offline loading from local Hugging Face cache when network is unavailable
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from transformers import get_linear_schedule_with_warmup

from src.baselines import (
    BiLSTMAttentionClassifier,
    TfidfLogisticBaseline,
    compute_classification_metrics,
)
from src.data_loader import load_lt_edi_benchmark_data, load_twitter_kaggle_data
from src.multimodal_fusion import GatedMultimodalFusion
from src.train_transformer import TextClassificationDataset, TransformerDepressionClassifier


def set_seed(seed: int = 42):
    """Set reproducible random seeds across numpy and torch."""
    np.random.seed(seed)
    torch.manual_seed(seed)


def tokenize_simple(text: str) -> List[str]:
    """Lowercase alphanumeric word tokenizer for BiLSTM vocabulary."""
    return re.findall(r"[a-z0-9']+", str(text).lower())


def build_vocab(texts: List[str], max_vocab: int = 12000, min_freq: int = 2) -> Dict[str, int]:
    """Build word-to-index vocabulary reserving 0=<PAD> and 1=<UNK>."""
    counts = Counter()
    for t in texts:
        counts.update(tokenize_simple(t))
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for word, freq in counts.most_common(max_vocab - 2):
        if freq >= min_freq:
            vocab[word] = len(vocab)
    return vocab


def encode_texts(texts: List[str], vocab: Dict[str, int], max_len: int = 64) -> torch.Tensor:
    """Convert texts into padded token index tensor of shape [N, max_len]."""
    arr = np.zeros((len(texts), max_len), dtype=np.int64)
    for i, text in enumerate(texts):
        tokens = tokenize_simple(text)[:max_len]
        for j, tok in enumerate(tokens):
            arr[i, j] = vocab.get(tok, 1)
    return torch.tensor(arr, dtype=torch.long)


def compute_balanced_weights(y: np.ndarray) -> torch.Tensor:
    """Compute inverse-frequency class weights for binary CrossEntropyLoss."""
    counts = np.bincount(y, minlength=2).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    weights = len(y) / (2.0 * counts)
    return torch.tensor(weights, dtype=torch.float32)


def measure_latency_ms(fn, n_items: int) -> float:
    """Measure per-post latency in milliseconds for a prediction callable."""
    t0 = time.perf_counter()
    fn()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return float(round(elapsed_ms / max(n_items, 1), 4))


def train_and_eval_bilstm(
    train_texts: List[str],
    y_train: np.ndarray,
    val_texts: List[str],
    y_val: np.ndarray,
    test_texts: List[str],
    y_test: np.ndarray,
    max_len: int = 64,
    epochs: int = 6,
    batch_size: int = 64,
    lr: float = 1e-3,
) -> Dict:
    """Train BiLSTMAttentionClassifier and evaluate on test_texts."""
    set_seed(42)
    vocab = build_vocab(train_texts)
    X_train = encode_texts(train_texts, vocab, max_len=max_len)
    X_val = encode_texts(val_texts, vocab, max_len=max_len)
    X_test = encode_texts(test_texts, vocab, max_len=max_len)

    train_loader = DataLoader(
        TensorDataset(X_train, torch.tensor(y_train, dtype=torch.long)),
        batch_size=batch_size,
        shuffle=True,
    )

    model = BiLSTMAttentionClassifier(
        vocab_size=len(vocab),
        embedding_dim=128,
        hidden_dim=64,
        num_classes=2,
        num_layers=2,
        dropout=0.3,
    )
    criterion = nn.CrossEntropyLoss(weight=compute_balanced_weights(y_train))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_f1 = -1.0
    best_state = None

    for _ in range(epochs):
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_probs = torch.softmax(model(X_val), dim=-1)[:, 1].numpy()
            val_preds = (val_probs >= 0.5).astype(int)
            val_f1 = compute_classification_metrics(y_val, val_preds, val_probs)["f1_macro"]
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    test_loader = DataLoader(TensorDataset(X_test), batch_size=128, shuffle=False)

    def _predict_all():
        probs_list = []
        with torch.no_grad():
            for (xb,) in test_loader:
                probs_list.append(torch.softmax(model(xb), dim=-1)[:, 1].numpy())
        return np.concatenate(probs_list)

    t0 = time.perf_counter()
    test_probs = _predict_all()
    latency_ms = float(round(((time.perf_counter() - t0) * 1000.0) / max(len(test_texts), 1), 4))
    test_preds = (test_probs >= 0.5).astype(int)
    metrics = compute_classification_metrics(y_test, test_preds, test_probs)
    metrics["latency_ms_per_post"] = latency_ms
    metrics["vocab_size"] = len(vocab)
    return metrics


class BiLSTMMultimodalNet(nn.Module):
    """Joint BiLSTM text encoder feeding GatedMultimodalFusion."""

    def __init__(self, vocab_size: int, tabular_dim: int):
        super().__init__()
        self.text_encoder = BiLSTMAttentionClassifier(
            vocab_size=vocab_size,
            embedding_dim=128,
            hidden_dim=64,  # bidirectional -> 128-dim context embedding
            num_classes=2,
            num_layers=1,
            dropout=0.2,
        )
        self.fusion = GatedMultimodalFusion(
            text_emb_dim=128,
            tabular_dim=tabular_dim,
            hidden_dim=64,
            num_classes=2,
            dropout=0.2,
        )

    def forward(self, x_text: torch.Tensor, x_tab: torch.Tensor) -> torch.Tensor:
        mask = (x_text != 0).float()
        emb = self.text_encoder.embedding(x_text)
        out, _ = self.text_encoder.lstm(emb)
        attn_w = self.text_encoder.attention(out).squeeze(-1).masked_fill(mask == 0, -1e9)
        attn_p = torch.softmax(attn_w, dim=-1)
        text_ctx = torch.bmm(attn_p.unsqueeze(1), out).squeeze(1)
        return self.fusion(text_ctx, x_tab)


def train_and_eval_multimodal_twitter(
    train_df,
    test_df,
    feature_cols: List[str],
    max_len: int = 48,
    epochs: int = 5,
    batch_size: int = 64,
) -> Dict:
    """Train and evaluate GatedMultimodalFusion on user-disjoint Twitter split."""
    set_seed(42)
    train_texts = train_df["clean_text"].tolist()
    test_texts = test_df["clean_text"].tolist()
    y_train = train_df["label"].values
    y_test = test_df["label"].values

    vocab = build_vocab(train_texts)
    X_tr_txt = encode_texts(train_texts, vocab, max_len=max_len)
    X_te_txt = encode_texts(test_texts, vocab, max_len=max_len)

    X_tr_tab = torch.tensor(train_df[feature_cols].fillna(0.0).values, dtype=torch.float32)
    X_te_tab = torch.tensor(test_df[feature_cols].fillna(0.0).values, dtype=torch.float32)

    loader = DataLoader(
        TensorDataset(X_tr_txt, X_tr_tab, torch.tensor(y_train, dtype=torch.long)),
        batch_size=batch_size,
        shuffle=True,
    )

    model = BiLSTMMultimodalNet(vocab_size=len(vocab), tabular_dim=len(feature_cols))
    criterion = nn.CrossEntropyLoss(weight=compute_balanced_weights(y_train))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    for _ in range(epochs):
        model.train()
        for xt, xtab, yb in loader:
            optimizer.zero_grad()
            logits = model(xt, xtab)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

    model.eval()
    test_loader = DataLoader(TensorDataset(X_te_txt, X_te_tab), batch_size=128, shuffle=False)
    t0 = time.perf_counter()
    probs_list = []
    with torch.no_grad():
        for xt, xtab in test_loader:
            probs_list.append(torch.softmax(model(xt, xtab), dim=-1)[:, 1].numpy())
    test_probs = np.concatenate(probs_list)
    latency_ms = float(round(((time.perf_counter() - t0) * 1000.0) / max(len(test_texts), 1), 4))
    test_preds = (test_probs >= 0.5).astype(int)
    metrics = compute_classification_metrics(y_test, test_preds, test_probs)
    metrics["latency_ms_per_post"] = latency_ms
    metrics["tabular_features_used"] = feature_cols
    return metrics


def train_and_eval_transformer(
    train_texts: List[str],
    y_train: np.ndarray,
    dev_texts: List[str],
    y_dev: np.ndarray,
    test_texts: List[str],
    y_test: np.ndarray,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    epochs: int = 2,
    batch_size: int = 32,
    lr: float = 3e-5,
) -> Dict:
    """Fine-tune cached TransformerDepressionClassifier on LT-EDI and evaluate."""
    set_seed(42)
    clf = TransformerDepressionClassifier(model_name=model_name, num_classes=2, device="cpu")
    train_ds = TextClassificationDataset(train_texts, y_train.tolist(), clf.tokenizer, max_length=96)
    dev_ds = TextClassificationDataset(dev_texts, y_dev.tolist(), clf.tokenizer, max_length=96)
    test_ds = TextClassificationDataset(test_texts, y_test.tolist(), clf.tokenizer, max_length=96)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    dev_loader = DataLoader(dev_ds, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)

    optimizer = torch.optim.AdamW(clf.model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )

    epoch_logs = []
    for ep in range(1, epochs + 1):
        t_ep = time.perf_counter()
        loss = clf.train_epoch(train_loader, optimizer, scheduler)
        dev_metrics = clf.evaluate(dev_loader)
        ep_sec = round(time.perf_counter() - t_ep, 2)
        print(
            f"  [Transformer Epoch {ep}/{epochs}] loss={loss:.4f}, "
            f"dev_acc={dev_metrics['accuracy']:.4f}, dev_macro_f1={dev_metrics['f1_macro']:.4f} ({ep_sec}s)"
        )
        epoch_logs.append({"epoch": ep, "train_loss": round(loss, 4), "dev_metrics": dev_metrics, "seconds": ep_sec})

    t0 = time.perf_counter()
    test_metrics = clf.evaluate(test_loader)
    latency_ms = float(round(((time.perf_counter() - t0) * 1000.0) / max(len(test_texts), 1), 4))
    test_metrics["latency_ms_per_post"] = latency_ms
    test_metrics["model_name"] = model_name
    test_metrics["epochs"] = epochs
    test_metrics["epoch_logs"] = epoch_logs
    return test_metrics


def run_benchmark():
    print("=" * 70)
    print("EXPERIMENT 3: MULTI-ARCHITECTURE & MULTIMODAL BENCHMARK")
    print("=" * 70)
    os.makedirs("results", exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Twitter Kaggle (Random vs Strict User-Disjoint)
    # ------------------------------------------------------------------
    print("\n[1/2] Benchmarking Models on Twitter Kaggle (User-Disjoint Split)...")
    tw_random = load_twitter_kaggle_data(split_strategy="random", test_size=0.2, random_state=42)
    tw_disjoint = load_twitter_kaggle_data(split_strategy="user_disjoint", test_size=0.2, random_state=42)

    # 1a. TF-IDF Random
    tfidf_tw_rand = TfidfLogisticBaseline()
    tfidf_tw_rand.fit(tw_random["train_df"]["clean_text"].tolist(), tw_random["train_df"]["label"].values)
    lat_tw_rand = measure_latency_ms(
        lambda: tfidf_tw_rand.predict(tw_random["test_df"]["clean_text"].tolist()),
        len(tw_random["test_df"]),
    )
    m_tw_tfidf_rand = tfidf_tw_rand.evaluate(
        tw_random["test_df"]["clean_text"].tolist(), tw_random["test_df"]["label"].values
    )
    m_tw_tfidf_rand["latency_ms_per_post"] = lat_tw_rand
    print(f"  Twitter TF-IDF (Random): Acc={m_tw_tfidf_rand['accuracy']:.4f}, Macro-F1={m_tw_tfidf_rand['f1_macro']:.4f}")

    # 1b. TF-IDF User-Disjoint
    tfidf_tw_disj = TfidfLogisticBaseline()
    tfidf_tw_disj.fit(tw_disjoint["train_df"]["clean_text"].tolist(), tw_disjoint["train_df"]["label"].values)
    lat_tw_disj = measure_latency_ms(
        lambda: tfidf_tw_disj.predict(tw_disjoint["test_df"]["clean_text"].tolist()),
        len(tw_disjoint["test_df"]),
    )
    m_tw_tfidf_disj = tfidf_tw_disj.evaluate(
        tw_disjoint["test_df"]["clean_text"].tolist(), tw_disjoint["test_df"]["label"].values
    )
    m_tw_tfidf_disj["latency_ms_per_post"] = lat_tw_disj
    print(f"  Twitter TF-IDF (User-Disjoint): Acc={m_tw_tfidf_disj['accuracy']:.4f}, Macro-F1={m_tw_tfidf_disj['f1_macro']:.4f}")

    # 1c. BiLSTM + Attention (User-Disjoint)
    m_tw_bilstm_disj = train_and_eval_bilstm(
        tw_disjoint["train_df"]["clean_text"].tolist(),
        tw_disjoint["train_df"]["label"].values,
        tw_disjoint["test_df"]["clean_text"].tolist(),
        tw_disjoint["test_df"]["label"].values,
        tw_disjoint["test_df"]["clean_text"].tolist(),
        tw_disjoint["test_df"]["label"].values,
        max_len=48,
        epochs=5,
    )
    print(f"  Twitter BiLSTM+Attention (User-Disjoint): Acc={m_tw_bilstm_disj['accuracy']:.4f}, Macro-F1={m_tw_bilstm_disj['f1_macro']:.4f}")

    # 1d. Gated Multimodal Fusion (User-Disjoint)
    m_tw_multimodal_disj = train_and_eval_multimodal_twitter(
        tw_disjoint["train_df"],
        tw_disjoint["test_df"],
        tw_disjoint["feature_cols"],
    )
    print(
        f"  Twitter GatedMultimodalFusion (User-Disjoint): "
        f"Acc={m_tw_multimodal_disj['accuracy']:.4f}, Macro-F1={m_tw_multimodal_disj['f1_macro']:.4f}"
    )

    # ------------------------------------------------------------------
    # 2. LT-EDI-ACL 2022 Benchmark (Train -> Dev -> Official Test)
    # ------------------------------------------------------------------
    print("\n[2/2] Benchmarking Models on LT-EDI-ACL 2022 Official Test Split...")
    bench = load_lt_edi_benchmark_data(binary=True)
    tr_texts = bench["train_df"]["clean_text"].tolist()
    y_tr = bench["train_df"]["binary_label"].values
    dev_texts = bench["dev_df"]["clean_text"].tolist()
    y_dev = bench["dev_df"]["binary_label"].values
    te_texts = bench["test_df"]["clean_text"].tolist()
    y_te = bench["test_df"]["binary_label"].values

    # 2a. TF-IDF + Logistic Regression
    tfidf_lt = TfidfLogisticBaseline()
    tfidf_lt.fit(tr_texts, y_tr)
    lat_lt_tfidf = measure_latency_ms(lambda: tfidf_lt.predict(te_texts), len(te_texts))
    m_lt_tfidf = tfidf_lt.evaluate(te_texts, y_te)
    m_lt_tfidf["latency_ms_per_post"] = lat_lt_tfidf
    print(f"  LT-EDI TF-IDF: Acc={m_lt_tfidf['accuracy']:.4f}, Macro-F1={m_lt_tfidf['f1_macro']:.4f}")

    # 2b. BiLSTM + Attention
    m_lt_bilstm = train_and_eval_bilstm(
        tr_texts, y_tr, dev_texts, y_dev, te_texts, y_te, max_len=96, epochs=6
    )
    print(f"  LT-EDI BiLSTM+Attention: Acc={m_lt_bilstm['accuracy']:.4f}, Macro-F1={m_lt_bilstm['f1_macro']:.4f}")

    # 2c. Transformer (MiniLM-L6-v2 cached locally)
    m_lt_transformer = train_and_eval_transformer(
        tr_texts,
        y_tr,
        dev_texts,
        y_dev,
        te_texts,
        y_te,
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        epochs=2,
        batch_size=32,
        lr=3e-5,
    )
    print(
        f"  LT-EDI Transformer (MiniLM-L6-v2): "
        f"Acc={m_lt_transformer['accuracy']:.4f}, Macro-F1={m_lt_transformer['f1_macro']:.4f}"
    )

    results = {
        "twitter_kaggle": {
            "tfidf_random_split": m_tw_tfidf_rand,
            "tfidf_user_disjoint": m_tw_tfidf_disj,
            "bilstm_attention_user_disjoint": m_tw_bilstm_disj,
            "gated_multimodal_fusion_user_disjoint": m_tw_multimodal_disj,
        },
        "lt_edi_acl2022": {
            "tfidf_official_test": m_lt_tfidf,
            "bilstm_attention_official_test": m_lt_bilstm,
            "transformer_minilm_official_test": m_lt_transformer,
        },
    }

    out_path = "results/benchmark_models_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[DONE] Saved multi-architecture benchmark results to {out_path}")


if __name__ == "__main__":
    run_benchmark()
