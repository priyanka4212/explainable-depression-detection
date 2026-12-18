"""
Baseline Models Module:
1. Classical ML: TF-IDF + Logistic Regression with feature interpretation
2. Deep Learning: Bi-directional LSTM (PyTorch) with attention pooling
3. Unified Evaluation Metric Suite
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report, confusion_matrix
)
from typing import Dict, Tuple, List, Optional


def compute_classification_metrics(y_true, y_pred, y_prob=None) -> Dict[str, float]:
    """Computes comprehensive classification metrics."""
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_depressed": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_depressed": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_depressed": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
    }
    if y_prob is not None:
        try:
            if len(np.unique(y_true)) == 2:
                metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
            else:
                metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob, multi_class="ovr"))
        except Exception:
            metrics["roc_auc"] = 0.0
    return metrics


class TfidfLogisticBaseline:
    """TF-IDF + Logistic Regression Baseline with coefficient analysis."""
    
    def __init__(self, max_features: int = 10000, ngram_range=(1, 2), C: float = 1.0):
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            sublinear_tf=True,
            stop_words="english"
        )
        self.model = LogisticRegression(C=C, max_iter=1000, class_weight="balanced")
        
    def fit(self, texts: List[str], y: np.ndarray):
        X = self.vectorizer.fit_transform(texts)
        self.model.fit(X, y)
        return self
        
    def predict(self, texts: List[str]) -> np.ndarray:
        X = self.vectorizer.transform(texts)
        return self.model.predict(X)
        
    def predict_proba(self, texts: List[str]) -> np.ndarray:
        X = self.vectorizer.transform(texts)
        return self.model.predict_proba(X)
        
    def evaluate(self, texts: List[str], y: np.ndarray) -> Dict:
        y_pred = self.predict(texts)
        y_prob = self.predict_proba(texts)[:, 1] if len(self.model.classes_) == 2 else self.predict_proba(texts)
        return compute_classification_metrics(y, y_pred, y_prob)
        
    def get_top_features(self, top_k: int = 20) -> Dict[str, List[Tuple[str, float]]]:
        """Extract top positive and negative indicative words."""
        feature_names = np.array(self.vectorizer.get_feature_names_out())
        coefs = self.model.coef_[0]
        top_pos_idx = np.argsort(coefs)[-top_k:][::-1]
        top_neg_idx = np.argsort(coefs)[:top_k]
        
        return {
            "depressed_indicators": [(feature_names[i], float(coefs[i])) for i in top_pos_idx],
            "control_indicators": [(feature_names[i], float(coefs[i])) for i in top_neg_idx]
        }


# --- PyTorch BiLSTM with Attention Baseline ---

class BiLSTMAttentionClassifier(nn.Module):
    """
    Bidirectional LSTM with Self-Attention Pooling for text sequence classification.
    """
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 128,
        hidden_dim: int = 128,
        num_classes: int = 2,
        num_layers: int = 2,
        dropout: float = 0.3
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes)
        )
        
    def forward(self, x, return_attention=False):
        # x: [batch_size, seq_len]
        mask = (x != 0).float() # [batch_size, seq_len]
        emb = self.embedding(x) # [batch_size, seq_len, emb_dim]
        out, _ = self.lstm(emb) # [batch_size, seq_len, hidden_dim * 2]
        
        # Self-attention pooling
        attn_weights = self.attention(out).squeeze(-1) # [batch_size, seq_len]
        attn_weights = attn_weights.masked_fill(mask == 0, -1e9)
        attn_probs = torch.softmax(attn_weights, dim=-1) # [batch_size, seq_len]
        
        context = torch.bmm(attn_probs.unsqueeze(1), out).squeeze(1) # [batch_size, hidden_dim * 2]
        logits = self.fc(context) # [batch_size, num_classes]
        
        if return_attention:
            return logits, attn_probs
        return logits
