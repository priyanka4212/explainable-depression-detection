"""
Multimodal Text-Behavioral Fusion Module.
Combines contextual text representations with user social engagement metadata:
- follower_to_friend_ratio
- log_followers, log_friends, log_statuses, log_favourites, retweet_count
- post_hour, is_night_post (circadian pattern)
"""

import torch
import torch.nn as nn
from typing import Dict, Tuple


class GatedMultimodalFusion(nn.Module):
    """
    Gated Multimodal Fusion Network combining text sequence embeddings
    with tabular behavioral features via a gating mechanism.
    """
    def __init__(
        self,
        text_emb_dim: int = 128,
        tabular_dim: int = 8,
        hidden_dim: int = 64,
        num_classes: int = 2,
        dropout: float = 0.2
    ):
        super().__init__()
        # Tabular behavioral projection
        self.tabular_net = nn.Sequential(
            nn.BatchNorm1d(tabular_dim),
            nn.Linear(tabular_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Text projection
        self.text_proj = nn.Sequential(
            nn.Linear(text_emb_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Gating layer: controls the modality weighting
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid()
        )
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, num_classes)
        )
        
    def forward(self, text_emb: torch.Tensor, tab_features: torch.Tensor) -> torch.Tensor:
        # text_emb: [batch, text_emb_dim]
        # tab_features: [batch, tabular_dim]
        h_tab = self.tabular_net(tab_features)
        h_text = self.text_proj(text_emb)
        
        # Gated fusion
        concat = torch.cat([h_text, h_tab], dim=-1)
        g = self.gate(concat)
        fused = g * h_text + (1 - g) * h_tab
        
        logits = self.classifier(fused)
        return logits
