"""
models/model.py
===============
Hybrid DistilBERT + linguistic + behavioral feature fusion model.

Architecture:
    DistilBERT [CLS] (768)
    + Linguistic features (25)        ← from paper
    + Behavioral features (6)         ← from EGM pipeline
    = Fused (799)
    → Dropout(0.3) → Linear(799, 256) → ReLU
    → Dropout(0.2) → Linear(256, 1)
    → Sigmoid → grooming probability

This is the TRUE hybrid model the paper claims but never implemented.
"""

from __future__ import annotations
import torch
import torch.nn as nn
from transformers import DistilBertModel


class FocalLoss(nn.Module):
    """
    Binary Focal Loss — Lin et al. ICCV 2017.
    alpha=0.75 (positive class weight, matches paper)
    gamma=2.0  (focusing parameter, matches paper)
    """
    def __init__(self, alpha: float = 0.75, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce  = nn.functional.binary_cross_entropy_with_logits(
            logits, targets, reduction="none"
        )
        probs   = torch.sigmoid(logits)
        p_t     = torch.where(targets == 1, probs, 1.0 - probs)
        alpha_t = torch.where(
            targets == 1,
            torch.full_like(targets, self.alpha),
            torch.full_like(targets, 1.0 - self.alpha),
        )
        loss = alpha_t * (1.0 - p_t) ** self.gamma * bce
        return loss.mean()


class HybridGroomingModel(nn.Module):
    """
    Hybrid DistilBERT + linguistic + behavioral grooming classifier.

    Parameters
    ----------
    model_name         : HuggingFace model name
    n_linguistic_feats : dim of linguistic indicator vector (default 25)
    n_behavioral_feats : dim of behavioral feature vector  (default 6)
    hidden_dim         : intermediate layer size            (default 256)
    dropout1           : dropout after fusion               (default 0.3)
    dropout2           : dropout before final layer         (default 0.2)
    """

    BERT_DIM = 768

    def __init__(
        self,
        model_name:          str   = "distilbert-base-uncased",
        n_linguistic_feats:  int   = 25,
        n_behavioral_feats:  int   = 6,
        hidden_dim:          int   = 256,
        dropout1:            float = 0.3,
        dropout2:            float = 0.2,
    ) -> None:
        super().__init__()

        self.n_linguistic_feats = n_linguistic_feats
        self.n_behavioral_feats = n_behavioral_feats
        fusion_dim = self.BERT_DIM + n_linguistic_feats + n_behavioral_feats  # 799

        self.bert     = DistilBertModel.from_pretrained(model_name)
        self.dropout1 = nn.Dropout(p=dropout1)
        self.fc1      = nn.Linear(fusion_dim, hidden_dim)
        self.relu     = nn.ReLU()
        self.dropout2 = nn.Dropout(p=dropout2)
        self.fc2      = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        input_ids:            torch.Tensor,   # [B, seq_len]
        attention_mask:       torch.Tensor,   # [B, seq_len]
        linguistic_features:  torch.Tensor,   # [B, 25]
        behavioral_features:  torch.Tensor,   # [B, 6]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns (probs [B], logits [B])
        """
        bert_out  = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_embed = bert_out.last_hidden_state[:, 0, :]   # [B, 768]

        fused  = torch.cat([cls_embed, linguistic_features, behavioral_features], dim=-1)
        x      = self.dropout1(fused)
        x      = self.relu(self.fc1(x))
        x      = self.dropout2(x)
        logits = self.fc2(x).squeeze(-1)   # [B]
        probs  = torch.sigmoid(logits)

        return probs, logits

    def fusion_dim(self) -> int:
        return self.BERT_DIM + self.n_linguistic_feats + self.n_behavioral_feats


# Fix missing import
from typing import Tuple
