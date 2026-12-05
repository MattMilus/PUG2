"""Base deep learning model for English emotion classification (Phase 2).

Aligned with Presentation Slide 4 ("Model bazowy / tradycyjny: Recurrent Neural
Networks (LSTM / BiLSTM) wykorzystujące zanurzenia słów") and Phase 2 instruction
("BASE MODEL: correct model for your data domain, without regularization first,
optimizer: SGD or Adam") while adhering strictly to the offline constraint:
all embeddings and LSTM weights are initialized and trained locally from scratch
(zero external model/embedding downloads).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from src.tokenizer import PAD_IDX


class EmotionRNNClassifier(nn.Module):
    """Bidirectional (or unidirectional) LSTM text classifier with masked mean+max pooling."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int = 6,
        embedding_dim: int = 128,
        hidden_dim: int = 128,
        num_layers: int = 1,
        bidirectional: bool = True,
        dropout: float = 0.0,
        pad_idx: int = PAD_IDX,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.num_classes = int(num_classes)
        self.embedding_dim = int(embedding_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.bidirectional = bool(bidirectional)
        self.dropout_rate = float(dropout)
        self.pad_idx = int(pad_idx)

        self.embedding = nn.Embedding(
            num_embeddings=self.vocab_size,
            embedding_dim=self.embedding_dim,
            padding_idx=self.pad_idx,
        )

        # PyTorch applies LSTM inter-layer dropout only when num_layers > 1
        lstm_dropout = self.dropout_rate if self.num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=self.embedding_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            bidirectional=self.bidirectional,
            dropout=lstm_dropout,
        )

        num_directions = 2 if self.bidirectional else 1
        # Concatenation of masked mean-pooling and masked max-pooling over time
        pooled_dim = self.hidden_dim * num_directions * 2
        self.dropout = nn.Dropout(self.dropout_rate) if self.dropout_rate > 0.0 else nn.Identity()
        self.classifier = nn.Linear(pooled_dim, self.num_classes)

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Compute raw class logits of shape [batch_size, num_classes]."""
        embedded = self.dropout(self.embedding(input_ids))
        seq_len = input_ids.size(1)

        safe_lengths = lengths.clamp(min=1, max=seq_len).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded,
            safe_lengths,
            batch_first=True,
            enforce_sorted=False,
        )
        packed_out, _ = self.lstm(packed)
        outputs, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out,
            batch_first=True,
            total_length=seq_len,
        )

        # Mask valid (non-padding) positions: shape [B, T, 1]
        valid_mask = (input_ids != self.pad_idx).unsqueeze(-1)
        mask_float = valid_mask.float()

        # Masked mean pooling
        summed = (outputs * mask_float).sum(dim=1)
        counts = mask_float.sum(dim=1).clamp(min=1.0)
        mean_pool = summed / counts

        # Masked max pooling (use finfo min to avoid NaN under fp16/bf16)
        neg_inf = torch.finfo(outputs.dtype).min
        masked_outputs = outputs.masked_fill(~valid_mask, neg_inf)
        max_pool = masked_outputs.max(dim=1).values

        features = torch.cat([mean_pool, max_pool], dim=-1)
        features = self.dropout(features)
        logits = self.classifier(features)
        return logits

    def get_config(self) -> dict[str, object]:
        """Return architecture configuration dict for checkpoint serialization."""
        return {
            "arch": "bilstm" if self.bidirectional else "lstm",
            "vocab_size": self.vocab_size,
            "num_classes": self.num_classes,
            "embedding_dim": self.embedding_dim,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
            "bidirectional": self.bidirectional,
            "dropout": self.dropout_rate,
            "pad_idx": self.pad_idx,
        }

    @classmethod
    def from_config(cls, cfg: dict[str, object]) -> "EmotionRNNClassifier":
        """Instantiate EmotionRNNClassifier from a saved checkpoint config dict."""
        return cls(
            vocab_size=int(cfg["vocab_size"]),
            num_classes=int(cfg["num_classes"]),
            embedding_dim=int(cfg["embedding_dim"]),
            hidden_dim=int(cfg["hidden_dim"]),
            num_layers=int(cfg["num_layers"]),
            bidirectional=bool(cfg["bidirectional"]),
            dropout=float(cfg.get("dropout", 0.0)),
            pad_idx=int(cfg.get("pad_idx", PAD_IDX)),
        )
