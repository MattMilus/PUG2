"""100% local, offline tokenizer and vocabulary builder (zero internet downloads).

Builds vocabulary strictly from the training split to avoid any data leakage.
Supports full serialization to/from plain Python dicts so checkpoints are
completely self-contained for inference in the demo application.
"""

from __future__ import annotations

from collections import Counter
import re
from typing import Iterable, Sequence

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
PAD_IDX = 0
UNK_IDX = 1

# Regex capturing English words (including apostrophes like "don't", "i'm")
# and expressive standalone punctuation ("!", "?").
TOKEN_PATTERN = re.compile(r"[a-z]+(?:'[a-z]+)?|[0-9]+|[!?]+")


def tokenize_text(text: str) -> list[str]:
    """Lowercase and tokenize English text locally without external models."""
    if not text:
        return []
    return TOKEN_PATTERN.findall(text.lower())


class Vocabulary:
    """Deterministic word-to-index vocabulary built exclusively from training text."""

    def __init__(
        self,
        token_to_idx: dict[str, int],
        max_vocab_size: int = 25_000,
        min_freq: int = 2,
    ) -> None:
        self.token_to_idx = dict(token_to_idx)
        self.idx_to_token = {idx: tok for tok, idx in self.token_to_idx.items()}
        self.max_vocab_size = max_vocab_size
        self.min_freq = min_freq

    def __len__(self) -> int:
        return len(self.token_to_idx)

    @classmethod
    def build(
        cls,
        texts: Iterable[str],
        max_vocab_size: int = 25_000,
        min_freq: int = 2,
    ) -> "Vocabulary":
        """Build a deterministic vocabulary from an iterable of training texts.

        Ties in frequency are broken alphabetically so token IDs are 100% identical
        across platforms and Python runs.
        """
        counter: Counter[str] = Counter()
        for text in texts:
            counter.update(tokenize_text(text))

        # Sort by descending frequency, then alphabetically for full determinism
        sorted_tokens = sorted(
            ((tok, freq) for tok, freq in counter.items() if freq >= min_freq),
            key=lambda item: (-item[1], item[0]),
        )

        token_to_idx: dict[str, int] = {
            PAD_TOKEN: PAD_IDX,
            UNK_TOKEN: UNK_IDX,
        }
        limit = max(max_vocab_size - len(token_to_idx), 0)
        for tok, _ in sorted_tokens[:limit]:
            token_to_idx[tok] = len(token_to_idx)

        return cls(
            token_to_idx=token_to_idx,
            max_vocab_size=max_vocab_size,
            min_freq=min_freq,
        )

    def encode(self, text: str, max_len: int = 80) -> list[int]:
        """Encode text into token IDs truncated to max_len (guaranteed non-empty)."""
        tokens = tokenize_text(text)[:max_len]
        if not tokens:
            return [UNK_IDX]
        return [self.token_to_idx.get(tok, UNK_IDX) for tok in tokens]

    def inspect_tokens(self, text: str, max_len: int = 80) -> list[dict[str, object]]:
        """Return token-level inspection info (useful in the demo app)."""
        tokens = tokenize_text(text)[:max_len]
        if not tokens:
            return [{"token": UNK_TOKEN, "id": UNK_IDX, "known": False}]
        result = []
        for tok in tokens:
            idx = self.token_to_idx.get(tok, UNK_IDX)
            result.append({"token": tok, "id": idx, "known": idx != UNK_IDX})
        return result

    def decode(self, ids: Sequence[int]) -> list[str]:
        """Convert token IDs back to token strings."""
        return [self.idx_to_token.get(int(i), UNK_TOKEN) for i in ids]

    def to_dict(self) -> dict[str, object]:
        """Serialize vocabulary into a checkpoint-safe dictionary."""
        return {
            "token_to_idx": self.token_to_idx,
            "max_vocab_size": self.max_vocab_size,
            "min_freq": self.min_freq,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "Vocabulary":
        """Reconstruct vocabulary from a serialized checkpoint dictionary."""
        return cls(
            token_to_idx=dict(data["token_to_idx"]),  # type: ignore[arg-type]
            max_vocab_size=int(data.get("max_vocab_size", 25_000)),
            min_freq=int(data.get("min_freq", 2)),
        )
