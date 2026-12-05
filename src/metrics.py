"""Evaluation metrics and confusion matrix utilities aligned with Presentation Slide 3.

Primary metrics:
  - Macro F1-score
  - Weighted F1-score
Auxiliary metrics:
  - Categorical Accuracy
  - Per-class F1-score
  - Confusion Matrix (text table + matplotlib figure for TensorBoard/PNG)
"""

from __future__ import annotations

from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src import config


def compute_classification_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    label_names: Sequence[str] = config.EMOTION_LABELS,
) -> dict[str, object]:
    """Compute Macro F1, Weighted F1, Accuracy, per-class F1, and confusion matrix."""
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_pred_arr = np.asarray(y_pred, dtype=np.int64)
    num_classes = len(label_names)
    label_ids = list(range(num_classes))

    acc = float(accuracy_score(y_true_arr, y_pred_arr))

    # For tiny batches where a rare class may not appear, compute Macro F1 over
    # classes present in y_true | y_pred unless all classes exist (standard sklearn behavior).
    present_labels = sorted(set(y_true_arr.tolist()) | set(y_pred_arr.tolist()))
    macro_f1 = float(
        f1_score(y_true_arr, y_pred_arr, labels=present_labels, average="macro", zero_division=0)
    )
    weighted_f1 = float(
        f1_score(y_true_arr, y_pred_arr, labels=present_labels, average="weighted", zero_division=0)
    )

    per_class_vals = f1_score(
        y_true_arr, y_pred_arr, labels=label_ids, average=None, zero_division=0
    )
    per_class_f1 = {
        label_names[i]: float(per_class_vals[i]) for i in range(num_classes)
    }

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=label_ids)

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class_f1": per_class_f1,
        "confusion_matrix": cm,
    }


def format_confusion_matrix_text(
    cm: np.ndarray,
    label_names: Sequence[str] = config.EMOTION_LABELS,
) -> str:
    """Format confusion matrix as a clean, searchable plain-text table."""
    col_width = max(max(len(name) for name in label_names), 8) + 2
    header = "true \\ pred".ljust(col_width) + "".join(name.rjust(col_width) for name in label_names)
    sep = "-" * len(header)
    lines = [header, sep]
    for idx, name in enumerate(label_names):
        row_cells = "".join(str(int(val)).rjust(col_width) for val in cm[idx])
        lines.append(name.ljust(col_width) + row_cells)
    return "\n".join(lines)


def create_confusion_matrix_figure(
    cm: np.ndarray,
    label_names: Sequence[str] = config.EMOTION_LABELS,
    title: str = "Confusion Matrix",
    normalize: bool = True,
) -> plt.Figure:
    """Render confusion matrix as a matplotlib Figure (for TensorBoard and PNG export)."""
    cm_int = np.asarray(cm, dtype=np.int64)
    if normalize:
        row_sums = cm_int.sum(axis=1, keepdims=True)
        display_vals = np.divide(
            cm_int.astype(np.float64),
            np.maximum(row_sums, 1),
        )
        vmax = 1.0
    else:
        display_vals = cm_int.astype(np.float64)
        vmax = max(float(cm_int.max()), 1.0)

    fig, ax = plt.subplots(figsize=(7.5, 6.2), dpi=120)
    im = ax.imshow(display_vals, interpolation="nearest", cmap="Oranges", vmin=0.0, vmax=vmax)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(len(label_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(label_names, rotation=35, ha="right")
    ax.set_yticklabels(label_names)
    ax.set_ylabel("True Emotion")
    ax.set_xlabel("Predicted Emotion")
    ax.set_title(title)

    threshold = vmax * 0.55
    for i in range(cm_int.shape[0]):
        for j in range(cm_int.shape[1]):
            count = int(cm_int[i, j])
            if normalize:
                pct = 100.0 * display_vals[i, j]
                cell_text = f"{count}\n({pct:.1f}%)"
            else:
                cell_text = f"{count}"
            color = "white" if display_vals[i, j] > threshold else "#1a1a1a"
            ax.text(j, i, cell_text, ha="center", va="center", color=color, fontsize=8.5)

    fig.tight_layout()
    return fig
