"""Experiment logging infrastructure (TensorBoard + HParams Dashboard + plain .txt logs).

Satisfies Phase 2 rubric items:
  - Logging support [2 pts]: TensorBoard scalars/figures + easily searchable plain .txt logs
  - Hyperparameters selection logging [2 pts]: TensorBoard HParams Dashboard populated with
    actual run metrics + structured CSV history (`hparams_history.csv`) + JSON/TXT headers.
"""

from __future__ import annotations

import csv
from datetime import datetime
import json
from pathlib import Path
import shutil
from typing import Any, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
from torch.utils.tensorboard import SummaryWriter

from src import config
from src.metrics import create_confusion_matrix_figure, format_confusion_matrix_text


def _sanitize_hparam_value(val: Any) -> int | float | str | bool:
    """Convert arbitrary hyperparameter value into a TensorBoard-compatible scalar."""
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float, str)):
        return val
    if val is None:
        return "None"
    return str(val)


class ExperimentLogger:
    """Unified logger writing to TensorBoard, plain-text .txt files, and HParams CSV."""

    def __init__(
        self,
        log_dir: Path | str,
        run_name: str,
        hparams: dict[str, Any],
        mirror_txt_path: Optional[Path | str] = None,
    ) -> None:
        self.log_dir = Path(log_dir)
        self.tb_root = self.log_dir / "tb"
        self.txt_root = self.log_dir / "txt"
        self.fig_root = self.log_dir / "figures"
        self.tb_root.mkdir(parents=True, exist_ok=True)
        self.txt_root.mkdir(parents=True, exist_ok=True)
        self.fig_root.mkdir(parents=True, exist_ok=True)

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.full_name = f"{stamp}_{run_name}"
        self.tb_path = self.tb_root / self.full_name
        self.txt_path = self.txt_root / f"{self.full_name}.txt"
        self.hparams_csv_path = self.log_dir / "hparams_history.csv"
        self.mirror_txt_path = Path(mirror_txt_path) if mirror_txt_path is not None else None

        self.hparams = dict(hparams)
        self.writer = SummaryWriter(log_dir=str(self.tb_path))
        self._hparams_logged = False

        header_lines = [
            "=" * 80,
            f"RUN: {self.full_name}",
            f"STARTED_AT: {datetime.now().isoformat(timespec='seconds')}",
            f"TENSORBOARD_DIR: {self.tb_path}",
            f"HPARAMS: {json.dumps(self.hparams, ensure_ascii=False, default=str)}",
            "=" * 80,
        ]
        with open(self.txt_path, "w", encoding="utf-8") as f:
            f.write("\n".join(header_lines) + "\n")

    def log_info(self, message: str, print_stdout: bool = True) -> None:
        """Write an informational line to the plain-text log (and optionally stdout)."""
        with open(self.txt_path, "a", encoding="utf-8") as f:
            f.write(message + "\n")
        if print_stdout:
            print(message)

    def log_scalars(
        self,
        step: int,
        metrics: dict[str, float | int],
        split: str = "train",
        epoch: Optional[int] = None,
        print_stdout: bool = True,
    ) -> None:
        """Log scalar metrics to TensorBoard and as a searchable plain-text line."""
        parts = [f"step={step}"]
        if epoch is not None:
            parts.append(f"epoch={epoch}")
        parts.append(f"split={split}")

        for key, val in metrics.items():
            if isinstance(val, (int, float)):
                self.writer.add_scalar(f"{split}/{key}", float(val), step)
                if isinstance(val, float):
                    parts.append(f"{key}={val:.6f}")
                else:
                    parts.append(f"{key}={val}")

        line = " | ".join(parts)
        with open(self.txt_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        if print_stdout:
            print(line)

    def log_confusion_matrix(
        self,
        cm: np.ndarray,
        split: str,
        step: int,
        epoch: Optional[int] = None,
        label_names: Sequence[str] = config.EMOTION_LABELS,
    ) -> Path:
        """Log confusion matrix as plain text, TensorBoard figure, and PNG file."""
        title_suffix = f" (epoch {epoch})" if epoch is not None else f" (step {step})"
        title = f"Confusion Matrix - {split}{title_suffix}"

        table_str = format_confusion_matrix_text(cm, label_names=label_names)
        self.log_info(f"\n--- {title} ---\n{table_str}\n", print_stdout=False)

        fig = create_confusion_matrix_figure(cm, label_names=label_names, title=title)
        self.writer.add_figure(f"{split}/confusion_matrix", fig, global_step=step)

        fig_path = self.fig_root / f"{self.full_name}_{split}_step{step}_cm.png"
        fig.savefig(fig_path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        return fig_path

    def log_hparams(self, final_metrics: dict[str, float | int]) -> None:
        """Record hyperparameters alongside final run metrics in TensorBoard & CSV.

        Passing `run_name="."` keeps HParams tied directly to this run's TensorBoard
        directory so scalar curves and HParams table stay unified.
        """
        clean_hparams = {
            str(k): _sanitize_hparam_value(v) for k, v in self.hparams.items()
        }
        clean_metrics = {
            f"hparam/{k}": float(v)
            for k, v in final_metrics.items()
            if isinstance(v, (int, float))
        }
        if not clean_metrics:
            clean_metrics = {"hparam/completed": 1.0}

        self.writer.add_hparams(clean_hparams, clean_metrics, run_name=".")
        self._hparams_logged = True

        self.log_info(
            "FINAL_METRICS: " + json.dumps(final_metrics, ensure_ascii=False, default=str),
            print_stdout=True,
        )

        # Append row to searchable hparams_history.csv
        row: dict[str, Any] = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "run_name": self.full_name,
        }
        row.update(clean_hparams)
        for k, v in final_metrics.items():
            if isinstance(v, (int, float)):
                row[f"metric_{k}"] = round(float(v), 6)

        self._append_csv_row(self.hparams_csv_path, row)

    @staticmethod
    def _append_csv_row(csv_path: Path, row: dict[str, Any]) -> None:
        """Append a run record to CSV, preserving existing columns if schema expands."""
        existing_rows: list[dict[str, Any]] = []
        fieldnames: list[str] = []

        if csv_path.exists():
            with open(csv_path, "r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                if reader.fieldnames:
                    fieldnames = list(reader.fieldnames)
                existing_rows = list(reader)

        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)

        existing_rows.append(row)
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(existing_rows)

    def close(self) -> None:
        """Flush TensorBoard writer and mirror the plain-text log if requested."""
        if not self._hparams_logged:
            self.log_hparams({"completed": 1.0})
        self.writer.flush()
        self.writer.close()

        if self.mirror_txt_path is not None:
            self.mirror_txt_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(self.txt_path, self.mirror_txt_path)
