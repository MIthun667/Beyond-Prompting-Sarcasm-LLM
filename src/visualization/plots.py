from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

from src.utils.io import ensure_dir


plt.style.use("ggplot")


def _save(fig: plt.Figure, out_base: str) -> None:
    path = Path(out_base)
    ensure_dir(path.parent)
    fig.tight_layout()
    fig.savefig(f"{out_base}.png", dpi=300)
    fig.savefig(f"{out_base}.pdf")
    plt.close(fig)


def performance_bar(df: pd.DataFrame, x_col: str, y_col: str, title: str, out_base: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(df[x_col], df[y_col], color="#1f77b4")
    ax.set_title(title)
    ax.set_ylabel(y_col)
    ax.tick_params(axis="x", rotation=45)
    _save(fig, out_base)


def sarcastic_f1_chart(df: pd.DataFrame, x_col: str, out_base: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(df[x_col], df["f1_sarcastic"], color="#ff7f0e")
    ax.set_title("Sarcastic F1 Comparison")
    ax.set_ylabel("F1_sarcastic")
    ax.tick_params(axis="x", rotation=45)
    _save(fig, out_base)


def risk_coverage_curve(df: pd.DataFrame, out_base: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(df["coverage"], df["risk"], marker="o", color="#d62728")
    ax.set_xlabel("Coverage")
    ax.set_ylabel("Risk")
    ax.set_title("Risk-Coverage Curve")
    _save(fig, out_base)


def confidence_histogram(df: pd.DataFrame, out_base: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    correct = df[df["pred_label"] == df["label"]]["confidence_score"]
    incorrect = df[df["pred_label"] != df["label"]]["confidence_score"]
    ax.hist(correct, bins=20, alpha=0.7, label="Correct", color="#2ca02c")
    ax.hist(incorrect, bins=20, alpha=0.7, label="Incorrect", color="#ff7f0e")
    ax.legend()
    ax.set_title("Confidence Histogram")
    _save(fig, out_base)


def reliability_diagram(y_true: list[int], y_prob: list[float], out_base: str, n_bins: int = 10) -> None:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    accs = []
    confs = []
    for i in range(n_bins):
        mask = (np.array(y_prob) >= bins[i]) & (np.array(y_prob) < bins[i + 1] if i < n_bins - 1 else np.array(y_prob) <= bins[i + 1])
        if mask.any():
            accs.append(np.array(y_true)[mask].mean())
            confs.append(np.array(y_prob)[mask].mean())
        else:
            accs.append(0.0)
            confs.append((bins[i] + bins[i + 1]) / 2.0)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="black")
    ax.plot(confs, accs, marker="o", color="#1f77b4")
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title("Reliability Diagram")
    _save(fig, out_base)


def entropy_distribution(df: pd.DataFrame, out_base: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(df["entropy"], bins=20, color="#9467bd", alpha=0.8)
    ax.set_title("Predictive Entropy Distribution")
    _save(fig, out_base)


def transfer_chart(df: pd.DataFrame, out_base: str) -> None:
    performance_bar(df, "transfer", "macro_f1", "Cross-Dataset Transfer", out_base)


def confusion(df: pd.DataFrame, out_base: str) -> None:
    fig, ax = plt.subplots(figsize=(5, 5))
    cm = confusion_matrix(df["label"], df["pred_label"], labels=[0, 1])
    ConfusionMatrixDisplay(cm, display_labels=["NOT_SARCASTIC", "SARCASTIC"]).plot(ax=ax, colorbar=False)
    ax.set_title("Confusion Matrix")
    _save(fig, out_base)


def uncertainty_accuracy_scatter(df: pd.DataFrame, out_base: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    correctness = (df["pred_label"] == df["label"]).astype(int)
    ax.scatter(df["entropy"], correctness, alpha=0.6, color="#17becf")
    ax.set_xlabel("Entropy")
    ax.set_ylabel("Correct")
    ax.set_title("Uncertainty vs Accuracy")
    _save(fig, out_base)


def per_class_prf_chart(df: pd.DataFrame, out_base: str) -> None:
    labels = ["NOT_SARCASTIC", "SARCASTIC"]
    metrics = {"precision": [], "recall": [], "f1": []}
    for label in [0, 1]:
        tp = ((df["label"] == label) & (df["pred_label"] == label)).sum()
        fp = ((df["label"] != label) & (df["pred_label"] == label)).sum()
        fn = ((df["label"] == label) & (df["pred_label"] != label)).sum()
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        metrics["precision"].append(precision)
        metrics["recall"].append(recall)
        metrics["f1"].append(f1)
    x = np.arange(len(labels))
    width = 0.25
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width, metrics["precision"], width=width, label="Precision")
    ax.bar(x, metrics["recall"], width=width, label="Recall")
    ax.bar(x + width, metrics["f1"], width=width, label="F1")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.set_title("Per-Class Precision/Recall/F1")
    _save(fig, out_base)


def placeholder_figure(title: str, note: str, out_base: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.axis("off")
    ax.text(0.5, 0.65, title, ha="center", va="center", fontsize=16, fontweight="bold")
    ax.text(0.5, 0.4, note, ha="center", va="center", fontsize=11, wrap=True)
    _save(fig, out_base)
