from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)

from .utils import write_json


def expected_calibration_error(y_true: np.ndarray, probabilities: np.ndarray, bins: int = 15) -> float:
    confidence = probabilities.max(axis=1)
    prediction = probabilities.argmax(axis=1)
    correct = (prediction == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    result = 0.0
    for left, right in zip(edges[:-1], edges[1:]):
        mask = (confidence > left) & (confidence <= right if right < 1 else confidence <= right)
        if mask.any():
            result += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(result)


def multiclass_brier(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    one_hot = np.eye(probabilities.shape[1])[y_true]
    return float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))


def classification_metrics(y_true: np.ndarray, probabilities: np.ndarray, class_names: list[str], bins: int = 15) -> dict:
    prediction = probabilities.argmax(axis=1)
    labels = np.arange(len(class_names))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, prediction, labels=labels, zero_division=0
    )
    matrix = confusion_matrix(y_true, prediction, labels=labels)
    specificity = []
    for index in labels:
        tp = matrix[index, index]
        fn = matrix[index].sum() - tp
        fp = matrix[:, index].sum() - tp
        tn = matrix.sum() - tp - fn - fp
        specificity.append(float(tn / (tn + fp)) if tn + fp else 0.0)
    try:
        macro_auc = float(roc_auc_score(y_true, probabilities, multi_class="ovr", average="macro"))
    except ValueError:
        macro_auc = float("nan")
    return {
        "accuracy": float(accuracy_score(y_true, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, prediction)),
        "macro_f1": float(f1_score(y_true, prediction, average="macro")),
        "weighted_f1": float(f1_score(y_true, prediction, average="weighted")),
        "mcc": float(matthews_corrcoef(y_true, prediction)),
        "macro_roc_auc_ovr": macro_auc,
        "negative_log_likelihood": float(log_loss(y_true, probabilities, labels=labels)),
        "brier_score": multiclass_brier(y_true, probabilities),
        "expected_calibration_error": expected_calibration_error(y_true, probabilities, bins),
        "per_class": {
            class_names[i]: {
                "precision": float(precision[i]),
                "recall_sensitivity": float(recall[i]),
                "specificity": specificity[i],
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i in labels
        },
    }


def save_evaluation(
    output_dir: Path,
    image_ids: list[str],
    y_true: np.ndarray,
    probabilities: np.ndarray,
    class_names: list[str],
    bins: int = 15,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = classification_metrics(y_true, probabilities, class_names, bins)
    write_json(output_dir / "metrics.json", metrics)
    prediction = probabilities.argmax(axis=1)
    frame = pd.DataFrame({"image_id": image_ids, "y_true": y_true, "y_pred": prediction})
    for index, name in enumerate(class_names):
        frame[f"prob_{index}_{name}"] = probabilities[:, index]
    frame.to_csv(output_dir / "predictions.csv", index=False)
    matrix = confusion_matrix(y_true, prediction, labels=np.arange(len(class_names)))
    np.save(output_dir / "confusion_matrix.npy", matrix)
    for normalize, suffix in ((None, "absolute"), ("true", "normalized")):
        shown = confusion_matrix(y_true, prediction, labels=np.arange(len(class_names)), normalize=normalize)
        fig, ax = plt.subplots(figsize=(7.2, 6.0))
        sns.heatmap(shown, annot=True, fmt=".2f" if normalize else "d", cmap="Blues", cbar=False,
                    xticklabels=class_names, yticklabels=class_names, ax=ax)
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Label aktual")
        fig.tight_layout()
        fig.savefig(output_dir / f"confusion_matrix_{suffix}.png", dpi=220)
        plt.close(fig)
    return metrics


def bootstrap_difference(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    resamples: int,
    seed: int,
) -> dict:
    rng = np.random.default_rng(seed)
    values = []
    n = len(y_true)
    for _ in range(resamples):
        idx = rng.integers(0, n, n)
        values.append(
            f1_score(y_true[idx], pred_a[idx], average="macro")
            - f1_score(y_true[idx], pred_b[idx], average="macro")
        )
    values = np.asarray(values)
    return {
        "mean_difference": float(values.mean()),
        "ci95_low": float(np.quantile(values, 0.025)),
        "ci95_high": float(np.quantile(values, 0.975)),
        "p_a_not_better": float(np.mean(values <= 0.0)),
    }


def bootstrap_metric_ci(predictions: pd.DataFrame, metric: str, resamples: int, seed: int) -> dict:
    """Percentile bootstrap confidence interval over saved predictions."""
    if metric != "macro_f1":
        raise ValueError(f"Unsupported bootstrap metric: {metric}")
    y_true = predictions["y_true"].to_numpy(dtype=int)
    y_pred = predictions["y_pred"].to_numpy(dtype=int)
    rng = np.random.default_rng(seed)
    values = np.empty(resamples, dtype=float)
    for index in range(resamples):
        sample = rng.integers(0, len(y_true), len(y_true))
        values[index] = f1_score(y_true[sample], y_pred[sample], average="macro")
    return {
        "estimate": float(f1_score(y_true, y_pred, average="macro")),
        "ci95_low": float(np.quantile(values, 0.025)),
        "ci95_high": float(np.quantile(values, 0.975)),
        "resamples": int(resamples),
    }
