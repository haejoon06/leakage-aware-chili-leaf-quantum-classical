from __future__ import annotations

import json
import math
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             f1_score, matthews_corrcoef, roc_auc_score, roc_curve)
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler, label_binarize
from sklearn.svm import SVC

from chili_jiko.utils import stable_hash, write_json
from .quantum import QSVCClassifier, VQCClassifier, circuit_complexity
from .quantum import noisy_vqc_probabilities


def load_bank(path: Path):
    bank = np.load(path, allow_pickle=True)
    return {key: bank[key] for key in bank.files}


def sample_few_shot(labels, splits, shot: int, seed: int, allowed=None):
    rng = np.random.default_rng(seed)
    allowed = sorted(np.unique(labels)) if allowed is None else list(allowed)
    chosen = []
    for label in allowed:
        indices = np.where((labels == label) & (splits == "train"))[0]
        if len(indices) < shot:
            raise RuntimeError(f"Only {len(indices)} train samples for {label}; requested {shot}")
        chosen.extend(rng.choice(indices, size=shot, replace=False).tolist())
    return np.asarray(sorted(chosen), dtype=int)


def fit_projection(features, train_idx, dimension):
    scaler = StandardScaler().fit(features[train_idx])
    train_scaled = scaler.transform(features[train_idx])
    pca = PCA(n_components=dimension, whiten=True, random_state=0).fit(train_scaled)
    return scaler, pca


def transform(features, scaler, pca):
    return pca.transform(scaler.transform(features)).astype(np.float64)


def make_model(name, dimension, depth, classes, cfg, seed):
    if name == "linear":
        return LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced", random_state=seed)
    if name == "rbf_svm":
        return SVC(C=3.0, gamma="scale", probability=True, class_weight="balanced", random_state=seed)
    if name == "matched_mlp":
        target = 3 * dimension * depth + dimension * classes + classes
        hidden = max(2, int((target - classes) / (dimension + classes + 1)))
        return MLPClassifier(hidden_layer_sizes=(hidden,), activation="tanh", alpha=1e-4,
                             learning_rate_init=0.01, max_iter=800, early_stopping=True,
                             validation_fraction=0.2, n_iter_no_change=25, random_state=seed)
    if name == "qsvc":
        return QSVCClassifier(qubits=dimension, depth=depth, C=1.0)
    if name == "vqc":
        return VQCClassifier(qubits=dimension, depth=depth,
                             epochs=int(cfg["classifiers"]["quantum_epochs"]),
                             learning_rate=float(cfg["classifiers"]["quantum_learning_rate"]),
                             patience=int(cfg["classifiers"]["quantum_patience"]), seed=seed)
    raise ValueError(name)


def align_probabilities(model, probabilities, all_classes):
    aligned = np.zeros((len(probabilities), len(all_classes)), dtype=float)
    lookup = {label: i for i, label in enumerate(all_classes)}
    for source, label in enumerate(model.classes_):
        # MLP targets are encoded to integers to avoid a scikit-learn 1.7
        # early-stopping bug that applies np.isnan to object/string labels.
        # Every few-shot task contains all configured classes, so the encoded
        # class index is also the destination probability column.
        if isinstance(label, (int, np.integer)):
            destination = int(label)
        else:
            destination = lookup[str(label)]
        aligned[:, destination] = probabilities[:, source]
    return aligned


def fit_labels_for_model(classifier, labels, classes):
    """Return numeric targets only for sklearn MLP early-stopping safety."""
    if classifier != "matched_mlp":
        return labels
    encoder = LabelEncoder().fit(list(classes))
    return encoder.transform(labels)


def ece_score(y_int, probs, bins=15):
    confidence = probs.max(axis=1); predicted = probs.argmax(axis=1)
    result = 0.0
    for low, high in zip(np.linspace(0, 1, bins + 1)[:-1], np.linspace(0, 1, bins + 1)[1:]):
        mask = (confidence > low) & (confidence <= high)
        if mask.any(): result += mask.mean() * abs((predicted[mask] == y_int[mask]).mean() - confidence[mask].mean())
    return float(result)


def closed_metrics(y, probs, classes):
    lookup = {label: i for i, label in enumerate(classes)}
    y_int = np.asarray([lookup[v] for v in y]); pred_int = probs.argmax(axis=1)
    one_hot = label_binarize(y_int, classes=np.arange(len(classes)))
    clipped = np.clip(probs, 1e-12, 1.0)
    return {
        "accuracy": float(accuracy_score(y_int, pred_int)),
        "balanced_accuracy": float(balanced_accuracy_score(y_int, pred_int)),
        "macro_f1": float(f1_score(y_int, pred_int, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_int, pred_int, average="weighted", zero_division=0)),
        "mcc": float(matthews_corrcoef(y_int, pred_int)),
        "macro_roc_auc": float(roc_auc_score(one_hot, probs, average="macro", multi_class="ovr")),
        "nll": float(-np.log(clipped[np.arange(len(y_int)), y_int]).mean()),
        "brier": float(np.square(probs - one_hot).sum(axis=1).mean()),
        "ece": ece_score(y_int, probs),
    }


def conformal_metrics(y_cal, p_cal, y_test, p_test, classes, alpha):
    lookup = {label: i for i, label in enumerate(classes)}
    cal_int = np.asarray([lookup[v] for v in y_cal]); test_int = np.asarray([lookup[v] for v in y_test])
    scores = 1.0 - p_cal[np.arange(len(cal_int)), cal_int]
    level = min(1.0, math.ceil((len(scores) + 1) * (1 - alpha)) / len(scores))
    threshold = float(np.quantile(scores, level, method="higher"))
    sets = (1.0 - p_test) <= threshold
    return {"alpha": alpha, "threshold": threshold,
            "coverage": float(sets[np.arange(len(test_int)), test_int].mean()),
            "average_set_size": float(sets.sum(axis=1).mean()),
            "empty_set_rate": float((sets.sum(axis=1) == 0).mean())}


def _indices_for_split(bank, split):
    return np.where(bank["split"] == split)[0]


def run_fewshot_task(bank_path: Path, output: Path, cfg: dict, classifier: str,
                     shot: int, seed: int, dimension: int, depth: int, test_enabled: bool = True) -> dict:
    if (output / "SUCCESS").exists():
        return json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=True)
    bank = load_bank(bank_path); labels = bank["label"].astype(str); splits = bank["split"].astype(str)
    classes = list(cfg["project"]["classes"])
    train_idx = sample_few_shot(labels, splits, shot, seed, classes)
    val_idx = _indices_for_split(bank, "val"); test_idx = _indices_for_split(bank, "test")
    scaler, pca = fit_projection(bank["features"], train_idx, dimension)
    x_train = transform(bank["features"][train_idx], scaler, pca)
    x_val = transform(bank["features"][val_idx], scaler, pca)
    x_test = transform(bank["features"][test_idx], scaler, pca) if test_enabled else None
    model = make_model(classifier, dimension, depth, len(classes), cfg, seed)
    started = time.perf_counter()
    if classifier == "vqc": model.fit(x_train, labels[train_idx], x_val, labels[val_idx])
    else: model.fit(x_train, fit_labels_for_model(classifier, labels[train_idx], classes))
    fit_seconds = time.perf_counter() - started
    val_prob = align_probabilities(model, model.predict_proba(x_val), classes)
    test_prob = align_probabilities(model, model.predict_proba(x_test), classes) if test_enabled else None
    metrics = {"task": "fewshot", "classifier": classifier, "shot": shot, "seed": seed,
               "dimension": dimension, "depth": depth, "fit_seconds": fit_seconds,
               "train_rows": len(train_idx), "validation_rows": len(val_idx), "test_rows": len(test_idx) if test_enabled else 0,
               "validation": closed_metrics(labels[val_idx], val_prob, classes),
               "test": closed_metrics(labels[test_idx], test_prob, classes) if test_enabled else None,
               "conformal": [conformal_metrics(labels[val_idx], val_prob, labels[test_idx], test_prob, classes, alpha)
                             for alpha in cfg["uncertainty"]["conformal_alpha"]] if test_enabled else [],
               "circuit": circuit_complexity(dimension, depth) if classifier in {"vqc", "qsvc"} else None,
               "projection_train_only": True}
    if test_enabled:
        pd.DataFrame({"image_id": bank["image_id"][test_idx], "label": labels[test_idx],
                      "prediction": np.asarray(classes)[test_prob.argmax(axis=1)],
                      **{f"p_{name}": test_prob[:, i] for i, name in enumerate(classes)}}).to_csv(output / "predictions.csv", index=False)
    with (output / "preprocessing.pkl").open("wb") as stream:
        pickle.dump({"scaler": scaler, "pca": pca, "classes": classes}, stream)
    if classifier == "vqc":
        import torch
        torch.save({"state_dict": model.network_.state_dict(), "qubits": dimension, "depth": depth,
                    "classes": model.classes_.tolist(), "history": model.history_}, output / "vqc_state.pt")
    else:
        with (output / "model.pkl").open("wb") as stream:
            pickle.dump(model, stream)
    write_json(output / "metrics.json", metrics)
    (output / "SUCCESS").write_text("SUCCESS\n", encoding="utf-8")
    return metrics


def _fpr95(y_unknown, score):
    fpr, tpr, _ = roc_curve(y_unknown, score)
    positions = np.where(tpr >= 0.95)[0]
    return float(fpr[positions[0]]) if len(positions) else 1.0


def _oscr(known_correct, known_score, unknown_score):
    thresholds = np.unique(np.concatenate([known_score, unknown_score]))
    ccr = np.asarray([(known_correct & (known_score >= t)).mean() for t in thresholds])
    fpr = np.asarray([(unknown_score >= t).mean() for t in thresholds])
    order = np.argsort(fpr)
    return float(np.trapezoid(ccr[order], fpr[order]))


def run_open_set_task(bank_path: Path, output: Path, cfg: dict, classifier: str,
                      unknown: str, seed: int, shot: int, dimension: int, depth: int) -> dict:
    if (output / "SUCCESS").exists(): return json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=True)
    bank = load_bank(bank_path); labels = bank["label"].astype(str); splits = bank["split"].astype(str)
    known = [x for x in cfg["project"]["classes"] if x != unknown]
    train_idx = sample_few_shot(labels, splits, shot, seed, known)
    val_idx = _indices_for_split(bank, "val"); test_idx = _indices_for_split(bank, "test")
    val_known = val_idx[labels[val_idx] != unknown]; test_known = test_idx[labels[test_idx] != unknown]
    scaler, pca = fit_projection(bank["features"], train_idx, dimension)
    tx = transform(bank["features"][train_idx], scaler, pca)
    vx = transform(bank["features"][val_known], scaler, pca)
    all_vx = transform(bank["features"][val_idx], scaler, pca)
    all_tx = transform(bank["features"][test_idx], scaler, pca)
    model = make_model(classifier, dimension, depth, len(known), cfg, seed)
    started = time.perf_counter()
    if classifier == "vqc": model.fit(tx, labels[train_idx], vx, labels[val_known])
    else: model.fit(tx, fit_labels_for_model(classifier, labels[train_idx], known))
    fit_seconds = time.perf_counter() - started
    val_prob = align_probabilities(model, model.predict_proba(all_vx), known)
    test_prob = align_probabilities(model, model.predict_proba(all_tx), known)
    val_unknown = (labels[val_idx] == unknown).astype(int); test_unknown = (labels[test_idx] == unknown).astype(int)
    val_score = 1.0 - val_prob.max(axis=1); test_score = 1.0 - test_prob.max(axis=1)
    candidates = np.unique(val_score); best = (-1.0, 0.5)
    for threshold in candidates:
        score = f1_score(val_unknown, val_score >= threshold, zero_division=0)
        if score > best[0]: best = (float(score), float(threshold))
    known_mask = test_unknown == 0
    lookup = {label: i for i, label in enumerate(known)}
    known_y = np.asarray([lookup[v] for v in labels[test_idx][known_mask]])
    known_correct = test_prob[known_mask].argmax(axis=1) == known_y
    metrics = {"task": "open_set", "classifier": classifier, "unknown": unknown, "seed": seed,
               "shot": shot, "dimension": dimension, "depth": depth, "fit_seconds": fit_seconds,
               "threshold_selected_on_validation": best[1], "validation_unknown_f1": best[0],
               "test_unknown_auroc": float(roc_auc_score(test_unknown, test_score)),
               "test_unknown_aupr": float(average_precision_score(test_unknown, test_score)),
               "test_fpr95": _fpr95(test_unknown, test_score),
               "test_unknown_f1": float(f1_score(test_unknown, test_score >= best[1], zero_division=0)),
               "test_oscr": _oscr(known_correct, 1.0 - test_score[known_mask], 1.0 - test_score[~known_mask]),
               "known_test_macro_f1": float(f1_score(known_y, test_prob[known_mask].argmax(axis=1), average="macro")),
               "circuit": circuit_complexity(dimension, depth) if classifier in {"vqc", "qsvc"} else None}
    pd.DataFrame({"image_id": bank["image_id"][test_idx], "label": labels[test_idx],
                  "is_unknown": test_unknown, "unknown_score": test_score,
                  "unknown_prediction": (test_score >= best[1]).astype(int)}).to_csv(output / "predictions.csv", index=False)
    write_json(output / "metrics.json", metrics); (output / "SUCCESS").write_text("SUCCESS\n", encoding="utf-8")
    return metrics


def run_noise_robustness(bank_path: Path, source_run: Path, output: Path, cfg: dict) -> dict:
    if (output / "SUCCESS").exists(): return json.loads((output / "summary.json").read_text(encoding="utf-8"))
    import torch
    output.mkdir(parents=True, exist_ok=True)
    with (source_run / "preprocessing.pkl").open("rb") as stream: prep = pickle.load(stream)
    saved = torch.load(source_run / "vqc_state.pt", map_location="cpu", weights_only=False)
    bank = load_bank(bank_path); mask = bank["split"].astype(str) == "test"
    x = transform(bank["features"][mask], prep["scaler"], prep["pca"])
    y = bank["label"].astype(str)[mask]; rows = []
    for index, variant in enumerate(cfg["study_design"]["noise_variants"]):
        started = time.perf_counter()
        probabilities = noisy_vqc_probabilities(x, saved["state_dict"], saved["qubits"], saved["depth"],
                                                len(prep["classes"]), shots=variant["shots"],
                                                depolarizing=float(variant["depolarizing"]),
                                                readout=float(variant["readout"]), seed=1000 + index)
        metric = closed_metrics(y, probabilities, prep["classes"])
        rows.append({"name": variant["name"], "shots": variant["shots"],
                     "depolarizing": variant["depolarizing"], "readout": variant["readout"],
                     "runtime_seconds": time.perf_counter() - started, **metric})
    frame = pd.DataFrame(rows); frame.to_csv(output / "noise_robustness.csv", index=False)
    summary = {"source_run": str(source_run), "rows": rows, "physical_noise_simulation": "default.mixed"}
    write_json(output / "summary.json", summary); (output / "SUCCESS").write_text("SUCCESS\n", encoding="utf-8")
    return summary
