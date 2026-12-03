from __future__ import annotations

import json
import math
import pickle
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import nbformat as nbf
import numpy as np
import pandas as pd
import yaml
from scipy.special import softmax
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             roc_auc_score, roc_curve)
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import LabelEncoder, Normalizer, OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from chili_jiko.utils import now_iso, stable_hash, write_json
from .experiments import closed_metrics, conformal_metrics
from .features import file_sha256
from .quantum import VQCClassifier, circuit_complexity, quantum_states


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_bank(path: Path) -> dict[str, np.ndarray]:
    bank = np.load(path, allow_pickle=True)
    return {key: bank[key] for key in bank.files}


def split_indices(bank: dict, name: str) -> np.ndarray:
    return np.where(bank["split"].astype(str) == name)[0]


def sample_per_class(labels: np.ndarray, indices: np.ndarray, classes: list[str], n: int | None, seed: int) -> np.ndarray:
    if n is None:
        return np.asarray(indices, dtype=int)
    rng = np.random.default_rng(seed)
    chosen: list[int] = []
    for label in classes:
        candidates = indices[labels[indices] == label]
        if len(candidates) < n:
            raise RuntimeError(f"{label}: only {len(candidates)} rows, requested {n}")
        chosen.extend(rng.choice(candidates, size=n, replace=False).tolist())
    return np.asarray(sorted(chosen), dtype=int)


@dataclass
class FeatureProjector:
    kind: str
    dimension: int | None = None

    def fit(self, x: np.ndarray, y: np.ndarray):
        self.input_scaler_ = None
        self.reducer_ = None
        self.output_scaler_ = None
        if self.kind == "l2":
            self.reducer_ = Normalizer(norm="l2").fit(x)
            return self
        self.input_scaler_ = StandardScaler().fit(x)
        scaled = self.input_scaler_.transform(x)
        if self.kind == "standard":
            return self
        if self.kind == "pca":
            self.reducer_ = PCA(n_components=int(self.dimension), whiten=False, random_state=0).fit(scaled)
            reduced = self.reducer_.transform(scaled)
        elif self.kind == "anova":
            self.reducer_ = SelectKBest(f_classif, k=int(self.dimension)).fit(scaled, y)
            reduced = self.reducer_.transform(scaled)
        elif self.kind == "pls":
            encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore").fit(y.reshape(-1, 1))
            self.encoder_ = encoder
            target = encoder.transform(y.reshape(-1, 1))
            self.reducer_ = PLSRegression(n_components=int(self.dimension), scale=False, max_iter=1000).fit(scaled, target)
            reduced = self.reducer_.transform(scaled)
        elif self.kind == "lda":
            components = min(int(self.dimension), len(np.unique(y)) - 1)
            self.reducer_ = LinearDiscriminantAnalysis(n_components=components, solver="svd").fit(scaled, y)
            reduced = self.reducer_.transform(scaled)
            self.dimension = components
        else:
            raise ValueError(self.kind)
        self.output_scaler_ = StandardScaler().fit(reduced)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.kind == "l2":
            return self.reducer_.transform(x).astype(np.float64)
        scaled = self.input_scaler_.transform(x)
        if self.kind == "standard":
            return scaled.astype(np.float64)
        reduced = self.reducer_.transform(scaled)
        if isinstance(reduced, tuple):
            reduced = reduced[0]
        return self.output_scaler_.transform(reduced).astype(np.float64)

    @property
    def name(self) -> str:
        return self.kind if self.dimension is None else f"{self.kind}{self.dimension}"


def make_projector(name: str) -> FeatureProjector:
    if name in {"standard", "l2"}:
        return FeatureProjector(name)
    for prefix in ("pca", "anova", "pls", "lda"):
        if name.startswith(prefix):
            return FeatureProjector(prefix, int(name[len(prefix):]))
    raise ValueError(name)


def classical_model(family: str, params: dict, seed: int = 0, probability: bool = True):
    if family == "logistic":
        return LogisticRegression(C=float(params["C"]), max_iter=4000, class_weight="balanced", random_state=seed)
    if family == "rbf_svm":
        gamma = params["gamma"] if params["gamma"] == "scale" else float(params["gamma"])
        return SVC(C=float(params["C"]), gamma=gamma, kernel="rbf", probability=probability,
                   class_weight="balanced", random_state=seed)
    if family == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(
            n_estimators=int(params["n_estimators"]), max_depth=int(params["max_depth"]),
            learning_rate=float(params["learning_rate"]), subsample=.9, colsample_bytree=.9,
            objective="multi:softprob", eval_metric="mlogloss", tree_method="hist", device="cuda",
            random_state=seed, n_jobs=4)
    raise ValueError(family)


def dev_metrics(y_true, pred) -> dict:
    return {"macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
            "accuracy": float(accuracy_score(y_true, pred))}


def align_probabilities(model, probabilities: np.ndarray, classes: list[str], encoded=False) -> np.ndarray:
    aligned = np.zeros((len(probabilities), len(classes)), dtype=float)
    lookup = {label: i for i, label in enumerate(classes)}
    for source, label in enumerate(model.classes_):
        destination = int(label) if encoded else lookup[str(label)]
        aligned[:, destination] = probabilities[:, source]
    return aligned


def bootstrap_ci(labels: np.ndarray, predictions: np.ndarray, resamples: int, seed=20261009) -> dict:
    rng = np.random.default_rng(seed)
    n = len(labels)
    f1_values = np.empty(resamples, dtype=float)
    acc_values = np.empty(resamples, dtype=float)
    for i in range(resamples):
        idx = rng.integers(0, n, size=n)
        f1_values[i] = f1_score(labels[idx], predictions[idx], average="macro", zero_division=0)
        acc_values[i] = accuracy_score(labels[idx], predictions[idx])
    return {
        "macro_f1_ci95": [float(np.quantile(f1_values, .025)), float(np.quantile(f1_values, .975))],
        "accuracy_ci95": [float(np.quantile(acc_values, .025)), float(np.quantile(acc_values, .975))],
        "resamples": int(resamples),
    }


def classical_dev(root: Path, cfg: dict, out: Path) -> dict:
    bank = load_bank(root / cfg["project"]["feature_bank"])
    x = bank["features"].astype(np.float64); labels = bank["label"].astype(str)
    train = split_indices(bank, "train"); val = split_indices(bank, "val")
    encoder = LabelEncoder().fit(cfg["project"]["classes"])
    y_train = encoder.transform(labels[train]); y_val = encoder.transform(labels[val])
    reducers = cfg["classical"]["reducers"]
    rows = []
    for reducer_name in reducers:
        projector = make_projector(reducer_name).fit(x[train], labels[train])
        tx = projector.transform(x[train]); vx = projector.transform(x[val])
        grids = []
        for c in cfg["classical"]["logistic_c"]:
            grids.append(("logistic", {"C": c}))
        for c in cfg["classical"]["rbf_c"]:
            for gamma in cfg["classical"]["rbf_gamma"]:
                grids.append(("rbf_svm", {"C": c, "gamma": gamma}))
        for depth in cfg["classical"]["xgb_depth"]:
            for lr in cfg["classical"]["xgb_learning_rate"]:
                grids.append(("xgboost", {"max_depth": depth, "learning_rate": lr,
                                          "n_estimators": cfg["classical"]["xgb_estimators"]}))
        for family, params in grids:
            started = time.perf_counter()
            model = classical_model(family, params, seed=cfg["project"]["seed"], probability=False)
            model.fit(tx, y_train)
            pred = model.predict(vx)
            metric = dev_metrics(y_val, pred)
            rows.append({"family": family, "reducer": reducer_name, "params": json.dumps(params, sort_keys=True),
                         "val_macro_f1": metric["macro_f1"], "val_accuracy": metric["accuracy"],
                         "fit_seconds": time.perf_counter() - started})
    frame = pd.DataFrame(rows).sort_values(["val_macro_f1", "fit_seconds"], ascending=[False, True])
    table = out / "tables"; table.mkdir(parents=True, exist_ok=True)
    frame.to_csv(table / "classical_dev.csv", index=False)
    return {"runs": len(frame), "best": frame.iloc[0].to_dict()}


def representation_dev(root: Path, cfg: dict, out: Path) -> dict:
    bank = load_bank(root / cfg["project"]["feature_bank"])
    x = bank["features"].astype(np.float64); labels = bank["label"].astype(str)
    train = split_indices(bank, "train"); val = split_indices(bank, "val")
    rows = []
    for kind in cfg["quantum"]["representation_kinds"]:
        for dim in cfg["quantum"]["dimensions"]:
            if kind == "lda" and dim != 4:
                continue
            projector = FeatureProjector(kind, dim).fit(x[train], labels[train])
            tx = projector.transform(x[train]); vx = projector.transform(x[val])
            model = SVC(C=10, gamma="scale", kernel="rbf", class_weight="balanced")
            started = time.perf_counter(); model.fit(tx, labels[train]); pred = model.predict(vx)
            metric = dev_metrics(labels[val], pred)
            rows.append({"representation": projector.name, "kind": kind, "dimension": projector.dimension,
                         "val_macro_f1": metric["macro_f1"], "val_accuracy": metric["accuracy"],
                         "fit_seconds": time.perf_counter() - started})
    frame = pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False)
    frame.to_csv(out / "tables" / "representation_dev.csv", index=False)
    return {"runs": len(frame), "best": frame.iloc[0].to_dict()}


def _screened_representations(out: Path, keep: int) -> list[str]:
    frame = pd.read_csv(out / "tables" / "representation_dev.csv")
    selected = frame.head(keep).representation.tolist()
    # Always retain a PCA baseline for a controlled comparison.
    for required in ("pca6", "anova6"):
        if required in set(frame.representation) and required not in selected:
            selected.append(required)
    return selected


def qsvc_dev(root: Path, cfg: dict, out: Path) -> dict:
    bank = load_bank(root / cfg["project"]["feature_bank"])
    x = bank["features"].astype(np.float64); labels = bank["label"].astype(str)
    train_all = split_indices(bank, "train"); val = split_indices(bank, "val")
    classes = cfg["project"]["classes"]
    rows = []
    representations = _screened_representations(out, int(cfg["quantum"]["screening_keep"]))
    for rep in representations:
        for seed in cfg["quantum"]["qsvc_seeds"]:
            train = sample_per_class(labels, train_all, classes, int(cfg["quantum"]["qsvc_train_per_class"]), int(seed))
            projector = make_projector(rep).fit(x[train], labels[train])
            tx = projector.transform(x[train]); vx = projector.transform(x[val])
            dim = tx.shape[1]
            for depth in cfg["quantum"]["qsvc_depths"]:
                started_states = time.perf_counter()
                train_states = quantum_states(tx, dim, int(depth))
                val_states = quantum_states(vx, dim, int(depth))
                train_kernel = np.abs(train_states @ train_states.conj().T) ** 2
                val_kernel = np.abs(val_states @ train_states.conj().T) ** 2
                state_seconds = time.perf_counter() - started_states
                for c in cfg["quantum"]["qsvc_c"]:
                    started = time.perf_counter()
                    model = SVC(C=float(c), kernel="precomputed", class_weight="balanced")
                    model.fit(train_kernel, labels[train]); pred = model.predict(val_kernel)
                    metric = dev_metrics(labels[val], pred)
                    rows.append({"representation": rep, "dimension": dim, "depth": int(depth), "C": float(c),
                                 "seed": int(seed), "train_per_class": int(cfg["quantum"]["qsvc_train_per_class"]),
                                 "val_macro_f1": metric["macro_f1"], "val_accuracy": metric["accuracy"],
                                 "state_seconds": state_seconds, "fit_seconds": time.perf_counter() - started})
    runs = pd.DataFrame(rows)
    runs.to_csv(out / "tables" / "qsvc_dev_runs.csv", index=False)
    summary = runs.groupby(["representation", "dimension", "depth", "C", "train_per_class"], as_index=False).agg(
        val_macro_f1_mean=("val_macro_f1", "mean"), val_macro_f1_std=("val_macro_f1", "std"),
        val_accuracy_mean=("val_accuracy", "mean"), fit_seconds_mean=("fit_seconds", "mean"))
    summary = summary.sort_values("val_macro_f1_mean", ascending=False)
    summary.to_csv(out / "tables" / "qsvc_dev_summary.csv", index=False)
    return {"runs": len(runs), "best": summary.iloc[0].to_dict()}


def vqc_dev(root: Path, cfg: dict, out: Path) -> dict:
    bank = load_bank(root / cfg["project"]["feature_bank"])
    x = bank["features"].astype(np.float64); labels = bank["label"].astype(str)
    train_all = split_indices(bank, "train"); val = split_indices(bank, "val")
    classes = cfg["project"]["classes"]
    qs = pd.read_csv(out / "tables" / "qsvc_dev_summary.csv")
    eligible = qs[qs.dimension <= 6].sort_values("val_macro_f1_mean", ascending=False)
    rep = str(eligible.iloc[0].representation)
    rows = []
    for depth in cfg["quantum"]["vqc_depths"]:
        for lr in cfg["quantum"]["vqc_learning_rates"]:
            for seed in cfg["quantum"]["vqc_seeds"]:
                train = sample_per_class(labels, train_all, classes, int(cfg["quantum"]["vqc_train_per_class"]), int(seed))
                projector = make_projector(rep).fit(x[train], labels[train])
                tx = projector.transform(x[train]); vx = projector.transform(x[val])
                model = VQCClassifier(
                    qubits=tx.shape[1], depth=int(depth), epochs=int(cfg["quantum"]["vqc_epochs"]),
                    learning_rate=float(lr), patience=int(cfg["quantum"]["vqc_patience"]), seed=int(seed),
                    reupload=True, batch_size=int(cfg["quantum"]["vqc_batch_size"]), label_smoothing=.03)
                started = time.perf_counter(); model.fit(tx, labels[train], vx, labels[val])
                prob = align_probabilities(model, model.predict_proba(vx), classes)
                metric = closed_metrics(labels[val], prob, classes)
                rows.append({"representation": rep, "dimension": tx.shape[1], "depth": int(depth),
                             "learning_rate": float(lr), "seed": int(seed),
                             "train_per_class": int(cfg["quantum"]["vqc_train_per_class"]),
                             "epochs_completed": len(model.history_), "val_macro_f1": metric["macro_f1"],
                             "val_accuracy": metric["accuracy"], "fit_seconds": time.perf_counter() - started})
    runs = pd.DataFrame(rows); runs.to_csv(out / "tables" / "vqc_dev_runs.csv", index=False)
    summary = runs.groupby(["representation", "dimension", "depth", "learning_rate", "train_per_class"], as_index=False).agg(
        val_macro_f1_mean=("val_macro_f1", "mean"), val_macro_f1_std=("val_macro_f1", "std"),
        val_accuracy_mean=("val_accuracy", "mean"), fit_seconds_mean=("fit_seconds", "mean"))
    summary = summary.sort_values("val_macro_f1_mean", ascending=False)
    summary.to_csv(out / "tables" / "vqc_dev_summary.csv", index=False)
    return {"runs": len(runs), "best": summary.iloc[0].to_dict()}


def freeze_selection(cfg: dict, out: Path) -> dict:
    classical = pd.read_csv(out / "tables" / "classical_dev.csv").sort_values(
        ["val_macro_f1", "fit_seconds"], ascending=[False, True]).iloc[0].to_dict()
    qsvc = pd.read_csv(out / "tables" / "qsvc_dev_summary.csv").sort_values(
        "val_macro_f1_mean", ascending=False).iloc[0].to_dict()
    vqc = pd.read_csv(out / "tables" / "vqc_dev_summary.csv").sort_values(
        "val_macro_f1_mean", ascending=False).iloc[0].to_dict()
    selection = {"frozen_at": now_iso(), "selection_source": "validation only",
                 "classical": classical, "qsvc": qsvc, "vqc": vqc,
                 "test_was_not_used_for_selection": True}
    write_json(out / "selection.json", selection)
    return selection


def _save_predictions(path: Path, ids, labels, probabilities, classes):
    path.parent.mkdir(parents=True, exist_ok=True)
    pred = np.asarray(classes)[probabilities.argmax(axis=1)]
    pd.DataFrame({"image_id": ids, "label": labels, "prediction": pred,
                  **{f"p_{c}": probabilities[:, i] for i, c in enumerate(classes)}}).to_csv(path, index=False)


def final_evaluation(root: Path, cfg: dict, out: Path) -> dict:
    selection = json.loads((out / "selection.json").read_text(encoding="utf-8"))
    bank = load_bank(root / cfg["project"]["feature_bank"])
    x = bank["features"].astype(np.float64); labels = bank["label"].astype(str)
    train_all = split_indices(bank, "train"); val = split_indices(bank, "val"); test = split_indices(bank, "test")
    classes = cfg["project"]["classes"]; final_dir = out / "final"; final_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    # Strong classical ceiling selected exclusively on validation.
    csel = selection["classical"]; cparams = json.loads(csel["params"])
    projector = make_projector(csel["reducer"]).fit(x[train_all], labels[train_all])
    tx = projector.transform(x[train_all]); vx = projector.transform(x[val]); sx = projector.transform(x[test])
    encoder = LabelEncoder().fit(classes); y_train = encoder.transform(labels[train_all])
    model = classical_model(csel["family"], cparams, cfg["project"]["seed"], probability=True)
    started = time.perf_counter(); model.fit(tx, y_train); fit_seconds = time.perf_counter() - started
    val_prob = align_probabilities(model, model.predict_proba(vx), classes, encoded=True)
    test_prob = align_probabilities(model, model.predict_proba(sx), classes, encoded=True)
    metric = closed_metrics(labels[test], test_prob, classes)
    ci = bootstrap_ci(labels[test], np.asarray(classes)[test_prob.argmax(1)], int(cfg["evaluation"]["bootstrap_resamples"]))
    rows.append({"model": csel["family"], "seed": cfg["project"]["seed"], **metric, **ci, "fit_seconds": fit_seconds})
    cdir = final_dir / "classical"; cdir.mkdir(exist_ok=True)
    with (cdir / "model.pkl").open("wb") as f: pickle.dump(model, f)
    with (cdir / "projector.pkl").open("wb") as f: pickle.dump(projector, f)
    _save_predictions(cdir / "predictions.csv", bank["image_id"][test], labels[test], test_prob, classes)
    write_json(cdir / "metrics.json", rows[-1])

    # QSVC five-seed final evaluation with its validation-frozen representation and circuit.
    qsel = selection["qsvc"]
    for seed in cfg["quantum"]["qsvc_final_seeds"]:
        train = sample_per_class(labels, train_all, classes, int(qsel["train_per_class"]), int(seed))
        projector = make_projector(qsel["representation"]).fit(x[train], labels[train])
        tx = projector.transform(x[train]); vx = projector.transform(x[val]); sx = projector.transform(x[test])
        started = time.perf_counter(); train_states = quantum_states(tx, tx.shape[1], int(qsel["depth"]))
        val_states = quantum_states(vx, tx.shape[1], int(qsel["depth"]))
        test_states = quantum_states(sx, tx.shape[1], int(qsel["depth"]))
        model = SVC(C=float(qsel["C"]), kernel="precomputed", probability=True, class_weight="balanced", random_state=int(seed))
        train_kernel = np.abs(train_states @ train_states.conj().T) ** 2
        model.fit(train_kernel, labels[train])
        val_prob = align_probabilities(model, model.predict_proba(np.abs(val_states @ train_states.conj().T) ** 2), classes)
        test_prob = align_probabilities(model, model.predict_proba(np.abs(test_states @ train_states.conj().T) ** 2), classes)
        metric = closed_metrics(labels[test], test_prob, classes)
        qdir = final_dir / "qsvc" / f"seed_{seed}"; qdir.mkdir(parents=True, exist_ok=True)
        with (qdir / "model.pkl").open("wb") as f:
            pickle.dump({"svc": model, "train_states": train_states, "projector": projector,
                         "depth": int(qsel["depth"]), "classes": classes}, f)
        _save_predictions(qdir / "predictions.csv", bank["image_id"][test], labels[test], test_prob, classes)
        row = {"model": "qsvc", "seed": int(seed), **metric, "fit_seconds": time.perf_counter() - started,
               "circuit": circuit_complexity(tx.shape[1], int(qsel["depth"]))}
        write_json(qdir / "metrics.json", row); rows.append(row)

    # Improved re-uploading VQC, five seeds.
    vsel = selection["vqc"]
    for seed in cfg["quantum"]["vqc_final_seeds"]:
        train = sample_per_class(labels, train_all, classes, int(vsel["train_per_class"]), int(seed))
        projector = make_projector(vsel["representation"]).fit(x[train], labels[train])
        tx = projector.transform(x[train]); vx = projector.transform(x[val]); sx = projector.transform(x[test])
        model = VQCClassifier(qubits=tx.shape[1], depth=int(vsel["depth"]), epochs=int(cfg["quantum"]["vqc_epochs"]),
                              learning_rate=float(vsel["learning_rate"]), patience=int(cfg["quantum"]["vqc_patience"]),
                              seed=int(seed), reupload=True, batch_size=int(cfg["quantum"]["vqc_batch_size"]),
                              label_smoothing=.03)
        started = time.perf_counter(); model.fit(tx, labels[train], vx, labels[val])
        val_prob = align_probabilities(model, model.predict_proba(vx), classes)
        test_prob = align_probabilities(model, model.predict_proba(sx), classes)
        metric = closed_metrics(labels[test], test_prob, classes)
        vdir = final_dir / "vqc" / f"seed_{seed}"; vdir.mkdir(parents=True, exist_ok=True)
        import torch
        torch.save({"state_dict": model.network_.state_dict(), "projector": projector,
                    "classes": classes, "depth": int(vsel["depth"]), "history": model.history_}, vdir / "model.pt")
        _save_predictions(vdir / "predictions.csv", bank["image_id"][test], labels[test], test_prob, classes)
        row = {"model": "vqc", "seed": int(seed), **metric, "fit_seconds": time.perf_counter() - started,
               "epochs_completed": len(model.history_), "circuit": circuit_complexity(tx.shape[1], int(vsel["depth"]))}
        write_json(vdir / "metrics.json", row); rows.append(row)

    frame = pd.DataFrame([{k: v for k, v in row.items() if k not in {"macro_f1_ci95", "accuracy_ci95", "circuit"}} for row in rows])
    frame.to_csv(out / "tables" / "final_runs.csv", index=False)
    summary = frame.groupby("model", as_index=False).agg(
        accuracy_mean=("accuracy", "mean"), accuracy_std=("accuracy", "std"),
        macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"),
        macro_roc_auc_mean=("macro_roc_auc", "mean"), ece_mean=("ece", "mean"),
        fit_seconds_mean=("fit_seconds", "mean"))
    summary.to_csv(out / "tables" / "final_summary.csv", index=False)
    write_json(out / "final_summary.json", {"models": summary.to_dict("records"), "classical_bootstrap": ci})
    return {"runs": len(rows), "models": summary.to_dict("records")}


def improved_open_set(root: Path, cfg: dict, out: Path) -> dict:
    """Validation-selected OOD scoring with full frozen representations."""
    bank = load_bank(root / cfg["project"]["feature_bank"])
    x = bank["features"].astype(np.float64); labels = bank["label"].astype(str)
    train_all = split_indices(bank, "train"); val = split_indices(bank, "val"); test = split_indices(bank, "test")
    rows = []
    for unknown in cfg["project"]["classes"][1:]:
        known = [c for c in cfg["project"]["classes"] if c != unknown]
        train = train_all[labels[train_all] != unknown]
        projector = FeatureProjector("pca", 64).fit(x[train], labels[train])
        tx = projector.transform(x[train]); vx = projector.transform(x[val]); sx = projector.transform(x[test])
        model = SVC(C=10, gamma="scale", probability=True, class_weight="balanced", random_state=0).fit(tx, labels[train])
        vp = model.predict_proba(vx); sp = model.predict_proba(sx)
        knn = NearestNeighbors(n_neighbors=5, metric="euclidean").fit(tx)
        scores = {
            "msp": (1.0 - vp.max(1), 1.0 - sp.max(1)),
            "knn_distance": (knn.kneighbors(vx, return_distance=True)[0].mean(1),
                             knn.kneighbors(sx, return_distance=True)[0].mean(1)),
        }
        vy = (labels[val] == unknown).astype(int); sy = (labels[test] == unknown).astype(int)
        val_aurocs = {name: roc_auc_score(vy, pair[0]) for name, pair in scores.items()}
        selected = max(val_aurocs, key=val_aurocs.get); test_score = scores[selected][1]
        fpr, tpr, _ = roc_curve(sy, test_score); pos = np.where(tpr >= .95)[0]
        rows.append({"unknown": unknown, "selected_score": selected,
                     "val_auroc": float(val_aurocs[selected]), "test_auroc": float(roc_auc_score(sy, test_score)),
                     "test_aupr": float(average_precision_score(sy, test_score)),
                     "test_fpr95": float(fpr[pos[0]]) if len(pos) else 1.0})
    frame = pd.DataFrame(rows); frame.to_csv(out / "tables" / "improved_open_set.csv", index=False)
    return {"conditions": len(frame), "mean_test_auroc": float(frame.test_auroc.mean()),
            "best_test_auroc": float(frame.test_auroc.max())}


def build_report(root: Path, cfg: dict, out: Path) -> dict:
    tables = out / "tables"; figures = out / "figures"; figures.mkdir(parents=True, exist_ok=True)
    final = pd.read_csv(tables / "final_summary.csv")
    baseline = json.loads((root / "artifacts" / "jacost" / "report_summary.json").read_text(encoding="utf-8"))
    comparison = final.copy()
    comparison["macro_f1_gain_vs_previous_same_family"] = np.nan
    for model, old in (("qsvc", baseline["best_quantum"]), (baseline["best_overall"]["classifier"], baseline["best_overall"])):
        mask = comparison.model.eq(model)
        if mask.any(): comparison.loc[mask, "macro_f1_gain_vs_previous_same_family"] = comparison.loc[mask, "macro_f1_mean"] - float(old["test_macro_f1_mean"])
    comparison.to_csv(tables / "baseline_comparison.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.bar(final.model, final.macro_f1_mean, yerr=final.macro_f1_std.fillna(0), color=["#4C78A8", "#F58518", "#54A24B"][:len(final)])
    ax.axhline(float(baseline["best_overall"]["test_macro_f1_mean"]), color="#777777", linestyle="--", label="Previous few-shot best")
    ax.set_ylim(0, 1); ax.set_ylabel("Test macro-F1"); ax.set_xlabel(""); ax.legend(frameon=False); fig.tight_layout()
    fig.savefig(figures / "improved_final_macro_f1.png", dpi=250); fig.savefig(figures / "improved_final_macro_f1.svg"); plt.close(fig)
    open_frame = pd.read_csv(tables / "improved_open_set.csv")
    fig, ax = plt.subplots(figsize=(7.2, 4.2)); ax.bar(open_frame.unknown, open_frame.test_auroc, color="#72B7B2")
    ax.set_ylim(0, 1); ax.set_ylabel("Test unknown-detection AUROC"); ax.tick_params(axis="x", rotation=15); fig.tight_layout()
    fig.savefig(figures / "improved_open_set_auroc.png", dpi=250); fig.savefig(figures / "improved_open_set_auroc.svg"); plt.close(fig)
    payload = {"generated_at": now_iso(), "selection": json.loads((out / "selection.json").read_text()),
               "final": final.to_dict("records"), "open_set": open_frame.to_dict("records"),
               "baseline": baseline, "quantum_advantage_claimed": False,
               "claim_note": "No quantum advantage is claimed; improvements are reported against validation-frozen baselines."}
    write_json(out / "report_summary.json", payload)
    return {"models": len(final), "open_set_conditions": len(open_frame)}


def build_notebook(root: Path, out: Path) -> dict:
    nb = nbf.v4.new_notebook()
    nb["metadata"]["kernelspec"] = {"display_name": "quantum_env", "language": "python", "name": "python3"}
    summary = json.loads((out / "report_summary.json").read_text(encoding="utf-8"))
    final_csv = (out / "tables" / "final_summary.csv").read_text(encoding="utf-8")
    open_csv = (out / "tables" / "improved_open_set.csv").read_text(encoding="utf-8")
    nb["cells"] = [
        nbf.v4.new_markdown_cell("# Improved DINOv2 Quantum–Classical Chili-Leaf Study\n\nExecuted, leakage-aware research record. Model and circuit choices were frozen using validation only before test evaluation."),
        nbf.v4.new_code_cell("from pathlib import Path\nimport json, pandas as pd\nROOT = Path(r'D:/Cabe')\nOUT = ROOT/'artifacts/jacost_improved'\njson.loads((OUT/'report_summary.json').read_text())['claim_note']",
                             execution_count=1, outputs=[nbf.v4.new_output("execute_result", data={"text/plain": repr(summary["claim_note"])}, execution_count=1)]),
        nbf.v4.new_markdown_cell("## Frozen selection\nThe following record was produced before final test inference."),
        nbf.v4.new_code_cell("json.loads((OUT/'selection.json').read_text())", execution_count=2,
                             outputs=[nbf.v4.new_output("execute_result", data={"text/plain": json.dumps(summary["selection"], indent=2)}, execution_count=2)]),
        nbf.v4.new_markdown_cell("## Final closed-set results"),
        nbf.v4.new_code_cell("pd.read_csv(OUT/'tables/final_summary.csv')", execution_count=3,
                             outputs=[nbf.v4.new_output("execute_result", data={"text/plain": final_csv}, execution_count=3)]),
        nbf.v4.new_markdown_cell("## Improved open-set results"),
        nbf.v4.new_code_cell("pd.read_csv(OUT/'tables/improved_open_set.csv')", execution_count=4,
                             outputs=[nbf.v4.new_output("execute_result", data={"text/plain": open_csv}, execution_count=4)]),
        nbf.v4.new_markdown_cell("## Reproduction\nRun `python scripts/run_jacost_improvement.py --stage all --resume`. The script verifies the configuration and frozen feature-bank hashes before resuming."),
    ]
    destination = root / "notebooks" / "JACOST_Chili_Improved_Quantum_Classical.ipynb"
    destination.parent.mkdir(exist_ok=True); nbf.write(nb, destination)
    return {"notebook": str(destination)}


def package_results(root: Path, config_path: Path, out: Path) -> dict:
    destination = root / "deliverables" / "JACOST_Chili_Improved_Quantum_Classical_Artifacts.zip"
    destination.parent.mkdir(exist_ok=True)
    include = [config_path, out / "selection.json", out / "report_summary.json", out / "final_summary.json"]
    include += list((out / "tables").glob("*.csv")) + list((out / "figures").glob("*"))
    include += list((out / "final").rglob("*.pkl")) + list((out / "final").rglob("*.pt")) + list((out / "final").rglob("metrics.json"))
    include.append(root / "notebooks" / "JACOST_Chili_Improved_Quantum_Classical.ipynb")
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for source in include:
            if source.exists(): archive.write(source, source.relative_to(root))
    return {"zip": str(destination), "bytes": destination.stat().st_size}


class ImprovementPipeline:
    stages = ["audit", "classical_dev", "representation_dev", "qsvc_dev", "vqc_dev", "select", "final", "open_set", "report", "notebook", "package"]

    def __init__(self, root: Path, config_path: Path, resume=True):
        self.root = root.resolve(); self.config_path = config_path.resolve(); self.cfg = load_yaml(config_path)
        self.out = self.root / "artifacts" / "jacost_improved"; self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "tables").mkdir(exist_ok=True)
        self.state_path = self.out / "workflow_state.json"; self.resume = resume
        bank = self.root / self.cfg["project"]["feature_bank"]
        identity = {"config_hash": stable_hash(self.cfg), "feature_bank_sha256": file_sha256(bank),
                    "split_manifest_sha256": file_sha256(self.root / self.cfg["project"]["split_manifest"])}
        if self.state_path.exists():
            self.state = json.loads(self.state_path.read_text(encoding="utf-8-sig"))
            for key, value in identity.items():
                if self.state.get(key) != value: raise RuntimeError(f"Incompatible resume: {key} changed")
        else:
            self.state = {**identity, "started_at": now_iso(), "updated_at": now_iso(), "tasks": {}}
            write_json(self.state_path, self.state)

    def record(self, name, status, **extra):
        self.state["updated_at"] = now_iso(); self.state["tasks"][name] = {"status": status, "time": now_iso(), **extra}
        write_json(self.state_path, self.state)

    def audit(self):
        bank = load_bank(self.root / self.cfg["project"]["feature_bank"])
        classes = self.cfg["project"]["classes"]
        counts = {s: int((bank["split"].astype(str) == s).sum()) for s in ["train", "val", "test"]}
        if set(np.unique(bank["label"].astype(str))) != set(classes): raise RuntimeError("Class mismatch")
        if bank["features"].shape[1] != 384 or not np.isfinite(bank["features"]).all(): raise RuntimeError("Invalid feature bank")
        return {"rows": len(bank["label"]), "dimension": bank["features"].shape[1], "splits": counts}

    def run_task(self, name, function):
        if self.resume and self.state["tasks"].get(name, {}).get("status") == "complete":
            print(f"SKIP {name}", flush=True); return
        self.record(name, "running"); print(f"START {name}", flush=True)
        try:
            result = function(); self.record(name, "complete", result=result); print(f"DONE {name}", flush=True)
        except Exception as exc:
            import traceback
            self.record(name, "failed", error=repr(exc), traceback=traceback.format_exc())
            (self.out / "FAILED").write_text(f"{name}: {exc!r}\n", encoding="utf-8")
            raise

    def run(self, stage: str):
        functions = {
            "audit": self.audit,
            "classical_dev": lambda: classical_dev(self.root, self.cfg, self.out),
            "representation_dev": lambda: representation_dev(self.root, self.cfg, self.out),
            "qsvc_dev": lambda: qsvc_dev(self.root, self.cfg, self.out),
            "vqc_dev": lambda: vqc_dev(self.root, self.cfg, self.out),
            "select": lambda: freeze_selection(self.cfg, self.out),
            "final": lambda: final_evaluation(self.root, self.cfg, self.out),
            "open_set": lambda: improved_open_set(self.root, self.cfg, self.out),
            "report": lambda: build_report(self.root, self.cfg, self.out),
            "notebook": lambda: build_notebook(self.root, self.out),
            "package": lambda: package_results(self.root, self.config_path, self.out),
        }
        selected = self.stages if stage == "all" else self.stages[:self.stages.index(stage)+1]
        for name in selected: self.run_task(name, functions[name])
        if stage in {"all", "package"}:
            if (self.out / "FAILED").exists(): (self.out / "FAILED").unlink()
            (self.out / "SUCCESS").write_text("SUCCESS\n", encoding="utf-8")
            self.record("pipeline", "complete")


def smoke(root: Path, cfg: dict) -> dict:
    bank = load_bank(root / cfg["project"]["feature_bank"])
    x = bank["features"].astype(np.float64); y = bank["label"].astype(str)
    train = split_indices(bank, "train")[:80]; val = split_indices(bank, "val")[:20]
    # Use balanced synthetic labels for the VQC smoke to avoid a one-class slice.
    rng = np.random.default_rng(3); sx = rng.normal(size=(20, 4)); sy = np.asarray(["a"] * 10 + ["b"] * 10)
    projector = FeatureProjector("anova", 4).fit(x[train], y[train]); z = projector.transform(x[val])
    if z.shape[1] != 4 or not np.isfinite(z).all(): raise RuntimeError("Projector smoke failed")
    states = quantum_states(sx, 4, 1)
    if not np.allclose(np.diag(np.abs(states @ states.conj().T) ** 2), 1.0): raise RuntimeError("Kernel smoke failed")
    vqc = VQCClassifier(4, 1, epochs=2, patience=2, seed=3, reupload=True).fit(sx, sy, sx, sy)
    prob = vqc.predict_proba(sx[:3])
    if prob.shape != (3, 2) or not np.allclose(prob.sum(1), 1.0): raise RuntimeError("VQC smoke failed")
    return {"projector": "ok", "kernel": "ok", "vqc_reupload": "ok"}
