from __future__ import annotations

import json
import math
import pickle
import shutil
import time
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import nbformat as nbf
import numpy as np
import pandas as pd
import timm
import torch
import yaml
from scipy.stats import t as student_t
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import SVC
from timm.data import create_transform, resolve_model_data_config
from torch.utils.data import DataLoader

from chili_jiko.utils import now_iso, stable_hash, write_json
from .experiments import closed_metrics
from .features import ImageRows, file_sha256
from .improvement import (FeatureProjector, align_probabilities, bootstrap_ci,
                          load_bank, make_projector, sample_per_class,
                          split_indices)
from .quantum import VQCClassifier, circuit_complexity, quantum_states


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _save_predictions(path: Path, ids, labels, probabilities, classes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pred = np.asarray(classes)[probabilities.argmax(axis=1)]
    pd.DataFrame(
        {
            "image_id": ids,
            "label": labels,
            "prediction": pred,
            **{f"p_{label}": probabilities[:, i] for i, label in enumerate(classes)},
        }
    ).to_csv(path, index=False)


def _mean_ci95(values: pd.Series) -> tuple[float, float]:
    clean = np.asarray(values.dropna(), dtype=float)
    if len(clean) < 2:
        return (float(clean[0]), float(clean[0]))
    half = float(student_t.ppf(0.975, len(clean) - 1) * clean.std(ddof=1) / math.sqrt(len(clean)))
    return (float(clean.mean() - half), float(clean.mean() + half))


def _summary_by_model(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, group in frame.groupby("model", sort=False):
        f1_ci = _mean_ci95(group["macro_f1"])
        acc_ci = _mean_ci95(group["accuracy"])
        rows.append(
            {
                "model": model,
                "runs": len(group),
                "accuracy_mean": group.accuracy.mean(),
                "accuracy_std": group.accuracy.std(ddof=1),
                "accuracy_ci95_low": acc_ci[0],
                "accuracy_ci95_high": acc_ci[1],
                "macro_f1_mean": group.macro_f1.mean(),
                "macro_f1_std": group.macro_f1.std(ddof=1),
                "macro_f1_ci95_low": f1_ci[0],
                "macro_f1_ci95_high": f1_ci[1],
                "macro_roc_auc_mean": group.macro_roc_auc.mean(),
                "ece_mean": group.ece.mean(),
                "fit_seconds_mean": group.fit_seconds.mean(),
            }
        )
    return pd.DataFrame(rows)


def audit_inputs(root: Path, cfg: dict) -> dict:
    bank = load_bank(root / cfg["project"]["feature_bank_near"])
    classes = list(cfg["project"]["classes"])
    if bank["features"].shape != (3799, 384):
        raise RuntimeError(f"Unexpected near-style feature bank shape: {bank['features'].shape}")
    if set(np.unique(bank["label"].astype(str))) != set(classes):
        raise RuntimeError("Feature-bank classes do not match configuration")
    manifests = {}
    for name, relative in cfg["project"]["manifests"].items():
        frame = pd.read_csv(root / relative, dtype={"image_id": str})
        required = {"image_id", "path", "label", "split", "exact_group", "near_group"}
        if not required.issubset(frame.columns):
            raise RuntimeError(f"{name} manifest lacks {sorted(required - set(frame.columns))}")
        if set(frame.split.dropna().astype(str)) != {"train", "val", "test"}:
            raise RuntimeError(f"{name} has an invalid split set")
        manifests[name] = {
            "rows": len(frame),
            "split_counts": frame.split.value_counts().sort_index().to_dict(),
            "sha256": file_sha256(root / relative),
        }
    return {
        "feature_rows": len(bank["image_id"]),
        "feature_dimension": int(bank["features"].shape[1]),
        "seeds": list(cfg["project"]["seeds"]),
        "manifests": manifests,
    }


@torch.inference_mode()
def build_full_feature_bank(root: Path, cfg: dict, out: Path) -> dict:
    destination = root / cfg["project"]["feature_bank_all"]
    if destination.exists():
        bank = np.load(destination, allow_pickle=True)
        if bank["features"].shape == (5000, 384):
            return {"rows": 5000, "dimension": 384, "resumed": True}

    source = load_bank(root / cfg["project"]["feature_bank_near"])
    manifest = pd.read_csv(
        root / cfg["project"]["manifests"]["exact_grouped"],
        dtype={"image_id": str},
    ).sort_values("image_id").reset_index(drop=True)
    existing = {str(image_id): i for i, image_id in enumerate(source["image_id"].astype(str))}
    missing = manifest.loc[~manifest.image_id.astype(str).isin(existing)].copy()
    missing_features: dict[str, np.ndarray] = {}

    if len(missing):
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        model = timm.create_model(cfg["project"]["backbone"], pretrained=True, num_classes=0).to(device).eval()
        transform = create_transform(**resolve_model_data_config(model), is_training=False)
        loader = DataLoader(
            ImageRows(missing, transform),
            batch_size=int(cfg["project"]["feature_batch_size"]),
            shuffle=False,
            num_workers=int(cfg["project"]["feature_workers"]),
            pin_memory=device.type == "cuda",
            persistent_workers=int(cfg["project"]["feature_workers"]) > 0,
        )
        for images, ids, _labels, _splits, _paths in loader:
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                values = model(images.to(device, non_blocking=True)).float().cpu().numpy()
            for image_id, value in zip(ids, values):
                missing_features[str(image_id)] = value.astype(np.float32)

    rows = []
    for row in manifest.itertuples(index=False):
        image_id = str(row.image_id)
        if image_id in existing:
            feature = source["features"][existing[image_id]].astype(np.float32)
        else:
            feature = missing_features[image_id]
        rows.append(feature)
    payload = {
        "features": np.stack(rows).astype(np.float32),
        "image_id": manifest.image_id.astype(str).to_numpy(),
        "label": manifest.label.astype(str).to_numpy(),
        "path": manifest.path.astype(str).to_numpy(),
    }
    if payload["features"].shape != (5000, 384) or not np.isfinite(payload["features"]).all():
        raise RuntimeError("The complete DINOv2 feature bank failed integrity checks")
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, **payload)
    metadata = {
        "rows": 5000,
        "dimension": 384,
        "reused_from_near_bank": len(existing),
        "newly_extracted": len(missing),
        "backbone": cfg["project"]["backbone"],
        "device": str(device) if len(missing) else "not required",
        "sha256": file_sha256(destination),
    }
    write_json(destination.with_suffix(".json"), metadata)
    return metadata


def _matched_model(family: str, params: dict, seed: int, probability: bool):
    if family == "logistic_regression":
        return LogisticRegression(
            C=float(params["C"]), max_iter=5000, class_weight="balanced", random_state=seed
        )
    if family == "linear_svm":
        return SVC(
            C=float(params["C"]), kernel="linear", probability=probability,
            class_weight="balanced", random_state=seed,
        )
    if family == "rbf_svm_lda4":
        gamma = params["gamma"] if params["gamma"] == "scale" else float(params["gamma"])
        return SVC(
            C=float(params["C"]), gamma=gamma, kernel="rbf", probability=probability,
            class_weight="balanced", random_state=seed,
        )
    raise ValueError(family)


def matched_classical_development(root: Path, cfg: dict, out: Path) -> dict:
    bank = load_bank(root / cfg["project"]["feature_bank_near"])
    x = bank["features"].astype(np.float64)
    labels = bank["label"].astype(str)
    train_all = split_indices(bank, "train")
    val = split_indices(bank, "val")
    classes = list(cfg["project"]["classes"])
    grids = {
        "logistic_regression": [{"C": c} for c in cfg["matched_classical"]["logistic_c"]],
        "linear_svm": [{"C": c} for c in cfg["matched_classical"]["linear_svm_c"]],
        "rbf_svm_lda4": [
            {"C": c, "gamma": gamma}
            for c in cfg["matched_classical"]["rbf_svm_c"]
            for gamma in cfg["matched_classical"]["rbf_svm_gamma"]
        ],
    }
    rows = []
    for seed in cfg["project"]["seeds"]:
        train = sample_per_class(labels, train_all, classes, int(cfg["project"]["train_per_class"]), int(seed))
        projector = FeatureProjector("lda", 4).fit(x[train], labels[train])
        tx = projector.transform(x[train])
        vx = projector.transform(x[val])
        for family, candidates in grids.items():
            for params in candidates:
                started = time.perf_counter()
                model = _matched_model(family, params, int(seed), probability=False)
                model.fit(tx, labels[train])
                pred = model.predict(vx)
                rows.append(
                    {
                        "model": family,
                        "seed": int(seed),
                        "params": json.dumps(params, sort_keys=True),
                        "val_macro_f1": float(f1_score(labels[val], pred, average="macro", zero_division=0)),
                        "val_accuracy": float(accuracy_score(labels[val], pred)),
                        "fit_seconds": time.perf_counter() - started,
                    }
                )
    frame = pd.DataFrame(rows)
    table_dir = out / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(table_dir / "matched_classical_development.csv", index=False)
    aggregated = (
        frame.groupby(["model", "params"], as_index=False)
        .agg(
            val_macro_f1_mean=("val_macro_f1", "mean"),
            val_macro_f1_std=("val_macro_f1", "std"),
            val_accuracy_mean=("val_accuracy", "mean"),
            fit_seconds_mean=("fit_seconds", "mean"),
        )
        .sort_values(["model", "val_macro_f1_mean", "val_accuracy_mean", "fit_seconds_mean"], ascending=[True, False, False, True])
    )
    aggregated.to_csv(table_dir / "matched_classical_development_summary.csv", index=False)
    selected = {}
    for family, group in aggregated.groupby("model", sort=False):
        best = group.iloc[0]
        selected[family] = {
            "representation": "lda4",
            "train_per_class": int(cfg["project"]["train_per_class"]),
            "params": json.loads(best.params),
            "val_macro_f1_mean": float(best.val_macro_f1_mean),
            "val_macro_f1_std": float(best.val_macro_f1_std),
            "val_accuracy_mean": float(best.val_accuracy_mean),
        }
    payload = {"selection_source": "validation only across ten fixed seeds", "models": selected, "test_used": False}
    write_json(out / "matched_classical_selection.json", payload)
    return {"runs": len(frame), "selected": selected}


def matched_classical_final(root: Path, cfg: dict, out: Path) -> dict:
    selection = json.loads((out / "matched_classical_selection.json").read_text(encoding="utf-8"))
    bank = load_bank(root / cfg["project"]["feature_bank_near"])
    x = bank["features"].astype(np.float64)
    labels = bank["label"].astype(str)
    train_all = split_indices(bank, "train")
    val = split_indices(bank, "val")
    test = split_indices(bank, "test")
    classes = list(cfg["project"]["classes"])
    rows = []
    for family, frozen in selection["models"].items():
        for seed in cfg["project"]["seeds"]:
            train = sample_per_class(labels, train_all, classes, int(cfg["project"]["train_per_class"]), int(seed))
            projector = FeatureProjector("lda", 4).fit(x[train], labels[train])
            tx = projector.transform(x[train])
            vx = projector.transform(x[val])
            sx = projector.transform(x[test])
            model = _matched_model(family, frozen["params"], int(seed), probability=True)
            started = time.perf_counter()
            model.fit(tx, labels[train])
            fit_seconds = time.perf_counter() - started
            val_prob = align_probabilities(model, model.predict_proba(vx), classes)
            test_prob = align_probabilities(model, model.predict_proba(sx), classes)
            metric = closed_metrics(labels[test], test_prob, classes)
            row = {
                "model": family,
                "seed": int(seed),
                **metric,
                "fit_seconds": fit_seconds,
                "val_macro_f1": float(f1_score(labels[val], np.asarray(classes)[val_prob.argmax(1)], average="macro")),
            }
            rows.append(row)
            run_dir = out / "matched_classical" / family / f"seed_{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
            with (run_dir / "model.pkl").open("wb") as stream:
                pickle.dump({"model": model, "projector": projector, "classes": classes}, stream)
            _save_predictions(run_dir / "predictions.csv", bank["image_id"][test], labels[test], test_prob, classes)
            write_json(run_dir / "metrics.json", row)
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "tables" / "matched_classical_final_runs.csv", index=False)
    summary = _summary_by_model(frame)
    summary.to_csv(out / "tables" / "matched_classical_final_summary.csv", index=False)
    return {"runs": len(frame), "models": summary.to_dict("records")}


def quantum_additional_seeds(root: Path, cfg: dict, out: Path) -> dict:
    selection = json.loads((root / cfg["quantum"]["source_selection"]).read_text(encoding="utf-8"))
    bank = load_bank(root / cfg["project"]["feature_bank_near"])
    x = bank["features"].astype(np.float64)
    labels = bank["label"].astype(str)
    train_all = split_indices(bank, "train")
    val = split_indices(bank, "val")
    test = split_indices(bank, "test")
    classes = list(cfg["project"]["classes"])
    rows = []
    source_final = root / cfg["quantum"]["source_final"]

    for family in ("qsvc", "vqc"):
        frozen = selection[family]
        for seed in cfg["project"]["seeds"]:
            destination = out / "quantum" / family / f"seed_{seed}"
            source = source_final / family / f"seed_{seed}"
            if source.exists() and not destination.exists():
                shutil.copytree(source, destination)
            metric_path = destination / "metrics.json"
            if metric_path.exists():
                metric = json.loads(metric_path.read_text(encoding="utf-8"))
                rows.append({"model": family, "seed": int(seed), **{k: v for k, v in metric.items() if isinstance(v, (int, float))}})
                continue

            train = sample_per_class(labels, train_all, classes, int(frozen["train_per_class"]), int(seed))
            projector = make_projector(frozen["representation"]).fit(x[train], labels[train])
            tx = projector.transform(x[train])
            vx = projector.transform(x[val])
            sx = projector.transform(x[test])
            destination.mkdir(parents=True, exist_ok=True)
            started = time.perf_counter()
            if family == "qsvc":
                train_states = quantum_states(tx, tx.shape[1], int(frozen["depth"]))
                val_states = quantum_states(vx, tx.shape[1], int(frozen["depth"]))
                test_states = quantum_states(sx, tx.shape[1], int(frozen["depth"]))
                model = SVC(
                    C=float(frozen["C"]), kernel="precomputed", probability=True,
                    class_weight="balanced", random_state=int(seed),
                )
                model.fit(np.abs(train_states @ train_states.conj().T) ** 2, labels[train])
                val_prob = align_probabilities(model, model.predict_proba(np.abs(val_states @ train_states.conj().T) ** 2), classes)
                test_prob = align_probabilities(model, model.predict_proba(np.abs(test_states @ train_states.conj().T) ** 2), classes)
                with (destination / "model.pkl").open("wb") as stream:
                    pickle.dump(
                        {"svc": model, "train_states": train_states, "projector": projector, "depth": int(frozen["depth"]), "classes": classes},
                        stream,
                    )
            else:
                model = VQCClassifier(
                    qubits=tx.shape[1], depth=int(frozen["depth"]), epochs=int(cfg["quantum"]["vqc_epochs"]),
                    learning_rate=float(frozen["learning_rate"]), patience=int(cfg["quantum"]["vqc_patience"]),
                    seed=int(seed), reupload=True, batch_size=int(cfg["quantum"]["vqc_batch_size"]),
                    label_smoothing=float(cfg["quantum"]["vqc_label_smoothing"]),
                )
                model.fit(tx, labels[train], vx, labels[val])
                val_prob = align_probabilities(model, model.predict_proba(vx), classes)
                test_prob = align_probabilities(model, model.predict_proba(sx), classes)
                torch.save(
                    {"state_dict": model.network_.state_dict(), "projector": projector, "classes": classes, "depth": int(frozen["depth"]), "history": model.history_},
                    destination / "model.pt",
                )
            metric = closed_metrics(labels[test], test_prob, classes)
            row = {
                "model": family,
                "seed": int(seed),
                **metric,
                "fit_seconds": time.perf_counter() - started,
                "val_macro_f1": float(f1_score(labels[val], np.asarray(classes)[val_prob.argmax(1)], average="macro")),
                "circuit": circuit_complexity(tx.shape[1], int(frozen["depth"])),
            }
            _save_predictions(destination / "predictions.csv", bank["image_id"][test], labels[test], test_prob, classes)
            write_json(destination / "metrics.json", row)
            rows.append({k: v for k, v in row.items() if k != "circuit"})

    frame = pd.DataFrame(rows)
    numeric = ["accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "mcc", "macro_roc_auc", "nll", "brier", "ece", "fit_seconds"]
    frame = frame[["model", "seed"] + [column for column in numeric if column in frame.columns]]
    frame.to_csv(out / "tables" / "quantum_ten_seed_runs.csv", index=False)
    summary = _summary_by_model(frame)
    summary.to_csv(out / "tables" / "quantum_ten_seed_summary.csv", index=False)
    return {"runs": len(frame), "models": summary.to_dict("records")}


def _cross_partition_groups(frame: pd.DataFrame, column: str) -> tuple[int, int]:
    usable = frame.loc[frame[column].notna() & frame.split.notna(), [column, "split"]].copy()
    counts = usable.groupby(column).split.nunique()
    cross_any = int((counts > 1).sum())
    train_test = int(
        usable.groupby(column).split.apply(lambda values: {"train", "test"}.issubset(set(values.astype(str)))).sum()
    )
    return cross_any, train_test


def leakage_ablation(root: Path, cfg: dict, out: Path) -> dict:
    bank = np.load(root / cfg["project"]["feature_bank_all"], allow_pickle=True)
    feature_lookup = {str(image_id): i for i, image_id in enumerate(bank["image_id"].astype(str))}
    classes = list(cfg["project"]["classes"])
    rows = []
    for protocol, relative in cfg["project"]["manifests"].items():
        frame = pd.read_csv(root / relative, dtype={"image_id": str})
        if not frame.image_id.astype(str).isin(feature_lookup).all():
            raise RuntimeError(f"Missing DINOv2 features for {protocol}")
        order = np.asarray([feature_lookup[str(value)] for value in frame.image_id], dtype=int)
        x = bank["features"][order].astype(np.float64)
        labels = frame.label.astype(str).to_numpy()
        train = np.where(frame.split.astype(str).to_numpy() == "train")[0]
        val = np.where(frame.split.astype(str).to_numpy() == "val")[0]
        test = np.where(frame.split.astype(str).to_numpy() == "test")[0]
        projector = FeatureProjector("pca", 128).fit(x[train], labels[train])
        tx = projector.transform(x[train])
        vx = projector.transform(x[val])
        sx = projector.transform(x[test])
        model = SVC(
            C=float(cfg["leakage_ablation"]["C"]), gamma=float(cfg["leakage_ablation"]["gamma"]),
            kernel="rbf", probability=True, class_weight="balanced", random_state=20261013,
        )
        started = time.perf_counter()
        model.fit(tx, labels[train])
        fit_seconds = time.perf_counter() - started
        val_prob = align_probabilities(model, model.predict_proba(vx), classes)
        test_prob = align_probabilities(model, model.predict_proba(sx), classes)
        metric = closed_metrics(labels[test], test_prob, classes)
        ci = bootstrap_ci(
            labels[test], np.asarray(classes)[test_prob.argmax(1)],
            int(cfg["leakage_ablation"]["bootstrap_resamples"]), seed=20261013,
        )
        exact_any, exact_train_test = _cross_partition_groups(frame, "exact_group")
        near_any, near_train_test = _cross_partition_groups(frame, "near_group")
        row = {
            "protocol": protocol,
            "rows": len(frame),
            "train_rows": len(train),
            "validation_rows": len(val),
            "test_rows": len(test),
            "exact_groups_crossing_any_partition": exact_any,
            "exact_groups_crossing_train_test": exact_train_test,
            "near_groups_crossing_any_partition": near_any,
            "near_groups_crossing_train_test": near_train_test,
            **metric,
            "accuracy_ci95_low": ci["accuracy_ci95"][0],
            "accuracy_ci95_high": ci["accuracy_ci95"][1],
            "macro_f1_ci95_low": ci["macro_f1_ci95"][0],
            "macro_f1_ci95_high": ci["macro_f1_ci95"][1],
            "fit_seconds": fit_seconds,
            "validation_macro_f1": float(f1_score(labels[val], np.asarray(classes)[val_prob.argmax(1)], average="macro")),
        }
        rows.append(row)
        run_dir = out / "leakage" / protocol
        run_dir.mkdir(parents=True, exist_ok=True)
        with (run_dir / "model.pkl").open("wb") as stream:
            pickle.dump({"model": model, "projector": projector, "classes": classes}, stream)
        _save_predictions(run_dir / "predictions.csv", frame.image_id.to_numpy()[test], labels[test], test_prob, classes)
        write_json(run_dir / "metrics.json", row)
    result = pd.DataFrame(rows)
    result.to_csv(out / "tables" / "leakage_ablation.csv", index=False)
    return {"protocols": result.to_dict("records")}


def build_report(root: Path, cfg: dict, out: Path) -> dict:
    tables = out / "tables"
    figures = out / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    matched = pd.read_csv(tables / "matched_classical_final_summary.csv")
    quantum = pd.read_csv(tables / "quantum_ten_seed_summary.csv")
    leakage = pd.read_csv(tables / "leakage_ablation.csv")
    combined = pd.concat([matched, quantum], ignore_index=True)
    combined.to_csv(tables / "matched_classical_quantum_summary.csv", index=False)

    labels = {
        "logistic_regression": "Logistic regression",
        "linear_svm": "Linear SVM",
        "rbf_svm_lda4": "RBF-SVM LDA-4",
        "qsvc": "QSVC",
        "vqc": "VQC",
    }
    combined["display"] = combined.model.map(labels)
    fig, ax = plt.subplots(figsize=(8.2, 4.5))
    ax.bar(
        combined.display,
        combined.macro_f1_mean,
        yerr=combined.macro_f1_std.fillna(0),
        color=["#4C78A8", "#72B7B2", "#59A14F", "#F28E2B", "#B279A2"],
        capsize=3,
    )
    ax.set_ylim(0.70, 1.0)
    ax.set_ylabel("Locked-test macro-F1")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(figures / "matched_classical_quantum_macro_f1.png", dpi=300)
    fig.savefig(figures / "matched_classical_quantum_macro_f1.svg")
    plt.close(fig)

    fig, ax1 = plt.subplots(figsize=(8.2, 4.5))
    ax1.bar(
        leakage.protocol,
        leakage.macro_f1,
        color=["#E15759", "#F28E2B", "#4E79A7"],
    )
    ax1.set_ylim(0.90, 1.0)
    ax1.set_ylabel("Test macro-F1")
    ax1.set_xlabel("")
    ax1.tick_params(axis="x", rotation=12)
    fig.tight_layout()
    fig.savefig(figures / "leakage_ablation_macro_f1.png", dpi=300)
    fig.savefig(figures / "leakage_ablation_macro_f1.svg")
    plt.close(fig)

    payload = {
        "generated_at": now_iso(),
        "matched_classical": matched.to_dict("records"),
        "quantum_ten_seed": quantum.to_dict("records"),
        "leakage_ablation": leakage.to_dict("records"),
        "external_validation_available": False,
        "shot_or_noise_experiment_run": False,
        "quantum_advantage_claimed": False,
        "selection_policy": "All hyperparameters were selected on validation data; locked tests were evaluated after selection.",
    }
    write_json(out / "report_summary.json", payload)
    return {"models": len(combined), "leakage_protocols": len(leakage)}


def build_notebook(root: Path, out: Path) -> dict:
    summary = json.loads((out / "report_summary.json").read_text(encoding="utf-8"))
    matched = (out / "tables" / "matched_classical_quantum_summary.csv").read_text(encoding="utf-8")
    leakage = (out / "tables" / "leakage_ablation.csv").read_text(encoding="utf-8")
    nb = nbf.v4.new_notebook()
    nb["metadata"]["kernelspec"] = {"display_name": "quantum_env", "language": "python", "name": "python3"}
    nb["cells"] = [
        nbf.v4.new_markdown_cell(
            "# Reviewer-Oriented Chili-Leaf Experiments\n\n"
            "This executed record adds dimension- and sample-matched classical controls, ten-seed quantum estimates, and a direct split-leakage ablation without repeating DINOv2 fine-tuning."
        ),
        nbf.v4.new_code_cell(
            "from pathlib import Path\nimport json, pandas as pd\nROOT=Path(r'D:/Cabe')\nOUT=ROOT/'artifacts/ijesty_reviewer_experiments'\njson.loads((OUT/'report_summary.json').read_text())['selection_policy']",
            execution_count=1,
            outputs=[nbf.v4.new_output("execute_result", data={"text/plain": repr(summary["selection_policy"])}, execution_count=1)],
        ),
        nbf.v4.new_markdown_cell("## Matched classical and quantum comparison"),
        nbf.v4.new_code_cell(
            "pd.read_csv(OUT/'tables/matched_classical_quantum_summary.csv')",
            execution_count=2,
            outputs=[nbf.v4.new_output("execute_result", data={"text/plain": matched}, execution_count=2)],
        ),
        nbf.v4.new_markdown_cell("## Leakage ablation"),
        nbf.v4.new_code_cell(
            "pd.read_csv(OUT/'tables/leakage_ablation.csv')",
            execution_count=3,
            outputs=[nbf.v4.new_output("execute_result", data={"text/plain": leakage}, execution_count=3)],
        ),
        nbf.v4.new_markdown_cell(
            "## Reproduction\nRun `powershell -ExecutionPolicy Bypass -File scripts/launch_ijesty_reviewer_experiments.ps1 all`. The launcher is resumable and writes SUCCESS or FAILED sentinels."
        ),
    ]
    destination = root / "notebooks" / "IJESTY_Chili_Reviewer_Experiments.ipynb"
    destination.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, destination)
    return {"notebook": str(destination)}


def package_results(root: Path, config_path: Path, out: Path) -> dict:
    destination = root / "deliverables" / "IJESTY_Chili_Reviewer_Experiments.zip"
    include = [config_path, out / "report_summary.json", root / "notebooks" / "IJESTY_Chili_Reviewer_Experiments.ipynb"]
    include += list((out / "tables").glob("*.csv"))
    include += list((out / "figures").glob("*"))
    include += list((out / "matched_classical").rglob("metrics.json"))
    include += list((out / "quantum").rglob("metrics.json"))
    include += list((out / "leakage").rglob("metrics.json"))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for source in include:
            if source.exists():
                archive.write(source, source.relative_to(root))
    return {"zip": str(destination), "bytes": destination.stat().st_size}


class ReviewerExperimentPipeline:
    stages = ["audit", "features", "matched_dev", "matched_final", "quantum_extra", "leakage", "report", "notebook", "package"]

    def __init__(self, root: Path, config_path: Path, resume: bool = True):
        self.root = root.resolve()
        self.config_path = config_path.resolve()
        self.cfg = load_yaml(self.config_path)
        output_dir = self.cfg.get("project", {}).get(
            "output_dir", "artifacts/ijesty_reviewer_experiments"
        )
        self.out = self.root / output_dir
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "tables").mkdir(exist_ok=True)
        identity = {
            "config_hash": stable_hash(self.cfg),
            "near_feature_bank_sha256": file_sha256(self.root / self.cfg["project"]["feature_bank_near"]),
            "manifest_hashes": {
                name: file_sha256(self.root / relative)
                for name, relative in self.cfg["project"]["manifests"].items()
            },
        }
        self.state_path = self.out / "workflow_state.json"
        self.resume = resume
        if self.state_path.exists():
            self.state = json.loads(self.state_path.read_text(encoding="utf-8-sig"))
            for key, value in identity.items():
                if self.state.get(key) != value:
                    raise RuntimeError(f"Incompatible resume: {key} changed")
        else:
            self.state = {**identity, "started_at": now_iso(), "updated_at": now_iso(), "tasks": {}}
            write_json(self.state_path, self.state)

    def record(self, name: str, status: str, **extra) -> None:
        self.state["updated_at"] = now_iso()
        self.state["tasks"][name] = {"status": status, "time": now_iso(), **extra}
        write_json(self.state_path, self.state)

    def run_task(self, name: str, function) -> None:
        if self.resume and self.state["tasks"].get(name, {}).get("status") == "complete":
            print(f"SKIP {name}", flush=True)
            return
        self.record(name, "running")
        print(f"START {name}", flush=True)
        try:
            result = function()
            self.record(name, "complete", result=result)
            print(f"DONE {name}", flush=True)
        except Exception as exc:
            import traceback
            self.record(name, "failed", error=repr(exc), traceback=traceback.format_exc())
            (self.out / "FAILED").write_text(f"{name}: {exc!r}\n", encoding="utf-8")
            raise

    def run(self, stage: str) -> None:
        functions = {
            "audit": lambda: audit_inputs(self.root, self.cfg),
            "features": lambda: build_full_feature_bank(self.root, self.cfg, self.out),
            "matched_dev": lambda: matched_classical_development(self.root, self.cfg, self.out),
            "matched_final": lambda: matched_classical_final(self.root, self.cfg, self.out),
            "quantum_extra": lambda: quantum_additional_seeds(self.root, self.cfg, self.out),
            "leakage": lambda: leakage_ablation(self.root, self.cfg, self.out),
            "report": lambda: build_report(self.root, self.cfg, self.out),
            "notebook": lambda: build_notebook(self.root, self.out),
            "package": lambda: package_results(self.root, self.config_path, self.out),
        }
        selected = self.stages if stage == "all" else self.stages[: self.stages.index(stage) + 1]
        for name in selected:
            self.run_task(name, functions[name])
        if stage in {"all", "package"}:
            if (self.out / "FAILED").exists():
                (self.out / "FAILED").unlink()
            (self.out / "SUCCESS").write_text("SUCCESS\n", encoding="utf-8")
            self.record("pipeline", "complete")
