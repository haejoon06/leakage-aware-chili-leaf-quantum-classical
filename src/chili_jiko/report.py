from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image

from .metrics import bootstrap_metric_ci
from .utils import write_json


DISPLAY_NAMES = {
    "mobilenetv3_small_100": "MobileNetV3-Small",
    "efficientnet_b0": "EfficientNet-B0",
    "resnet18": "ResNet-18",
    "mobilevit_s": "MobileViT-S",
    "random_stratified": "Acak berstrata",
    "exact_grouped": "Grup duplikat eksak",
    "near_style_grouped": "Grup kemiripan/gaya",
}


def collect_results(run_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, class_rows = [], []
    for summary_path in sorted(run_root.glob("*/*/seed_*/run_summary.json")):
        run_dir = summary_path.parent
        if not (run_dir / "SUCCESS").exists():
            continue
        variant, model, seed_folder = run_dir.parts[-3:]
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        metrics = json.loads((run_dir / "test" / "metrics.json").read_text(encoding="utf-8"))
        resource = json.loads((run_dir / "resource_profile.json").read_text(encoding="utf-8"))
        rows.append({
            "split_variant": variant, "model": model, "seed": int(seed_folder.split("_")[-1]),
            **{key: value for key, value in metrics.items() if key != "per_class"}, **resource,
            "runtime_seconds": summary["runtime_seconds"], "best_epoch": summary["best_epoch"],
            "best_val_macro_f1": summary["best_val_macro_f1"],
        })
        for class_name, item in metrics["per_class"].items():
            class_rows.append({"split_variant": variant, "model": model, "seed": int(seed_folder.split("_")[-1]), "class": class_name, **item})
    if not rows:
        raise RuntimeError("No completed JIKO runs were found")
    return pd.DataFrame(rows), pd.DataFrame(class_rows)


def _save_figure(fig, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(output.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def _dataset_panel(clean: pd.DataFrame, classes: list[str], output: Path) -> None:
    fig, axes = plt.subplots(len(classes), 4, figsize=(10.5, 12.5))
    rng = np.random.default_rng(20261009)
    for row_index, label in enumerate(classes):
        subset = clean[clean.label.eq(label)]
        picks = subset.iloc[rng.choice(len(subset), size=4, replace=len(subset) < 4)]
        for col_index, (_, item) in enumerate(picks.iterrows()):
            with Image.open(item.path) as image:
                axes[row_index, col_index].imshow(image.convert("RGB"))
            axes[row_index, col_index].axis("off")
            if col_index == 0:
                axes[row_index, col_index].set_title(label, loc="left", fontsize=10, fontweight="bold")
    fig.suptitle("Representative samples from the five chili-leaf classes", y=0.995)
    fig.tight_layout()
    _save_figure(fig, output)


def _flowchart_svg(output: Path) -> None:
    labels = [
        "5,000 chili-leaf images", "Decode and metadata validation", "SHA-256 + pHash duplicate audit",
        "Random / exact-grouped / near-style-grouped splits", "Four lightweight image classifiers",
        "Three deterministic seeds", "Held-out evaluation + efficiency analysis", "Reproducible report and model package",
    ]
    boxes, arrows = [], []
    for index, label in enumerate(labels):
        y = 35 + index * 125
        fill = "#e8f2f8" if index < 3 else "#edf6e9" if index < 6 else "#fff0d8"
        boxes.append(f'<rect x="150" y="{y}" width="620" height="74" rx="14" fill="{fill}" stroke="#31566d" stroke-width="2"/>')
        boxes.append(f'<text x="460" y="{y+45}" text-anchor="middle" font-family="Arial" font-size="21" fill="#173042">{label}</text>')
        if index < len(labels) - 1:
            arrows.append(f'<line x1="460" y1="{y+74}" x2="460" y2="{y+116}" stroke="#31566d" stroke-width="4" marker-end="url(#arrow)"/>')
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="920" height="1050" viewBox="0 0 920 1050">
<defs><marker id="arrow" markerWidth="12" markerHeight="12" refX="8" refY="4" orient="auto"><path d="M0,0 L0,8 L9,4 z" fill="#31566d"/></marker></defs>
<rect width="100%" height="100%" fill="white"/>{''.join(boxes)}{''.join(arrows)}</svg>'''
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(svg, encoding="utf-8")


def generate_report(project_root: Path, config: dict) -> dict:
    artifact_root = project_root / "artifacts" / "jiko"
    table_root, figure_root = artifact_root / "tables", artifact_root / "figures"
    table_root.mkdir(parents=True, exist_ok=True); figure_root.mkdir(parents=True, exist_ok=True)
    results, per_class = collect_results(artifact_root / "runs")
    results.to_csv(table_root / "all_run_metrics.csv", index=False)
    per_class.to_csv(table_root / "per_class_metrics.csv", index=False)

    metrics = ["accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "mcc", "macro_roc_auc_ovr", "expected_calibration_error", "negative_log_likelihood", "brier_score"]
    aggregation = results.groupby(["split_variant", "model"])[metrics].agg(["mean", "std"])
    aggregation.columns = [f"{metric}_{stat}" for metric, stat in aggregation.columns]
    aggregation = aggregation.reset_index()
    aggregation.to_csv(table_root / "summary_mean_std.csv", index=False)
    pivot = aggregation.pivot(index="model", columns="split_variant", values="macro_f1_mean")
    leakage = pivot.reset_index()
    if {"random_stratified", "exact_grouped"}.issubset(pivot.columns):
        leakage["inflation_random_minus_exact"] = pivot["random_stratified"].values - pivot["exact_grouped"].values
    if {"random_stratified", "near_style_grouped"}.issubset(pivot.columns):
        leakage["inflation_random_minus_near_style"] = pivot["random_stratified"].values - pivot["near_style_grouped"].values
    leakage.to_csv(table_root / "leakage_inflation.csv", index=False)

    validation = results[results.split_variant.eq("near_style_grouped")].groupby("model").best_val_macro_f1.mean().sort_values(ascending=False)
    champion = str(validation.index[0])
    champion_rows = results[(results.split_variant.eq("near_style_grouped")) & (results.model.eq(champion))]
    champion_seed = int(champion_rows.sort_values("best_val_macro_f1", ascending=False).iloc[0].seed)
    champion_dir = artifact_root / "runs" / "near_style_grouped" / champion / f"seed_{champion_seed}"

    audit = json.loads((artifact_root / "audit" / "audit_summary.json").read_text(encoding="utf-8"))
    clean = pd.read_csv(artifact_root / "audit" / "clean_manifest.csv")
    counts = pd.DataFrame({"Raw": audit["class_counts_raw"], "Clean": audit["class_counts_clean"]}).fillna(0)
    ax = counts.plot(kind="bar", figsize=(9.2, 4.8), color=["#4c78a8", "#f58518"])
    ax.set_ylabel("Number of images"); ax.set_xlabel(""); ax.legend(frameon=False); ax.tick_params(axis="x", rotation=20)
    _save_figure(ax.figure, figure_root / "class_distribution")

    plot_data = aggregation.copy(); plot_data["Model"] = plot_data.model.map(DISPLAY_NAMES); plot_data["Split"] = plot_data.split_variant.map(DISPLAY_NAMES)
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    sns.barplot(data=plot_data, x="Model", y="macro_f1_mean", hue="Split", ax=ax, palette="Set2")
    ax.set_ylabel("Mean test macro-F1 (three seeds)"); ax.set_xlabel(""); ax.set_ylim(0, 1); ax.legend(frameon=False, ncol=3)
    _save_figure(fig, figure_root / "macro_f1_split_comparison")

    efficiency = results[results.split_variant.eq("near_style_grouped")].groupby("model", as_index=False).agg(
        macro_f1=("macro_f1", "mean"), latency=("cpu_latency_ms_mean", "mean"), parameters=("parameters", "mean"))
    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    for item in efficiency.itertuples():
        ax.scatter(item.latency, item.macro_f1, s=max(60, item.parameters / 50000), alpha=.75)
        ax.annotate(DISPLAY_NAMES[item.model], (item.latency, item.macro_f1), xytext=(5, 5), textcoords="offset points", fontsize=8)
    ax.set_xlabel("CPU latency (ms/image)"); ax.set_ylabel("Mean test macro-F1"); ax.grid(alpha=.2)
    _save_figure(fig, figure_root / "accuracy_efficiency_tradeoff")

    matrix = np.load(champion_dir / "test" / "confusion_matrix.npy")
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=config["project"]["classes"], yticklabels=config["project"]["classes"], ax=ax)
    ax.set_xlabel("Predicted class"); ax.set_ylabel("True class"); ax.tick_params(axis="x", rotation=30)
    _save_figure(fig, figure_root / "champion_confusion_matrix")
    _dataset_panel(clean, config["project"]["classes"], figure_root / "dataset_samples")
    _flowchart_svg(figure_root / "method_flowchart.svg")

    stacked = pd.concat([pd.read_csv(artifact_root / "runs" / "near_style_grouped" / champion / f"seed_{seed}" / "test" / "predictions.csv") for seed in config["training"]["seeds"]], ignore_index=True)
    ci = bootstrap_metric_ci(stacked, metric="macro_f1", resamples=int(config["evaluation"]["bootstrap_resamples"]), seed=20261009)
    decision = {
        "champion": champion, "champion_display": DISPLAY_NAMES[champion], "champion_seed_for_figures": champion_seed,
        "selection_basis": "highest mean validation macro-F1 on near_style_grouped over three seeds",
        "champion_test_macro_f1_mean": float(champion_rows.macro_f1.mean()), "champion_test_macro_f1_std": float(champion_rows.macro_f1.std(ddof=1)),
        "champion_test_accuracy_mean": float(champion_rows.accuracy.mean()), "champion_test_accuracy_std": float(champion_rows.accuracy.std(ddof=1)),
        "bootstrap_macro_f1_ci_pooled_predictions": ci,
        "random_vs_near_style_macro_f1_gap": float(results[(results.model.eq(champion)) & results.split_variant.eq("random_stratified")].macro_f1.mean() - champion_rows.macro_f1.mean()),
    }
    write_json(artifact_root / "report_summary.json", decision)
    return decision
