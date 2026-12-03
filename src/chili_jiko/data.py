from __future__ import annotations

import hashlib
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import imagehash
import numpy as np
import pandas as pd
from PIL import Image, ImageFile
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .utils import UnionFind, stable_hash, write_json

ImageFile.LOAD_TRUNCATED_IMAGES = False

CLASS_ALIASES = {
    "healthy leaf": "Healthy Leaf",
    "leaf curl": "Leaf Curl",
    "spot leaf": "Spot Leaf",
    "leaf spot": "Spot Leaf",
    "whitefly leaf": "Whitefly Leaf",
    "yellowish leaf": "Yellowish Leaf",
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def infer_label(path: Path) -> str | None:
    for part in reversed(path.parts):
        key = part.strip().lower().replace("_", " ").replace("-", " ")
        if key in CLASS_ALIASES:
            return CLASS_ALIASES[key]
    return None


def discover_images(raw_root: Path) -> list[tuple[Path, str]]:
    rows = []
    for path in raw_root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            label = infer_label(path)
            if label:
                rows.append((path, label))
    return sorted(rows, key=lambda item: str(item[0]).lower())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _image_record(args: tuple[str, str, str]) -> dict:
    absolute, label, raw_root = args
    path = Path(absolute)
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            width, height = rgb.size
            thumb = np.asarray(rgb.resize((96, 96), Image.Resampling.BILINEAR), dtype=np.uint8)
            phash = str(imagehash.phash(rgb, hash_size=8))
            dhash = str(imagehash.dhash(rgb, hash_size=8))
        hsv = cv2.cvtColor(thumb, cv2.COLOR_RGB2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [12, 6], [0, 180, 0, 256]).flatten()
        hist = hist / max(hist.sum(), 1.0)
        mean = thumb.reshape(-1, 3).mean(axis=0) / 255.0
        std = thumb.reshape(-1, 3).std(axis=0) / 255.0
        aspect = width / max(height, 1)
        record = {
            "image_id": hashlib.sha1(str(path.relative_to(raw_root)).encode("utf-8")).hexdigest()[:16],
            "path": str(path.resolve()),
            "relative_path": str(path.relative_to(raw_root)).replace("\\", "/"),
            "label": label,
            "valid": True,
            "error": "",
            "width": width,
            "height": height,
            "aspect_ratio": aspect,
            "file_size": path.stat().st_size,
            "sha256": _sha256(path),
            "phash": phash,
            "dhash": dhash,
            "mean_r": float(mean[0]),
            "mean_g": float(mean[1]),
            "mean_b": float(mean[2]),
            "std_r": float(std[0]),
            "std_g": float(std[1]),
            "std_b": float(std[2]),
        }
        for index, value in enumerate(hist):
            record[f"hsv_{index:02d}"] = float(value)
        return record
    except Exception as exc:
        return {
            "image_id": hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:16],
            "path": str(path.resolve()),
            "relative_path": str(path.relative_to(raw_root)).replace("\\", "/"),
            "label": label,
            "valid": False,
            "error": repr(exc),
        }


def audit_images(raw_root: Path, output_dir: Path, phash_distance: int, style_clusters_per_class: int) -> pd.DataFrame:
    output_dir.mkdir(parents=True, exist_ok=True)
    discovered = discover_images(raw_root)
    if not discovered:
        raise RuntimeError(f"No labelled images found below {raw_root}")
    tasks = [(str(path), label, str(raw_root)) for path, label in discovered]
    workers = max(1, min(12, (os.cpu_count() or 4) - 1))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records = list(pool.map(_image_record, tasks, chunksize=8))
    frame = pd.DataFrame(records)
    valid = frame[frame.valid].copy().reset_index(drop=True)
    if valid.empty:
        raise RuntimeError("All images failed decode validation")

    ids = valid.image_id.astype(str).tolist()
    exact = UnionFind(ids)
    for _, group in valid.groupby("sha256"):
        members = group.image_id.astype(str).tolist()
        for member in members[1:]:
            exact.union(members[0], member)
    exact_groups = exact.groups()
    exact_id = {}
    for index, members in enumerate(sorted(exact_groups.values(), key=lambda values: min(values))):
        for member in members:
            exact_id[member] = f"exact_{index:05d}"
    valid["exact_group"] = valid.image_id.map(exact_id)
    valid["exact_group_size"] = valid.groupby("exact_group").image_id.transform("size")
    valid["cross_label_exact"] = valid.groupby("exact_group").label.transform("nunique").gt(1)

    near = UnionFind(ids)
    phashes = {row.image_id: int(row.phash, 16) for row in valid.itertuples()}
    band_widths = [13, 13, 13, 13, 12]
    offsets = np.cumsum([0] + band_widths[:-1]).tolist()
    buckets: dict[tuple[int, int], list[str]] = {}
    candidates: set[tuple[str, str]] = set()
    for image_id, value in phashes.items():
        for band, (offset, width) in enumerate(zip(offsets, band_widths)):
            key = (band, (value >> offset) & ((1 << width) - 1))
            for other in buckets.get(key, []):
                candidates.add(tuple(sorted((image_id, other))))
            buckets.setdefault(key, []).append(image_id)
    for left, right in candidates:
        if (phashes[left] ^ phashes[right]).bit_count() <= phash_distance:
            near.union(left, right)
    near_groups = near.groups()
    near_id = {}
    for index, members in enumerate(sorted(near_groups.values(), key=lambda values: min(values))):
        for member in members:
            near_id[member] = f"near_{index:05d}"
    valid["near_group"] = valid.image_id.map(near_id)
    valid["near_group_size"] = valid.groupby("near_group").image_id.transform("size")
    valid["cross_label_near"] = valid.groupby("near_group").label.transform("nunique").gt(1)

    feature_columns = [
        "aspect_ratio", "file_size", "mean_r", "mean_g", "mean_b", "std_r", "std_g", "std_b"
    ] + [column for column in valid.columns if column.startswith("hsv_")]
    valid["log_file_size"] = np.log1p(valid.file_size.astype(float))
    feature_columns[1] = "log_file_size"
    valid["style_cluster"] = -1
    for label, indices in valid.groupby("label").groups.items():
        idx = list(indices)
        x = valid.loc[idx, feature_columns].to_numpy(dtype=np.float32)
        x = StandardScaler().fit_transform(x)
        clusters = min(style_clusters_per_class, max(2, len(idx) // 30))
        assignment = KMeans(n_clusters=clusters, random_state=20261009, n_init=20).fit_predict(x)
        valid.loc[idx, "style_cluster"] = assignment
    valid["style_group"] = valid.apply(lambda row: f"{row['label']}__style_{int(row['style_cluster']):02d}", axis=1)

    combined = UnionFind(ids)
    for _, group in valid.groupby("near_group"):
        members = group.image_id.astype(str).tolist()
        for member in members[1:]:
            combined.union(members[0], member)
    for _, group in valid.groupby("style_group"):
        members = group.image_id.astype(str).tolist()
        for member in members[1:]:
            combined.union(members[0], member)
    combined_groups = combined.groups()
    combined_id = {}
    for index, members in enumerate(sorted(combined_groups.values(), key=lambda values: min(values))):
        for member in members:
            combined_id[member] = f"near_style_{index:04d}"
    valid["near_style_group"] = valid.image_id.map(combined_id)

    clean = valid.sort_values(["exact_group", "relative_path"]).copy()
    clean["canonical_exact"] = ~clean.duplicated("exact_group", keep="first")
    clean["excluded_reason"] = ""
    clean.loc[~clean.canonical_exact, "excluded_reason"] = "same_label_exact_duplicate"
    clean.loc[clean.cross_label_exact, "excluded_reason"] = "cross_label_exact_conflict"
    clean["included_clean"] = clean.canonical_exact & ~clean.cross_label_exact

    invalid = frame[~frame.valid].copy()
    clean.to_csv(output_dir / "audit_manifest.csv", index=False)
    clean[clean.included_clean].to_csv(output_dir / "clean_manifest.csv", index=False)
    invalid.to_csv(output_dir / "invalid_images.csv", index=False)
    duplicates = clean[clean.exact_group_size.gt(1) | clean.near_group_size.gt(1) | clean.cross_label_near]
    duplicates.to_csv(output_dir / "duplicate_clusters.csv", index=False)
    summary = {
        "discovered": int(len(frame)),
        "valid": int(len(valid)),
        "invalid": int((~frame.valid).sum()),
        "class_counts_raw": valid.label.value_counts().sort_index().to_dict(),
        "exact_duplicate_groups": int((valid.groupby("exact_group").size() > 1).sum()),
        "exact_duplicate_extra_images": int(len(valid) - valid.exact_group.nunique()),
        "cross_label_exact_groups": int(valid.loc[valid.cross_label_exact, "exact_group"].nunique()),
        "near_duplicate_groups": int((valid.groupby("near_group").size() > 1).sum()),
        "near_duplicate_extra_images": int(len(valid) - valid.near_group.nunique()),
        "cross_label_near_groups": int(valid.loc[valid.cross_label_near, "near_group"].nunique()),
        "clean_images": int(clean.included_clean.sum()),
        "class_counts_clean": clean.loc[clean.included_clean, "label"].value_counts().sort_index().to_dict(),
        "phash_distance": int(phash_distance),
        "manifest_hash": stable_hash(clean.loc[clean.included_clean, "sha256"].tolist()),
    }
    write_json(output_dir / "audit_summary.json", summary)
    return clean


def _greedy_group_split(frame: pd.DataFrame, group_column: str, classes: list[str], fractions: dict[str, float], seed: int) -> pd.Series:
    rng = np.random.default_rng(seed)
    group_stats = []
    for group_id, group in frame.groupby(group_column):
        counts = group.label.value_counts().reindex(classes, fill_value=0).to_numpy(dtype=float)
        group_stats.append((str(group_id), len(group), counts, float(rng.random())))
    group_stats.sort(key=lambda item: (-item[1], item[3]))
    target = {name: frame.label.value_counts().reindex(classes, fill_value=0).to_numpy(dtype=float) * fraction for name, fraction in fractions.items()}
    target_total = {name: len(frame) * fraction for name, fraction in fractions.items()}
    assigned = {name: np.zeros(len(classes), dtype=float) for name in fractions}
    assigned_total = {name: 0 for name in fractions}
    mapping: dict[str, str] = {}
    for group_id, size, counts, _ in group_stats:
        scores = {}
        for name in fractions:
            trial_class = assigned[name] + counts
            class_score = np.mean(((trial_class - target[name]) / np.sqrt(target[name] + 1.0)) ** 2)
            total_score = ((assigned_total[name] + size - target_total[name]) / math.sqrt(target_total[name] + 1.0)) ** 2
            overshoot = max(0.0, assigned_total[name] + size - target_total[name] * 1.12)
            scores[name] = class_score + 0.25 * total_score + overshoot * 10.0
        chosen = min(scores, key=scores.get)
        mapping[group_id] = chosen
        assigned[chosen] += counts
        assigned_total[chosen] += size
    return frame[group_column].astype(str).map(mapping)


def _style_stratified_near_group_split(frame: pd.DataFrame, fractions: dict[str, float], seed: int) -> pd.Series:
    """Keep perceptual-duplicate groups atomic while balancing class and visual-style strata.

    Cross-label perceptual groups must be excluded before this function is called. Each
    near-duplicate component is assigned exactly once, and allocation is performed inside
    every class/style stratum so all three partitions retain comparable coverage.
    """
    if frame.groupby("near_group").label.nunique().max() != 1:
        raise RuntimeError("Cross-label near groups must be excluded before grouped splitting")
    rng = np.random.default_rng(seed)
    mapping: dict[str, str] = {}
    for (_, _), stratum in frame.groupby(["label", "style_cluster"], sort=True):
        groups = stratum.groupby("near_group").size().rename("size").reset_index()
        groups["tie_break"] = rng.random(len(groups))
        groups = groups.sort_values(["size", "tie_break"], ascending=[False, True])
        targets = {name: len(stratum) * fraction for name, fraction in fractions.items()}
        assigned = {name: 0 for name in fractions}
        for row in groups.itertuples(index=False):
            deficits = {name: (targets[name] - assigned[name]) / max(targets[name], 1.0) for name in fractions}
            chosen = max(deficits, key=deficits.get)
            mapping[str(row.near_group)] = chosen
            assigned[chosen] += int(row.size)
    result = frame.near_group.astype(str).map(mapping)
    if result.isna().any():
        raise RuntimeError("Some near-duplicate groups were not assigned")
    return result


def create_splits(audit_manifest: Path, output_dir: Path, classes: list[str], train_fraction: float, val_fraction: float, test_fraction: float, seed: int) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    all_valid = pd.read_csv(audit_manifest)
    all_valid = all_valid[all_valid.valid.astype(bool)].copy()
    clean = all_valid[all_valid.included_clean.astype(bool)].copy()
    fractions = {"train": train_fraction, "val": val_fraction, "test": test_fraction}

    train_val, test = train_test_split(all_valid, test_size=test_fraction, stratify=all_valid.label, random_state=seed)
    relative_val = val_fraction / (train_fraction + val_fraction)
    train, val = train_test_split(train_val, test_size=relative_val, stratify=train_val.label, random_state=seed)
    random_split = pd.concat([
        train.assign(split="train"), val.assign(split="val"), test.assign(split="test")
    ], ignore_index=True)

    exact_grouped = all_valid.copy()
    exact_grouped["split"] = _greedy_group_split(exact_grouped, "exact_group", classes, fractions, seed + 1)

    near_style = clean[~clean.cross_label_near.astype(bool)].copy()
    near_style["split"] = _style_stratified_near_group_split(near_style, fractions, seed + 2)

    variants = {
        "random_stratified": random_split,
        "exact_grouped": exact_grouped,
        "near_style_grouped": near_style,
    }
    summary = {}
    for name, split_frame in variants.items():
        split_frame = split_frame.sort_values(["split", "label", "relative_path"]).reset_index(drop=True)
        split_frame.to_csv(output_dir / f"{name}.csv", index=False)
        group_col = "exact_group" if name == "exact_grouped" else "near_group" if name == "near_style_grouped" else None
        overlap = {}
        if group_col:
            for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
                a = set(split_frame.loc[split_frame.split.eq(left), group_col].astype(str))
                b = set(split_frame.loc[split_frame.split.eq(right), group_col].astype(str))
                overlap[f"{left}_{right}"] = len(a & b)
        summary[name] = {
            "rows": int(len(split_frame)),
            "counts": split_frame.groupby(["split", "label"]).size().unstack(fill_value=0).to_dict(orient="index"),
            "group_overlap": overlap,
            "split_hash": stable_hash((split_frame.image_id.astype(str) + ":" + split_frame.split.astype(str)).tolist()),
            "atomic_group": group_col,
            "cross_label_near_images_excluded": int((clean.cross_label_near.astype(bool)).sum()) if name == "near_style_grouped" else 0,
        }
        counts = split_frame.groupby(["split", "label"]).size().unstack(fill_value=0).reindex(index=["train", "val", "test"], columns=classes, fill_value=0)
        if name != "random_stratified" and (counts.to_numpy() == 0).any():
            raise RuntimeError(f"{name} lacks one or more classes in train/val/test: {counts.to_dict(orient='index')}")
    write_json(output_dir / "split_summary.json", summary)
    return summary
