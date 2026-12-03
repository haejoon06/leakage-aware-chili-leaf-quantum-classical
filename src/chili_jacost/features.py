from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from timm.data import create_transform, resolve_model_data_config
from torch.utils.data import DataLoader, Dataset


class ImageRows(Dataset):
    def __init__(self, frame: pd.DataFrame, transform):
        self.frame = frame.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        with Image.open(row.path) as image:
            image = self.transform(image.convert("RGB"))
        return image, str(row.image_id), str(row.label), str(row.split), str(row.path)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@torch.inference_mode()
def extract_shard(split_csv: Path, output: Path, backbone: str, shard: int, shards: int,
                  batch_size: int = 64, workers: int = 4) -> dict:
    frame = pd.read_csv(split_csv).sort_values("image_id").reset_index(drop=True)
    frame = frame.iloc[shard::shards].reset_index(drop=True)
    if output.exists():
        saved = np.load(output, allow_pickle=True)
        if len(saved["image_id"]) == len(frame):
            return {"rows": len(frame), "resumed": True}
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = timm.create_model(backbone, pretrained=True, num_classes=0).to(device).eval()
    transform = create_transform(**resolve_model_data_config(model), is_training=False)
    loader = DataLoader(ImageRows(frame, transform), batch_size=batch_size, shuffle=False,
                        num_workers=workers, pin_memory=device.type == "cuda", persistent_workers=workers > 0)
    arrays, image_ids, labels, splits, paths = [], [], [], [], []
    for images, ids, batch_labels, batch_splits, batch_paths in loader:
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            features = model(images.to(device, non_blocking=True))
        arrays.append(features.float().cpu().numpy())
        image_ids.extend(ids); labels.extend(batch_labels); splits.extend(batch_splits); paths.extend(batch_paths)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, features=np.concatenate(arrays).astype(np.float32),
                        image_id=np.asarray(image_ids), label=np.asarray(labels), split=np.asarray(splits),
                        path=np.asarray(paths))
    metadata = {"rows": len(frame), "backbone": backbone, "feature_dim": int(arrays[0].shape[1]),
                "split_sha256": file_sha256(split_csv), "device": str(device)}
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def merge_shards(shard_paths: list[Path], output: Path) -> dict:
    parts = [np.load(path, allow_pickle=True) for path in shard_paths]
    image_id = np.concatenate([p["image_id"] for p in parts])
    order = np.argsort(image_id)
    payload = {key: np.concatenate([p[key] for p in parts])[order]
               for key in ["features", "image_id", "label", "split", "path"]}
    if len(np.unique(payload["image_id"])) != len(payload["image_id"]):
        raise RuntimeError("Duplicate image IDs in merged DINOv2 feature bank")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **payload)
    summary = {"rows": len(image_id), "feature_dim": int(payload["features"].shape[1]),
               "class_counts": pd.Series(payload["label"]).value_counts().sort_index().to_dict(),
               "split_counts": pd.Series(payload["split"]).value_counts().sort_index().to_dict()}
    output.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
