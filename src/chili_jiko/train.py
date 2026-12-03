from __future__ import annotations

import json
import os
import time
from contextlib import nullcontext
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import f1_score
from thop import profile
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .metrics import save_evaluation
from .utils import now_iso, set_seed, sha256_file, write_json


class ChiliDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, classes: list[str], transform):
        self.frame = frame.reset_index(drop=True)
        self.class_to_index = {name: index for index, name in enumerate(classes)}
        self.transform = transform

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        with Image.open(row.path) as image:
            image = image.convert("RGB")
            tensor = self.transform(image)
        return tensor, self.class_to_index[row.label], str(row.image_id)


def build_transforms(image_size: int):
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    train = transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.65, 1.0), ratio=(0.8, 1.25)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomVerticalFlip(0.2),
        transforms.RandomRotation(15),
        transforms.ColorJitter(0.2, 0.2, 0.2, 0.1),
        transforms.RandAugment(num_ops=2, magnitude=7),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.15), value="random"),
    ])
    evaluate = transforms.Compose([
        transforms.Resize(int(image_size * 1.14)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    return train, evaluate


def _classifier_parameters(model: nn.Module) -> set[int]:
    classifier = model.get_classifier()
    return {id(parameter) for parameter in classifier.parameters()}


def _set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    classifier_ids = _classifier_parameters(model)
    for parameter in model.parameters():
        if id(parameter) not in classifier_ids:
            parameter.requires_grad = trainable


def _loader(frame: pd.DataFrame, classes: list[str], transform, batch_size: int, workers: int, shuffle: bool, seed: int):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        ChiliDataset(frame, classes, transform),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
        drop_last=shuffle,
        generator=generator,
    )


@torch.inference_mode()
def predict(model: nn.Module, loader: DataLoader, device: torch.device, amp: bool):
    model.eval()
    ids, labels, probabilities = [], [], []
    for images, target, image_ids in loader:
        images = images.to(device, non_blocking=True)
        context = torch.autocast(device_type="cuda", dtype=torch.float16) if amp and device.type == "cuda" else nullcontext()
        with context:
            logits = model(images)
        probabilities.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        labels.append(target.numpy())
        ids.extend(list(image_ids))
    return ids, np.concatenate(labels), np.concatenate(probabilities)


def _resource_profile(model_name: str, num_classes: int, state_dict: dict, image_size: int, repeats: int, warmup: int) -> dict:
    probe = timm.create_model(model_name, pretrained=False, num_classes=num_classes).cpu().eval()
    probe.load_state_dict(state_dict)
    dummy = torch.zeros(1, 3, image_size, image_size)
    try:
        macs, parameters = profile(probe, inputs=(dummy,), verbose=False)
    except Exception:
        macs, parameters = float("nan"), sum(p.numel() for p in probe.parameters())
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    with torch.inference_mode():
        for _ in range(warmup):
            probe(dummy)
        timings = []
        for _ in range(repeats):
            start = time.perf_counter()
            probe(dummy)
            timings.append((time.perf_counter() - start) * 1000)
    return {
        "parameters": int(parameters),
        "macs": float(macs),
        "approx_flops": float(macs * 2) if np.isfinite(macs) else float("nan"),
        "cpu_latency_ms_mean": float(np.mean(timings)),
        "cpu_latency_ms_std": float(np.std(timings, ddof=1)),
    }


def train_one(
    config: dict,
    split_csv: Path,
    split_variant: str,
    model_name: str,
    seed: int,
    output_dir: Path,
    device_index: int,
    resume: bool = True,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    if (output_dir / "SUCCESS").exists() and resume:
        return json.loads((output_dir / "run_summary.json").read_text(encoding="utf-8"))
    set_seed(seed)
    torch.cuda.set_device(device_index)
    device = torch.device(f"cuda:{device_index}")
    classes = list(config["project"]["classes"])
    train_cfg = config["training"]
    eval_cfg = config["evaluation"]
    frame = pd.read_csv(split_csv)
    train_frame = frame[frame.split.eq("train")].copy()
    val_frame = frame[frame.split.eq("val")].copy()
    test_frame = frame[frame.split.eq("test")].copy()
    if min(len(train_frame), len(val_frame), len(test_frame)) == 0:
        raise RuntimeError(f"Empty split in {split_variant}")
    train_transform, eval_transform = build_transforms(int(train_cfg["image_size"]))
    train_loader = _loader(train_frame, classes, train_transform, int(train_cfg["batch_size"]), int(train_cfg["num_workers"]), True, seed)
    val_loader = _loader(val_frame, classes, eval_transform, int(train_cfg["batch_size"]), int(train_cfg["num_workers"]), False, seed)
    test_loader = _loader(test_frame, classes, eval_transform, int(train_cfg["batch_size"]), int(train_cfg["num_workers"]), False, seed)
    model = timm.create_model(model_name, pretrained=bool(train_cfg["pretrained"]), num_classes=len(classes)).to(device)
    _set_backbone_trainable(model, False)
    optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=float(train_cfg["learning_rate"]), weight_decay=float(train_cfg["weight_decay"]))
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, int(train_cfg["epochs"]) - int(train_cfg["warmup_epochs"])), eta_min=1e-6)
    criterion = nn.CrossEntropyLoss(label_smoothing=float(train_cfg["label_smoothing"]))
    scaler = torch.amp.GradScaler("cuda", enabled=bool(train_cfg["amp"]))
    start_epoch, best_f1, best_epoch, stale, history = 0, -1.0, -1, 0, []
    checkpoint_last = output_dir / "checkpoint_last.pt"
    split_hash = sha256_file(split_csv)
    resumed_optimizer = False
    if resume and checkpoint_last.exists():
        checkpoint = torch.load(checkpoint_last, map_location="cpu", weights_only=False)
        if checkpoint.get("split_hash") != split_hash or checkpoint.get("model_name") != model_name:
            raise RuntimeError("Checkpoint configuration or split changed; refusing resume")
        model.load_state_dict(checkpoint["model"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_f1 = float(checkpoint["best_f1"])
        best_epoch = int(checkpoint["best_epoch"])
        stale = int(checkpoint["stale"])
        history = list(checkpoint["history"])
        if start_epoch > int(train_cfg["warmup_epochs"]):
            _set_backbone_trainable(model, True)
            optimizer = AdamW(model.parameters(), lr=float(train_cfg["learning_rate"]) * 0.2, weight_decay=float(train_cfg["weight_decay"]))
            scheduler = CosineAnnealingLR(optimizer, T_max=max(1, int(train_cfg["epochs"]) - start_epoch), eta_min=1e-6)
        if checkpoint.get("optimizer"):
            optimizer.load_state_dict(checkpoint["optimizer"])
            resumed_optimizer = True
        if checkpoint.get("scheduler"):
            scheduler.load_state_dict(checkpoint["scheduler"])
        if checkpoint.get("scaler"):
            scaler.load_state_dict(checkpoint["scaler"])
    started = time.time()
    for epoch in range(start_epoch, int(train_cfg["epochs"])):
        if epoch == int(train_cfg["warmup_epochs"]):
            _set_backbone_trainable(model, True)
            optimizer = AdamW(model.parameters(), lr=float(train_cfg["learning_rate"]) * 0.2, weight_decay=float(train_cfg["weight_decay"]))
            scheduler = CosineAnnealingLR(optimizer, T_max=max(1, int(train_cfg["epochs"]) - epoch), eta_min=1e-6)
        model.train()
        total_loss, total_seen = 0.0, 0
        for images, target, _ in train_loader:
            images = images.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=bool(train_cfg["amp"])):
                logits = model(images)
                loss = criterion(logits, target)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.detach()) * len(target)
            total_seen += len(target)
        val_ids, val_y, val_prob = predict(model, val_loader, device, bool(train_cfg["amp"]))
        val_f1 = float(f1_score(val_y, val_prob.argmax(1), average="macro"))
        row = {
            "epoch": epoch + 1,
            "train_loss": total_loss / max(total_seen, 1),
            "val_macro_f1": val_f1,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "time": now_iso(),
        }
        history.append(row)
        improved = val_f1 > best_f1 + 1e-5
        if improved:
            best_f1, best_epoch, stale = val_f1, epoch + 1, 0
            torch.save({"model": model.state_dict(), "epoch": best_epoch, "val_macro_f1": best_f1}, output_dir / "checkpoint_best.pt")
        else:
            stale += 1
        torch.save({
            "model": model.state_dict(), "epoch": epoch, "best_f1": best_f1, "best_epoch": best_epoch,
            "stale": stale, "history": history, "split_hash": split_hash, "model_name": model_name,
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
        }, checkpoint_last)
        pd.DataFrame(history).to_csv(output_dir / "history.csv", index=False)
        print(f"{split_variant} {model_name} seed={seed} epoch={epoch+1} val_macro_f1={val_f1:.4f}", flush=True)
        if epoch >= int(train_cfg["warmup_epochs"]):
            scheduler.step()
        if stale >= int(train_cfg["patience"]):
            break
    best = torch.load(output_dir / "checkpoint_best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(best["model"])
    model.to(device)
    val_ids, val_y, val_prob = predict(model, val_loader, device, bool(train_cfg["amp"]))
    test_ids, test_y, test_prob = predict(model, test_loader, device, bool(train_cfg["amp"]))
    val_metrics = save_evaluation(output_dir / "val", val_ids, val_y, val_prob, classes, int(eval_cfg["calibration_bins"]))
    test_metrics = save_evaluation(output_dir / "test", test_ids, test_y, test_prob, classes, int(eval_cfg["calibration_bins"]))
    best_state_cpu = {key: value.detach().cpu() for key, value in best["model"].items()}
    model.to("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    resource = _resource_profile(model_name, len(classes), best_state_cpu, int(train_cfg["image_size"]), int(eval_cfg["cpu_latency_repeats"]), int(eval_cfg["cpu_latency_warmup"]))
    write_json(output_dir / "resource_profile.json", resource)
    write_json(output_dir / "hardware.json", {
        "device_index": device_index,
        "device_name": torch.cuda.get_device_name(device_index),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    })
    write_json(output_dir / "run_config.json", {
        "split_variant": split_variant, "split_csv": str(split_csv), "split_hash": split_hash,
        "model": model_name, "seed": seed, "training": train_cfg,
    })
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    history_frame = pd.DataFrame(history)
    ax.plot(history_frame.epoch, history_frame.train_loss, label="Train loss")
    ax2 = ax.twinx()
    ax2.plot(history_frame.epoch, history_frame.val_macro_f1, color="#d95f02", label="Validation macro-F1")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax2.set_ylabel("Macro-F1")
    fig.tight_layout()
    fig.savefig(output_dir / "learning_curve.png", dpi=220)
    plt.close(fig)
    summary = {
        "status": "complete",
        "finished_at": now_iso(),
        "runtime_seconds": time.time() - started,
        "best_epoch": int(best["epoch"]),
        "resumed_optimizer_state": bool(resumed_optimizer),
        "best_val_macro_f1": float(val_metrics["macro_f1"]),
        "test_macro_f1": float(test_metrics["macro_f1"]),
        "test_accuracy": float(test_metrics["accuracy"]),
        **resource,
    }
    write_json(output_dir / "run_summary.json", summary)
    (output_dir / "SUCCESS").write_text("SUCCESS\n", encoding="utf-8")
    return summary
