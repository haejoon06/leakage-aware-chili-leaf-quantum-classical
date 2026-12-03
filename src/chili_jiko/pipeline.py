from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import traceback
import zipfile
from pathlib import Path

import pandas as pd
import yaml

from .data import audit_images, create_splits, discover_images
from .download import download_public_folder
from .notebook import build_notebook
from .report import generate_report
from .utils import now_iso, stable_hash, write_json


def load_config(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


class JikoPipeline:
    def __init__(self, project_root: Path, config_path: Path, resume: bool = True):
        self.root = project_root.resolve()
        self.config_path = config_path.resolve()
        self.config = load_config(self.config_path)
        self.resume = resume
        self.artifact_root = self.root / "artifacts" / "jiko"
        self.state_path = self.artifact_root / "workflow_state.json"
        self.artifact_root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.config_hash = stable_hash(self.config)
        self.state = self._load_state()

    def _load_state(self) -> dict:
        if self.state_path.exists():
            state = json.loads(self.state_path.read_text(encoding="utf-8-sig"))
            if state.get("config_hash") != self.config_hash:
                raise RuntimeError("JIKO configuration changed; refusing to resume into incompatible artifacts")
            return state
        state = {"config_hash": self.config_hash, "started_at": now_iso(), "updated_at": now_iso(), "tasks": {}}
        write_json(self.state_path, state)
        return state

    def _record(self, task: str, status: str, **extra) -> None:
        with self.lock:
            self.state["updated_at"] = now_iso()
            self.state["tasks"][task] = {"status": status, "time": now_iso(), **extra}
            write_json(self.state_path, self.state)

    def _run_task(self, name: str, function):
        previous = self.state["tasks"].get(name, {})
        if self.resume and previous.get("status") == "complete":
            print(f"SKIP {name}: already complete", flush=True)
            return previous.get("result")
        self._record(name, "running")
        if (self.artifact_root / "FAILED").exists():
            (self.artifact_root / "FAILED").unlink()
        print(f"START {name}", flush=True)
        try:
            result = function()
            self._record(name, "complete", result=result)
            print(f"DONE {name}", flush=True)
            return result
        except Exception as exc:
            self._record(name, "failed", error=repr(exc), traceback=traceback.format_exc())
            (self.artifact_root / "FAILED").write_text(f"{name}: {exc!r}\n", encoding="utf-8")
            raise

    @property
    def raw_root(self) -> Path:
        return self.root / "data" / "raw"

    def download(self):
        existing = discover_images(self.raw_root) if self.raw_root.exists() else []
        if len(existing) >= 4900:
            return {"images": len(existing), "mode": "existing"}
        summary = download_public_folder(
            str(self.config["project"]["dataset_folder_id"]), self.raw_root,
            self.artifact_root / "download", workers=8,
        )
        images = discover_images(self.raw_root)
        if len(images) < 4900:
            raise RuntimeError(f"Expected approximately 5,000 images, found only {len(images)}")
        counts = pd.Series([label for _, label in images]).value_counts().to_dict()
        if any(int(counts.get(label, 0)) < 950 for label in self.config["project"]["classes"]):
            raise RuntimeError(f"Class distribution is incomplete: {counts}")
        return {"images": len(images), "mode": "per-file-resumable", "class_counts": counts, "download_summary": summary}

    def audit(self):
        frame = audit_images(self.raw_root, self.artifact_root / "audit", int(self.config["audit"]["phash_distance"]), int(self.config["audit"]["style_clusters_per_class"]))
        return {"valid": int(frame.valid.sum()), "clean": int(frame.included_clean.sum())}

    def split(self):
        summary = create_splits(
            self.artifact_root / "audit" / "audit_manifest.csv", self.artifact_root / "splits",
            list(self.config["project"]["classes"]), float(self.config["splits"]["train_fraction"]),
            float(self.config["splits"]["val_fraction"]), float(self.config["splits"]["test_fraction"]), int(self.config["project"]["seed"]),
        )
        return {name: item["split_hash"] for name, item in summary.items()}

    def train(self):
        tasks = []
        for variant in self.config["splits"]["variants"]:
            for model in self.config["training"]["models"]:
                for seed in self.config["training"]["seeds"]:
                    output = self.artifact_root / "runs" / variant / model / f"seed_{seed}"
                    if self.resume and (output / "SUCCESS").exists():
                        continue
                    tasks.append((variant, model, int(seed), output))
        total = len(self.config["splits"]["variants"]) * len(self.config["training"]["models"]) * len(self.config["training"]["seeds"])
        if not tasks:
            return {"completed": total, "total": total}
        errors: list[str] = []
        state_lock = threading.Lock()

        def worker(physical_gpu: int, assigned: list[tuple]):
            for variant, model, seed, output in assigned:
                command = [sys.executable, str(self.root / "scripts" / "run_jiko.py"), "--train-one", "--config", str(self.config_path), "--variant", variant, "--model", model, "--seed", str(seed), "--output", str(output), "--resume"]
                environment = os.environ.copy(); environment["CUDA_VISIBLE_DEVICES"] = str(physical_gpu)
                try:
                    subprocess.run(command, cwd=self.root, env=environment, check=True)
                    self._record(f"run:{variant}:{model}:{seed}", "complete", gpu=physical_gpu)
                except Exception as exc:
                    message = f"{variant}/{model}/seed_{seed} on GPU {physical_gpu}: {exc!r}"
                    with state_lock:
                        errors.append(message)
                    self._record(f"run:{variant}:{model}:{seed}", "failed", gpu=physical_gpu, error=message)
                    return

        gpu0 = threading.Thread(target=worker, args=(0, tasks[0::2]), name="GPU-0")
        gpu1 = threading.Thread(target=worker, args=(1, tasks[1::2]), name="GPU-1")
        gpu0.start(); gpu1.start(); gpu0.join(); gpu1.join()
        if errors:
            raise RuntimeError("Training matrix failed: " + " | ".join(errors))
        actual = len(list((self.artifact_root / "runs").glob("*/*/seed_*/SUCCESS")))
        if actual != total:
            raise RuntimeError(f"Training completion mismatch: {actual}/{total}")
        return {"completed": actual, "total": total}

    def report(self):
        return generate_report(self.root, self.config)

    def package(self):
        deliverables = self.root / "deliverables"; deliverables.mkdir(parents=True, exist_ok=True)
        decision = json.loads((self.artifact_root / "report_summary.json").read_text(encoding="utf-8"))
        zip_path = deliverables / "JIKO_Chili_Leaf_Models.zip"
        metrics = pd.read_csv(self.artifact_root / "tables" / "all_run_metrics.csv")
        representatives = []
        for model, group in metrics[metrics.split_variant.eq("near_style_grouped")].groupby("model"):
            chosen = group.sort_values("best_val_macro_f1", ascending=False).iloc[0]
            representatives.append((str(model), int(chosen.seed)))
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            archive.write(self.config_path, "config/jiko.yaml")
            for source, target in [
                (self.artifact_root / "report_summary.json", "metadata/report_summary.json"),
                (self.artifact_root / "audit" / "audit_summary.json", "metadata/audit_summary.json"),
                (self.artifact_root / "splits" / "split_summary.json", "metadata/split_summary.json")]:
                archive.write(source, target)
            for model, seed in representatives:
                run = self.artifact_root / "runs" / "near_style_grouped" / model / f"seed_{seed}"
                archive.write(run / "checkpoint_best.pt", f"models/{model}/seed_{seed}/checkpoint_best.pt")
                archive.write(run / "run_config.json", f"models/{model}/seed_{seed}/run_config.json")
                archive.write(run / "test" / "metrics.json", f"models/{model}/seed_{seed}/test_metrics.json")
        return {"zip": str(zip_path), "champion": decision["champion"], "representative_models": representatives}

    def notebook(self):
        return {"notebook": str(build_notebook(self.root))}

    def run(self, stage: str):
        stages = ["download", "audit", "split", "train", "report", "package", "notebook"]
        selected = stages if stage == "all" else stages[: stages.index(stage) + 1]
        for name in selected:
            self._run_task(name, getattr(self, name))
        if stage in {"all", "notebook"}:
            if (self.artifact_root / "FAILED").exists():
                (self.artifact_root / "FAILED").unlink()
            (self.artifact_root / "SUCCESS").write_text("SUCCESS\n", encoding="utf-8")
            self._record("pipeline", "complete")
