from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import traceback
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml

from chili_jiko.utils import now_iso, stable_hash, write_json
from .experiments import run_noise_robustness
from .features import file_sha256, merge_shards
from .notebook import build_notebook


def load_config(path): return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


class JacostPipeline:
    def __init__(self, root: Path, config_path: Path, resume=True):
        self.root = root.resolve(); self.config_path = config_path.resolve(); self.cfg = load_config(config_path)
        self.out = self.root / "artifacts" / "jacost"; self.out.mkdir(parents=True, exist_ok=True)
        self.state_path = self.out / "workflow_state.json"; self.resume = resume; self.lock = threading.Lock()
        self.config_hash = stable_hash(self.cfg); self.state = self._load_state()

    def _load_state(self):
        split = self.root / self.cfg["project"]["split_manifest"]
        dependency = self.root / self.cfg["project"]["depends_on"]
        if not dependency.exists(): raise RuntimeError("JIKO dependency has not completed successfully")
        if not split.exists(): raise FileNotFoundError(split)
        split_hash = file_sha256(split)
        if self.state_path.exists():
            state = json.loads(self.state_path.read_text(encoding="utf-8-sig"))
            if state["config_hash"] != self.config_hash or state["split_file_sha256"] != split_hash:
                raise RuntimeError("Configuration or frozen JIKO split changed; refusing incompatible resume")
            return state
        state = {"config_hash": self.config_hash, "split_file_sha256": split_hash,
                 "started_at": now_iso(), "updated_at": now_iso(), "tasks": {}}
        write_json(self.state_path, state); return state

    def record(self, name, status, **extra):
        with self.lock:
            self.state["updated_at"] = now_iso(); self.state["tasks"][name] = {"status": status, "time": now_iso(), **extra}
            write_json(self.state_path, self.state)

    def task(self, name, function):
        if self.resume and self.state["tasks"].get(name, {}).get("status") == "complete":
            print(f"SKIP {name}", flush=True); return
        self.record(name, "running"); print(f"START {name}", flush=True)
        try:
            result = function(); self.record(name, "complete", result=result); print(f"DONE {name}", flush=True)
        except Exception as exc:
            self.record(name, "failed", error=repr(exc), traceback=traceback.format_exc())
            (self.out / "FAILED").write_text(f"{name}: {exc!r}\n", encoding="utf-8"); raise

    @property
    def bank(self): return self.out / "features" / "dinov2_features.npz"

    def features(self):
        feature_dir = self.out / "features"; feature_dir.mkdir(parents=True, exist_ok=True)
        split = self.root / self.cfg["project"]["split_manifest"]
        processes = []
        for gpu in [0, 1]:
            command = [sys.executable, str(self.root / "scripts" / "run_jacost.py"), "--feature-shard",
                       "--config", str(self.config_path), "--shard", str(gpu), "--shards", "2"]
            env = os.environ.copy(); env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            processes.append(subprocess.Popen(command, cwd=self.root, env=env))
        codes = [p.wait() for p in processes]
        if any(codes): raise RuntimeError(f"DINOv2 extraction shard failure: {codes}")
        summary = merge_shards([feature_dir / "shard_0.npz", feature_dir / "shard_1.npz"], self.bank)
        expected = len(pd.read_csv(split))
        if summary["rows"] != expected: raise RuntimeError(f"Feature bank rows {summary['rows']} != split rows {expected}")
        return summary

    def _run_workers(self, mode, tasks):
        pending = [t for t in tasks if not (Path(t["output"]) / "SUCCESS").exists()]
        manifest_dir = self.out / "task_manifests"; manifest_dir.mkdir(parents=True, exist_ok=True)
        paths = []
        for worker in [0, 1]:
            path = manifest_dir / f"{mode}_worker_{worker}.json"
            path.write_text(json.dumps(pending[worker::2], indent=2), encoding="utf-8"); paths.append(path)
        errors = []
        def execute(worker):
            command = [sys.executable, str(self.root / "scripts" / "run_jacost.py"), "--worker", mode,
                       "--task-manifest", str(paths[worker]), "--config", str(self.config_path)]
            result = subprocess.run(command, cwd=self.root)
            if result.returncode: errors.append(f"worker {worker}: exit {result.returncode}")
        threads = [threading.Thread(target=execute, args=(i,), name=f"JACOST-{mode}-{i}") for i in [0, 1]]
        for thread in threads: thread.start()
        for thread in threads: thread.join()
        if errors: raise RuntimeError("; ".join(errors))
        complete = sum((Path(t["output"]) / "SUCCESS").exists() for t in tasks)
        if complete != len(tasks): raise RuntimeError(f"{mode}: {complete}/{len(tasks)} tasks complete")
        return {"completed": complete, "total": len(tasks)}

    def fewshot_tasks(self):
        dims = self.cfg["features"]["dimensions"]; shots = self.cfg["few_shot"]["shots_per_class"]
        seeds = self.cfg["few_shot"]["seeds"]; depth = self.cfg["classifiers"]["primary_depth"]
        tasks = []
        for model in self.cfg["classifiers"]["classical"]:
            for dim in dims:
                for shot in shots:
                    for seed in seeds:
                        out = self.out / "runs" / "fewshot" / model / f"d{dim}_n{shot}_s{seed}"
                        tasks.append({"classifier": model, "dimension": dim, "depth": depth, "shot": shot,
                                      "seed": seed, "test_enabled": True, "output": str(out)})
        dim = self.cfg["classifiers"]["primary_dimension"]
        for model in self.cfg["classifiers"]["quantum"]:
            for shot in shots:
                for seed in seeds:
                    out = self.out / "runs" / "fewshot" / model / f"d{dim}_l{depth}_n{shot}_s{seed}"
                    tasks.append({"classifier": model, "dimension": dim, "depth": depth, "shot": shot,
                                  "seed": seed, "test_enabled": True, "output": str(out)})
        # Validation-only circuit sensitivity; these runs never evaluate the held-out test.
        seed = self.cfg["study_design"]["quantum_ablation_seed"]; shot = self.cfg["study_design"]["quantum_ablation_shot"]
        combos = sorted(set([(d, depth) for d in dims] + [(dim, d) for d in self.cfg["classifiers"]["depths"]]))
        for model in self.cfg["classifiers"]["quantum"]:
            for q, dep in combos:
                out = self.out / "runs" / "ablation_validation_only" / model / f"d{q}_l{dep}_n{shot}_s{seed}"
                tasks.append({"classifier": model, "dimension": q, "depth": dep, "shot": shot,
                              "seed": seed, "test_enabled": False, "output": str(out)})
        return tasks

    def fewshot(self): return self._run_workers("fewshot", self.fewshot_tasks())

    def open_tasks(self):
        result = []; shot = self.cfg["study_design"]["open_set_shot"]; dim = self.cfg["study_design"]["open_set_dimension"]
        depth = self.cfg["classifiers"]["primary_depth"]
        for unknown in self.cfg["open_set"]["unknown_classes"]:
            for model in self.cfg["classifiers"]["classical"] + self.cfg["classifiers"]["quantum"]:
                for seed in self.cfg["few_shot"]["seeds"]:
                    out = self.out / "runs" / "open_set" / unknown.replace(" ", "_") / model / f"s{seed}"
                    result.append({"classifier": model, "unknown": unknown, "dimension": dim, "depth": depth,
                                   "shot": shot, "seed": seed, "output": str(out)})
        return result

    def open_set(self): return self._run_workers("open_set", self.open_tasks())

    def noise(self):
        cfg = self.cfg; shot = cfg["study_design"]["noise_shot"]; seed = cfg["study_design"]["noise_seed"]
        dim = cfg["classifiers"]["primary_dimension"]; depth = cfg["classifiers"]["primary_depth"]
        source = self.out / "runs" / "fewshot" / "vqc" / f"d{dim}_l{depth}_n{shot}_s{seed}"
        return run_noise_robustness(self.bank, source, self.out / "noise_robustness", cfg)

    def report(self):
        tables = self.out / "tables"; figures = self.out / "figures"; tables.mkdir(exist_ok=True); figures.mkdir(exist_ok=True)
        few_rows = []
        for path in (self.out / "runs" / "fewshot").glob("*/*/metrics.json"):
            data = json.loads(path.read_text(encoding="utf-8")); few_rows.append({k: data[k] for k in ["classifier","shot","seed","dimension","depth","fit_seconds"]} | {f"val_{k}":v for k,v in data["validation"].items()} | {f"test_{k}":v for k,v in data["test"].items()})
        few = pd.DataFrame(few_rows); few.to_csv(tables / "fewshot_all_runs.csv", index=False)
        few_summary = few.groupby(["classifier","dimension","shot"]).agg(test_macro_f1_mean=("test_macro_f1","mean"), test_macro_f1_std=("test_macro_f1","std"), test_accuracy_mean=("test_accuracy","mean"), test_ece_mean=("test_ece","mean"), fit_seconds_mean=("fit_seconds","mean")).reset_index()
        few_summary.to_csv(tables / "fewshot_summary.csv", index=False)
        open_rows = []
        for path in (self.out / "runs" / "open_set").glob("*/*/*/metrics.json"):
            open_rows.append(json.loads(path.read_text(encoding="utf-8")))
        opened = pd.DataFrame(open_rows); opened.to_csv(tables / "open_set_all_runs.csv", index=False)
        open_summary = opened.groupby(["classifier","unknown"]).agg(auroc_mean=("test_unknown_auroc","mean"), auroc_std=("test_unknown_auroc","std"), aupr_mean=("test_unknown_aupr","mean"), oscr_mean=("test_oscr","mean"), fpr95_mean=("test_fpr95","mean")).reset_index()
        open_summary.to_csv(tables / "open_set_summary.csv", index=False)
        sns.set_theme(style="whitegrid")
        primary = few_summary[few_summary.dimension.eq(self.cfg["classifiers"]["primary_dimension"])]
        fig, ax = plt.subplots(figsize=(9,5)); sns.lineplot(data=primary, x="shot", y="test_macro_f1_mean", hue="classifier", marker="o", ax=ax); ax.set(xscale="log", xlabel="Examples per class", ylabel="Test macro-F1"); fig.tight_layout(); fig.savefig(figures / "fewshot_macro_f1.png", dpi=240); fig.savefig(figures / "fewshot_macro_f1.svg"); plt.close(fig)
        fig, ax = plt.subplots(figsize=(9,5)); sns.barplot(data=open_summary, x="unknown", y="auroc_mean", hue="classifier", ax=ax); ax.set(xlabel="Held-out unknown condition", ylabel="Unknown-detection AUROC"); ax.tick_params(axis="x", rotation=15); fig.tight_layout(); fig.savefig(figures / "open_set_auroc.png", dpi=240); fig.savefig(figures / "open_set_auroc.svg"); plt.close(fig)
        best = few_summary.sort_values("test_macro_f1_mean", ascending=False).iloc[0].to_dict()
        quantum = few_summary[few_summary.classifier.isin(["vqc","qsvc"])].sort_values("test_macro_f1_mean", ascending=False).head(1).to_dict("records")
        summary = {"best_overall": best, "best_quantum": quantum[0] if quantum else None,
                   "quantum_advantage_claimed": False,
                   "claim_note": "Quantum advantage is not claimed; conclusions depend on matched multi-seed comparisons.",
                   "fewshot_runs": len(few), "open_set_runs": len(opened)}
        write_json(self.out / "report_summary.json", summary)
        return summary

    def package(self):
        destination = self.root / "deliverables" / "JACOST_Chili_Quantum_Classical_Artifacts.zip"; destination.parent.mkdir(exist_ok=True)
        with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for source in [self.config_path, self.out / "report_summary.json", self.out / "tables" / "fewshot_summary.csv", self.out / "tables" / "open_set_summary.csv", self.out / "noise_robustness" / "noise_robustness.csv"]:
                archive.write(source, source.relative_to(self.root))
            # Export representative 50-shot primary models for reproducibility.
            for model in self.cfg["classifiers"]["classical"] + self.cfg["classifiers"]["quantum"]:
                pattern = self.out / "runs" / "fewshot" / model
                candidates = list(pattern.glob(f"*n50_s11/model.pkl")) + list(pattern.glob(f"*n50_s11/vqc_state.pt"))
                candidates += list(pattern.glob(f"*n50_s11/preprocessing.pkl"))
                for source in candidates: archive.write(source, source.relative_to(self.root))
        return {"zip": str(destination)}

    def notebook(self): return {"notebook": str(build_notebook(self.root))}

    def run(self, stage):
        stages = ["features","fewshot","open_set","noise","report","notebook","package"]
        selected = stages if stage == "all" else stages[:stages.index(stage)+1]
        for name in selected: self.task(name, getattr(self, name))
        if stage in {"all","package"}:
            if (self.out / "FAILED").exists(): (self.out / "FAILED").unlink()
            (self.out / "SUCCESS").write_text("SUCCESS\n", encoding="utf-8"); self.record("pipeline", "complete")
