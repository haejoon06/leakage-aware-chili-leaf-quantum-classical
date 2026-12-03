from __future__ import annotations

from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient


def build_notebook(project_root: Path) -> Path:
    output = project_root / "notebooks" / "JIKO_Chili_Leaf_Leakage_Benchmark.ipynb"
    output.parent.mkdir(parents=True, exist_ok=True)
    nb = nbf.v4.new_notebook()
    nb["metadata"]["kernelspec"] = {"display_name": "Python 3 (quantum_env)", "language": "python", "name": "python3"}
    nb["metadata"]["language_info"] = {"name": "python", "version": "3.11"}
    nb["cells"] = [
        nbf.v4.new_markdown_cell("# Duplicate-Aware Benchmarking of Lightweight Models for Chili Leaf Condition Classification\n\nThis executed notebook documents the complete JIKO experiment. GPU results are loaded from immutable artifacts so re-running the notebook does not retrain the models."),
        nbf.v4.new_markdown_cell("## 1. Reproducibility and configuration\n\nEvery image is validated and hashed. Three controlled split strategies, four lightweight classifiers, and three deterministic seeds are compared."),
        nbf.v4.new_code_cell("from pathlib import Path\nimport json, sys, platform\nimport pandas as pd\nfrom IPython.display import display, Image, SVG\nROOT = Path.cwd().resolve()\nif ROOT.name == 'notebooks': ROOT = ROOT.parent\nprint({'python': sys.version.split()[0], 'platform': platform.platform(), 'project_root': str(ROOT)})\nprint((ROOT/'configs'/'jiko.yaml').read_text(encoding='utf-8'))"),
        nbf.v4.new_markdown_cell("## 2. Dataset audit and leakage control\n\nExact groups use SHA-256. Near-duplicate candidates use 64-bit perceptual hashes with Hamming distance ≤ 4. Acquisition-style groups use image dimensions, RGB statistics, and HSV histograms."),
        nbf.v4.new_code_cell("audit = json.loads((ROOT/'artifacts'/'jiko'/'audit'/'audit_summary.json').read_text())\ndisplay(pd.Series(audit, name='value').to_frame())\nImage(filename=str(ROOT/'artifacts'/'jiko'/'figures'/'dataset_samples.png'))"),
        nbf.v4.new_code_cell("splits = json.loads((ROOT/'artifacts'/'jiko'/'splits'/'split_summary.json').read_text())\ndisplay(pd.DataFrame({k: {'rows': v['rows'], 'split_hash': v['split_hash'], 'group_overlap': v['group_overlap']} for k,v in splits.items()}).T)"),
        nbf.v4.new_markdown_cell("## 3. Method flow\n\nModel selection uses validation macro-F1. The held-out test partitions are evaluated only after the best checkpoint is selected."),
        nbf.v4.new_code_cell("SVG(filename=str(ROOT/'artifacts'/'jiko'/'figures'/'method_flowchart.svg'))"),
        nbf.v4.new_markdown_cell("## 4. Multi-seed held-out results"),
        nbf.v4.new_code_cell("summary = pd.read_csv(ROOT/'artifacts'/'jiko'/'tables'/'summary_mean_std.csv')\ndisplay(summary.round(4))\nImage(filename=str(ROOT/'artifacts'/'jiko'/'figures'/'macro_f1_split_comparison.png'))"),
        nbf.v4.new_code_cell("leakage = pd.read_csv(ROOT/'artifacts'/'jiko'/'tables'/'leakage_inflation.csv')\ndisplay(leakage.round(4))\nImage(filename=str(ROOT/'artifacts'/'jiko'/'figures'/'accuracy_efficiency_tradeoff.png'))"),
        nbf.v4.new_markdown_cell("## 5. Per-class analysis and champion model"),
        nbf.v4.new_code_cell("decision = json.loads((ROOT/'artifacts'/'jiko'/'report_summary.json').read_text())\ndisplay(pd.Series(decision, name='value').to_frame())\nper_class = pd.read_csv(ROOT/'artifacts'/'jiko'/'tables'/'per_class_metrics.csv')\nchosen = per_class[(per_class.split_variant == 'near_style_grouped') & (per_class.model == decision['champion'])]\ndisplay(chosen.groupby('class')[['precision','recall_sensitivity','specificity','f1']].agg(['mean','std']).round(4))\nImage(filename=str(ROOT/'artifacts'/'jiko'/'figures'/'champion_confusion_matrix.png'))"),
        nbf.v4.new_markdown_cell("## 6. Deliverables"),
        nbf.v4.new_code_cell("print('\\n'.join(str(p.relative_to(ROOT)) for p in sorted((ROOT/'deliverables').glob('*'))))"),
    ]
    nbf.write(nb, output)
    NotebookClient(nb, timeout=240, kernel_name="python3", resources={"metadata": {"path": str(project_root)}}).execute()
    nbf.write(nb, output)
    return output
