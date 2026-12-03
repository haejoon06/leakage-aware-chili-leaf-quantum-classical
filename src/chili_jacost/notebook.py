from __future__ import annotations

from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient


def build_notebook(root: Path) -> Path:
    path = root / "notebooks" / "JACOST_Chili_DINOv2_Quantum_Classical.ipynb"; path.parent.mkdir(parents=True, exist_ok=True)
    nb = nbf.v4.new_notebook(metadata={"kernelspec":{"display_name":"quantum_env","language":"python","name":"python3"}, "language_info":{"name":"python","version":"3.11"}})
    nb.cells = [
        nbf.v4.new_markdown_cell("# Leakage-aware few-shot and open-set chili-leaf recognition\n\nFrozen DINOv2 representations are compared with parameter-controlled classical, VQC, and QSVC classifiers. The notebook reads the immutable experiment artefacts; the held-out test was not used during circuit or hyperparameter selection."),
        nbf.v4.new_code_cell("from pathlib import Path\nimport json, pandas as pd, matplotlib.pyplot as plt\nROOT=Path.cwd().resolve()\nif ROOT.name=='notebooks': ROOT=ROOT.parent\nCFG=ROOT/'configs/jacost.yaml'\nOUT=ROOT/'artifacts/jacost'\nprint('Project:', ROOT)\nprint('Configuration:', CFG)\nprint('Completed:', (OUT/'SUCCESS').exists())"),
        nbf.v4.new_markdown_cell("## Reproducible execution\n\nThe complete resumable workflow is implemented in `src/chili_jacost/`. To reproduce from the frozen JIKO split, run the command below. Completed tasks are skipped and split/configuration hashes are verified."),
        nbf.v4.new_code_cell("print(r'C:\\Users\\Admin Riset\\miniconda3\\envs\\quantum_env\\python.exe scripts\\run_jacost.py --stage all --resume')"),
        nbf.v4.new_markdown_cell("## DINOv2 feature bank"),
        nbf.v4.new_code_cell("feature_summary=json.loads((OUT/'features/dinov2_features.json').read_text())\nfeature_summary"),
        nbf.v4.new_markdown_cell("## Few-shot closed-set results"),
        nbf.v4.new_code_cell("few=pd.read_csv(OUT/'tables/fewshot_summary.csv')\ndisplay(few.sort_values(['shot','test_macro_f1_mean'],ascending=[True,False]).round(4))"),
        nbf.v4.new_code_cell("display(plt.imread(OUT/'figures/fewshot_macro_f1.png')); plt.axis('off'); plt.show()"),
        nbf.v4.new_markdown_cell("## Leave-one-condition-out open-set results"),
        nbf.v4.new_code_cell("opened=pd.read_csv(OUT/'tables/open_set_summary.csv')\ndisplay(opened.round(4))"),
        nbf.v4.new_code_cell("display(plt.imread(OUT/'figures/open_set_auroc.png')); plt.axis('off'); plt.show()"),
        nbf.v4.new_markdown_cell("## Quantum noise robustness"),
        nbf.v4.new_code_cell("noise=pd.read_csv(OUT/'noise_robustness/noise_robustness.csv')\ndisplay(noise.round(4))"),
        nbf.v4.new_markdown_cell("## Claim discipline"),
        nbf.v4.new_code_cell("summary=json.loads((OUT/'report_summary.json').read_text())\nsummary"),
    ]
    nbf.write(nb, path)
    NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata":{"path":str(root)}}).execute()
    nbf.write(nb, path)
    return path
