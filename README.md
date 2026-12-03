# Leakage-Aware Classical and Quantum Classification of Chili Leaf Conditions Using Self-Supervised Visual Features

This public repository provides the executable code, immutable split manifests, executed experiment notebook, cached self-supervised feature banks, and trained model artifacts accompanying the manuscript:

> **Leakage-aware classical and quantum classification of chili leaf conditions using self-supervised visual features**  
> Kiki Ahmad Baihaqi, Fajri Yanuar Shiddiq Juanda, Hanny Hikmayanti Handayani, Ahmad Fauzi

## Repository Contents

- **Executed notebook:** [`notebooks/Chili_Leaf_Leakage_Aware_Quantum_Classical_Experiment.ipynb`](notebooks/Chili_Leaf_Leakage_Aware_Quantum_Classical_Experiment.ipynb) — contains recorded outputs, tables, and figures (`RUN_PIPELINE = False` by default).
- **Immutable CSV split manifests (`data/manifests/`):**
  - `near_style_grouped.csv` (3,799 conflict-controlled images: 2,638 train / 584 validation / 577 locked test; zero exact or perceptual group crossings)
  - `exact_grouped.csv` (5,000 images, exact-duplicate grouped)
  - `random_stratified.csv` (5,000 images, random stratified baseline for leakage ablation)
- **Cached 384-D DINOv2 ViT-S/14 feature banks:** `artifacts/jacost/features/dinov2_features.npz` (3,799 clean images) and `artifacts/ijesty_reviewer_experiments/features/dinov2_all_5000.npz` (5,000 images).
- **Source code (`src/chili_jacost/`, `src/chili_jiko/`) and runnable scripts (`scripts/`):**
  - `scripts/run_pipeline.py` — resumable pipeline runner
  - `scripts/build_figure2_workflow.py` — programmatic workflow diagram generator (produces `figures/figure2_workflow.png` and `figures/figure2_workflow.svg`)
- **Trained models, predictions, tables, and figures:** `models/`, `artifacts/`, `figures/`, and `FILE_MANIFEST.csv` (SHA-256 checksums and file sizes).

## Upstream Dataset Citation

Raw source JPEG/JPG/PNG images are intentionally excluded from this repository to respect repository size limits and upstream source terms. Place the five class folders (`Healthy Leaf`, `Leaf Curl`, `Spot Leaf`, `Whitefly Leaf`, `Yellowish Leaf`) under `data/raw/` from the original public collection:

- **Dataset:** *Chili Leaf Disease Dataset* (compiled by Ulfa Damayanti)  
- **GitHub URL:** https://github.com/ulfa03/Chili-Leaf-Disease-Dataset  
- **Mirror URL:** https://drive.google.com/drive/folders/1T267oa6XbyTDtt9ZdpEHDNp3farZ570p  
- **DOI / License:** No DOI is assigned and no explicit data license file is declared in the upstream repository (its README states the 5,000 images—4,511 JPG, 415 JPEG, and 74 PNG files—were aggregated from Kaggle and Roboflow for chili-leaf disease research).

## Tested Software Environment

All reported experiments were executed on Windows (10/11) with an NVIDIA GeForce RTX 3080 Ti GPU using:

- `Python 3.11.15`
- `PyTorch 2.5.1+cu124` & `torchvision 0.20.1+cu124` (`CUDA 12.4`)
- `timm 1.0.27` (`vit_small_patch14_dinov2.lvd142m`)
- `PennyLane 0.44.1` (`default.qubit` statevector simulator)
- `scikit-learn 1.7.2`
- `NumPy 2.4.6`, `pandas 3.0.3`, `SciPy 1.17.1`
- `Pillow 12.2.0`, `ImageHash 4.3.2`, `Matplotlib 3.10.9`

Setup via Conda (`environment.yml` / `requirements.txt`):

```bash
conda env create -f environment.yml
conda activate chili-quantum
jupyter lab notebooks/Chili_Leaf_Leakage_Aware_Quantum_Classical_Experiment.ipynb
```

## Reproducing the Pipeline

Windows PowerShell:

```powershell
conda activate chili-quantum
powershell -ExecutionPolicy Bypass -File scripts\launch_windows.ps1 all
```

macOS / Linux:

```bash
conda activate chili-quantum
bash scripts/run_macos_linux.sh all
```

## Methodological & Claim Discipline

- All hyperparameters and reducers were selected exclusively on validation data; the locked 577-image test set was evaluated only after all modeling decisions were frozen.
- In the ten-seed matched comparison (`300` training images per class; seeds `11, 22, 33, 44, 55, 66, 77, 88, 99, 111`), the entire LDA-4 pipeline (`StandardScaler` -> `LinearDiscriminantAnalysis(n_components=4, solver="svd")` -> `StandardScaler`) was refitted independently on each seed's 300-per-class training sample and shared identically across Logistic Regression, Linear SVM, RBF-SVM, QSVC, and VQC.
- Multiclass probabilities for all SVMs (PCA-128 RBF-SVM, Linear SVM, RBF-SVM LDA-4, and precomputed-kernel QSVC) were obtained via `scikit-learn`'s `SVC(probability=True, class_weight="balanced")` using one-versus-one (OvO) decomposition, internal 5-fold cross-validated Platt sigmoid scaling, and Wu–Lin–Weng pairwise coupling.
- Leakage-ablation results across random (`5,000`), exact-grouped (`5,000`), and near-grouped (`3,799`) manifests are interpreted descriptively because the underlying image populations differ.
- Quantum results are obtained from classical statevector simulation (`default.qubit`); no quantum advantage, hardware-level speedup, or field diagnostic validity is claimed.

## License

Code, notebooks, configurations, and split manifests in this repository are released under the **MIT License** (see [`LICENSE`](LICENSE)). Raw source images are not included and remain governed by the upstream Chili Leaf Disease Dataset repository.
