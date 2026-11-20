# Deep Learning Based Automated Defect and Thermal Anomaly Detection for Solar Panels

Major Project-1, B.Tech ECE, Jaypee Institute of Information Technology, Noida.
Saksham Yadav (23102141). Supervisor: Dr. Bhawna Gupta.

This project takes an infrared image of a photovoltaic (PV) module and classifies whether it is healthy (binary task) or identifies one of 11 fault types (12-class task). The methods of two base studies, Hwang et al. [1] and Abdelsattar et al. [2], are reproduced first. Ten CNN models are then compared under a stricter evaluation protocol: near-duplicate images are grouped before splitting, the 15% test set stays locked until final evaluation, every model receives the same learning-rate search, a 15-epoch two-stage transfer learning schedule, and three random seeds (mean ± SD). The repository also includes a 3-protocol leakage study, preprocessing comparisons, Grad-CAM heat maps, ONNX CPU latency benchmarks, and an interactive Streamlit demo.

## Dataset

InfraredSolarModules by Raptor Maps [3] (`https://github.com/RaptorMaps/InfraredSolarModules`, MIT license) contains 20,000 grayscale thermal images (24 x 40 pixels), half labeled `No-Anomaly`, without temperature values. The 12 classes are:

- **Normal:** `No-Anomaly`
- **Cell-level defects:** `Cell`, `Cell-Multi`, `Cracking`
- **Diode and module faults:** `Diode`, `Diode-Multi`, `Offline-Module`
- **Hot spots:** `Hot-Spot`, `Hot-Spot-Multi`
- **Environmental effects:** `Shadowing`, `Soiling`, `Vegetation`

## Setup (Windows, PowerShell, Python 3.11)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/xpu
pip install -r requirements.txt
```

Use `.../whl/cpu` for CPU-only machines. Multi-seed benchmark runs were trained on Kaggle T4 GPUs (`torch 2.11.0+cu130`).

Download and extract the dataset into `data/raw/`:

```powershell
New-Item -ItemType Directory -Force data\raw\download
Invoke-WebRequest https://raw.githubusercontent.com/RaptorMaps/InfraredSolarModules/master/2020-02-14_InfraredSolarModules.zip -OutFile data\raw\download\2020-02-14_InfraredSolarModules.zip
Expand-Archive data\raw\download\2020-02-14_InfraredSolarModules.zip -DestinationPath data\raw
```

## How to Run

1. **Dataset audit, 64-bit pHash grouping (`d <= 4`), and splits** (pre-generated CSVs are in `data/splits/`):
   ```powershell
   python codes/prepare_data.py
   ```
2. **Full 10-model benchmark, leakage study, and preprocessing ablation** (use `kaggle_run.ipynb` on GPU for full training):
   ```powershell
   python codes/train.py --stage tune,final,leakage,preproc,preproc_test
   ```
3. **Regenerate all CSV tables, plots, block diagrams, Grad-CAM grids, and ONNX exports from `runs/`:**
   ```powershell
   python codes/eval_and_export.py
   ```
4. **Single-image CLI inference:**
   ```powershell
   python codes/predict.py --run bench_efficientnet_b0_multi_s42 --images <path>
   ```
5. **Launch the live Streamlit demo dashboard:**
   ```powershell
   streamlit run codes/dashboard.py
   ```

## Main Results

Locked group-aware test set (3,000 images), test macro-F1, mean ± SD across seeds 42–44 (`results/tables/benchmark_binary.csv`, `benchmark_multiclass.csv`):

| Model | Params (M) | Binary Macro-F1 | 12-Class Macro-F1 |
|---|---|---|---|
| small_cnn | 0.39 | 0.848 ± 0.004 | 0.345 ± 0.017 |
| mobilenet_v2 | 2.23 | 0.940 ± 0.005 | 0.649 ± 0.008 |
| densenet121 | 6.95 | 0.949 ± 0.004 | 0.675 ± 0.008 |
| legacy_xception | 20.81 | 0.952 ± 0.001 | 0.676 ± 0.001 |
| efficientnet_b0 | 4.01 | 0.951 ± 0.002 | 0.687 ± 0.014 |

- **Leakage study (`leakage_study.csv`):** Removing near-duplicate leakage reduces binary accuracy by only `0.0025` to `0.0052`.
- **12-class error pattern (`class12_confused_pairs_efficientnet_b0_test.csv`):** Most frequent confusions are `Soiling -> Cell-Multi` (`20%`), `Cell-Multi -> Cell` (`16.1%`), and `Cell-Multi -> Vegetation` (`15.0%`).
- **Preprocessing (`preprocessing_comparison.csv`):** Validation macro-F1 on binary EfficientNet-B0 is `0.953 ± 0.003` (none), `0.953 ± 0.002` (gamma 2.0), and `0.944 ± 0.001` (CLAHE).
- **Edge efficiency (`efficiency.csv`):** EfficientNet-B0 exports to `16.03 MB` ONNX and runs in `3.66 ms` median per image on laptop CPU (vs. `83.16 MB` and `12.95 ms` for Xception).

## Repository Layout

```
codes/
  prepare_data.py      dataset audit, 64-bit pHash grouping, splits, leakage check
  train.py             PyTorch dataset, CNN architectures, two-stage training, XGBoost baseline
  eval_and_export.py   result CSVs, charts, Grad-CAM grid, ONNX export/timing, block diagrams
  predict.py           standalone CLI script for single-image inference + Grad-CAM overlay
  dashboard.py         Streamlit dashboard for live fault detection and model comparison
kaggle_run.ipynb       Kaggle notebook for GPU training stages
data/splits/           group-aware, random, and 80/20 split CSVs
docs/                  Major-1_Synopsis.pdf and Major-1_Report.pdf
results/tables/        summary tables (CSV)
results/figures/       result charts and block diagrams (PNG)
```

`data/raw/` and `runs/` (checkpoints, logs, and per-run artifacts) are excluded via `.gitignore`.

## References

[1] H. P.-C. Hwang, C. C.-Y. Ku, and J. C.-C. Chan, "Detection of malfunctioning photovoltaic modules based on machine learning algorithms," IEEE Access, vol. 9, pp. 37210-37219, 2021.
[2] M. Abdelsattar, A. Abdelmoety, M. A. Ismeil, and A. Emad-Eldeen, "Automated defect detection in solar cell images using deep learning algorithms," IEEE Access, vol. 13, pp. 4136-4157, 2025.
[3] Raptor Maps, "InfraredSolarModules: Infrared solar module dataset," GitHub repository, 2020.
