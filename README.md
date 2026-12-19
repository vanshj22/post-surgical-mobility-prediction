# Post-Surgical Mobility Recovery Prediction

[![2nd Place — UNSW Health Datathon 2025](https://img.shields.io/badge/2nd%20Place-UNSW%20Health%20Datathon%202025-F59E0B?style=for-the-badge)](writeup.pdf)
[![Origin](https://img.shields.io/badge/Origin-Hackathon%20%2F%20Competition-0F2744?style=for-the-badge)](#)
[![LinkedIn Post](https://img.shields.io/badge/LinkedIn-Competition%20Post-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/feed/update/urn:li:activity:7405845163169918976/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](requirements.txt)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5%2B-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](pipeline.ipynb)

### 📄 [Read the 2-Page Case Study (`writeup.pdf`)](writeup.pdf) &nbsp;|&nbsp; 🧪 [Open the Reproducible Pipeline (`pipeline.ipynb`)](pipeline.ipynb) &nbsp;|&nbsp; 🔗 [LinkedIn Post](https://www.linkedin.com/feed/update/urn:li:activity:7405845163169918976/)

[![2-Page Case Study Preview](figures/writeup_preview.png)](writeup.pdf)

> **🔒 Data Privacy & Legal Compliance Notice**
>
> This project was built for the **UNSW Health Datathon 2025** using restricted competition data. To strictly respect competition data-governance rules, **this repository contains ZERO dataset files, schema definitions, column names, coding tables, raw record counts, site identifiers, or subgroup distributions.**
>
> - The open-source pipeline (`pipeline.ipynb`) is **schema-agnostic** and reads an untracked local `config.yaml` (see `config.example.yaml`).
> - All published tables and figures report **aggregate model-evaluation percentages only** — never sample counts or individual-level data.

---

## Overview

Predicting whether an older patient regains pre-injury walking ability **120 days after hip-fracture surgery** helps acute-care teams prioritize rehabilitation intensity and discharge planning. This project frames recovery as a **three-tier multi-class problem** (*Same or Better* · *Worse, Ambulatory* · *Wheelchair / Bedbound*) and benchmarks **9 ML architectures** using strict **Time-Zero discipline** (acute hospital discharge cutoff) and **leakage-free 5-fold out-of-fold Target Encoding**.

**Headline Finding — The "70% Accuracy Trap":** Default `argmax` decision rules reach **~70% accuracy** and **81.8% OVR ROC-AUC** while catching **0%–10% of severe-decline patients**. Applying **post-hoc probability threshold tuning** to the **Target-Encoded Random Forest** (no retraining) raises **Macro F1 from 49.5% → 59.2%** and **severe-decline recall from 0.0% → 36.9%** (up to **58.8%** in high-sensitivity screening mode), outperforming `class_weight="balanced"` retraining on Accuracy, Macro F1, and Precision simultaneously.

```mermaid
flowchart LR
    A["Authorized Table<br/>(untracked config.yaml)"] --> B["Cohort & Timeline<br/>Consistency Filters"]
    B --> C["Time-Zero Split<br/>(Acute Discharge Cutoff)"]
    C --> D["5-Fold OOF<br/>Target Encoding"]
    D --> E["9-Model Benchmark<br/>(Linear · Trees · Boost · MLP · Ens.)"]
    E --> F["Threshold Tuning &<br/>Domain Importance"]
```

---

## 9-Model Benchmark Results

Evaluated on a held-out stratified 20% test set with zero target leakage (*percentages only; no sample counts disclosed*):

| Model Architecture | Accuracy | Macro F1 | Weighted F1 | OVR ROC-AUC | 5-Fold CV AUC | Severe-Decline Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Voting Ensemble (Soft)** *(Peak AUC)* | 69.74% | 49.72% | 65.44% | **81.78%** | 81.66% | 0.43% |
| **Random Forest (Target-Encoded)** *(Highlighted)* | 69.89% | 49.54% | 65.41% | 81.73% | 81.55% | 0.00% |
| **XGBoost** | 69.44% | 50.17% | 65.38% | 81.67% | 81.54% | 1.51% |
| **Random Forest (OHE)** | **69.99%** | 49.61% | 65.52% | 81.66% | 81.65% | 0.00% |
| **Stacking Ensemble** *(Peak Default MF1)* | 68.88% | **54.04%** | **66.34%** | 81.28% | — | 9.94% |
| **LightGBM** | 69.36% | 51.60% | 65.81% | 81.20% | 81.14% | 4.10% |
| **Neural Network (MLP)** | 69.05% | 49.20% | 64.84% | 81.17% | 81.20% | 0.43% |
| **Logistic Regression (L2)** | 68.52% | 50.82% | 65.02% | 80.97% | 80.69% | 3.67% |
| **Decision Tree** | 67.99% | 53.57% | 65.57% | 78.68% | 78.56% | **10.37%** |

![9-Model Benchmark](figures/model_benchmark.png)

---

## Imbalance Mitigation Ablation (Target-Encoded Random Forest)

Default accuracy hides severe minority-class failure. Post-hoc probability thresholding strictly dominates class-weight retraining without distorting calibrated risk rankings:

| Strategy (Target-Encoded RF) | Accuracy | Macro F1 | Severe-Decline Recall | Severe-Decline Precision |
| :--- | :---: | :---: | :---: | :---: |
| Default (`argmax`, thr = 0.50) | **69.89%** | 49.54% | 0.00% | 0.00% |
| `class_weight="balanced"` (retrained) | 64.96% | 57.67% | 37.58% | 34.52% |
| `class_weight="balanced_subsample"` (retrained) | 65.24% | 57.87% | 37.37% | 34.53% |
| **Post-Hoc Threshold `0.28`** *(Best Macro F1)* | **66.62%** | **59.23%** | 36.93% | **36.31%** |
| Post-Hoc Threshold `0.22` *(Balanced Screening)* | 64.08% | 58.69% | 50.76% | 33.29% |
| Post-Hoc Threshold `0.18` *(High Sensitivity)* | 61.79% | 57.37% | **58.75%** | 30.91% |

<p align="center">
  <img src="figures/confusion_matrix.png" width="48%" alt="Normalized Confusion Matrix"/>
  <img src="figures/threshold_tradeoff.png" width="48%" alt="Threshold Tuning Curve"/>
</p>

---

## Clinical Domain Importance (No Raw Schema Fields)

Relative share of positive permutation importance (OVR ROC-AUC drop, 10 repeats) on the held-out test set, grouped into plain-English clinical domains:

![Clinical Domain Importance](figures/feature_importance.png)

- **Patient baseline dominates:** Pre-admission mobility drives **74.7%** of model discrimination, followed by cognitive & delirium status (**9.3%**), demographics (**6.3%**), and baseline frailty/reserve (**5.4%**).
- **Minimal facility confounding:** Masked hospital/site grouping contributes only **0.1%**, showing predictions rely on patient-level clinical signal rather than site artifacts.

---

## Production Engineering Highlights

Compared to the initial hackathon prototype, this repository hardens the workflow into a clean, reusable ML template:
- **Zero-leak config separation:** Decouples pipeline logic from restricted data schemas via `config.example.yaml` → gitignored `config.yaml`.
- **Leakage-free encoding:** Uses native scikit-learn `TargetEncoder(target_type="multiclass", cv=5)` inside each `Pipeline` rather than scaling nominal/missingness sentinel codes as continuous numbers.
- **No legacy hacks:** Modern `requirements.txt` (Python 3.10+, scikit-learn 1.5+, XGBoost, LightGBM) with zero monkeypatches or saved notebook outputs.
- **Clean imbalance workflow:** Replaces double-stacked oversampling + class weighting with controlled ablations and post-hoc threshold sweeps.

---

## Repository Structure

```text
post-surgical-mobility-prediction/
├── README.md                  # Visual case study + benchmark results
├── writeup.pdf                # Polished 2-page PDF case study (root for 1-click access)
├── pipeline.ipynb             # Schema-agnostic 9-model benchmark (outputs scrubbed)
├── config.example.yaml        # Generic placeholder config (zero real column names)
├── figures/                   # Percentage-only model-evaluation charts & PDF preview
│   ├── writeup_preview.png
│   ├── model_benchmark.png
│   ├── confusion_matrix.png
│   ├── threshold_tradeoff.png
│   └── feature_importance.png
├── requirements.txt           # Pinned modern Python dependencies
├── .gitignore                 # Blocks data/, CSVs, config.yaml, models, logs, extra PDFs
└── LICENSE                    # MIT License (code & original write-up only)
```

## Quick Start (With Your Own Authorized Tabular Dataset)

```bash
pip install -r requirements.txt
cp config.example.yaml config.yaml   # Map keys locally (config.yaml is gitignored)
jupyter notebook pipeline.ipynb
```

## Public References

- [UNSW Health Datathon 2025 — LinkedIn Post](https://www.linkedin.com/feed/update/urn:li:activity:7405845163169918976/)
- [Australian Commission on Safety and Quality in Health Care — Hip Fracture Clinical Care Standard (2023)](https://www.safetyandquality.gov.au/standards/clinical-care-standards/hip-fracture-clinical-care-standard)
- [UNSW Health Datathon 2025](https://www.unsw.edu.au/)

*License: [MIT](LICENSE) (applies to code and original documentation only; no competition data is distributed).*
