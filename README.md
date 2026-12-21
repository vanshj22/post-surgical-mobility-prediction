<div align="center">

# 🩺 Post-Surgical Mobility Recovery Prediction

**Benchmarking 9 ML architectures to predict 120-day mobility recovery — and exposing the "70% accuracy trap" on high-risk minority patients.**

[![2nd Place — UNSW Health Datathon 2025](https://img.shields.io/badge/2nd%20Place-UNSW%20Health%20Datathon%202025-D95D39?style=for-the-badge)](docs/report.pdf)
[![Origin](https://img.shields.io/badge/Origin-Competition%20Project-0F2942?style=for-the-badge)](#)
[![LinkedIn Post](https://img.shields.io/badge/LinkedIn-Competition%20Recap-0E7C7B?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/feed/update/urn:li:activity:7405845163169918976/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/License-MIT-5C6B73?style=for-the-badge)](LICENSE)

### [📄 Read the 2-Page Executive PDF](docs/report.pdf) &nbsp;·&nbsp; [🧪 Open Pipeline Walkthrough](pipeline.ipynb) &nbsp;·&nbsp; [🔗 LinkedIn Post](https://www.linkedin.com/feed/update/urn:li:activity:7405845163169918976/)

[![2-Page Executive Summary Preview](figures/writeup_preview.png)](docs/report.pdf)

*Click the preview above to open the full 2-page Executive Summary (`docs/report.pdf`).*

</div>

> [!NOTE]
> **Data Privacy & Compliance Notice:** This project uses restricted **UNSW Health Datathon 2025** competition data. To strictly avoid any legal or data-governance risk, **zero datasets, column names, schemas, coding tables, record counts, or site identifiers** are published in this repository. All tables and charts report **aggregate model-evaluation percentages only**, and `pipeline.ipynb` ships as a reusable, schema-agnostic template driven by an untracked local `config.yaml`.

> [!IMPORTANT]
> **The "70% Accuracy Trap":** Default `argmax` models hit **~70% accuracy** and **81.8% OVR ROC-AUC** while catching **0%–10% of severe-decline patients**. Post-hoc probability threshold tuning on the **Target-Encoded Random Forest** (no retraining) lifts **Macro F1 from 49.54% → 59.23%** and **severe-decline recall from 0.00% → 36.93%** at `thr = 0.28` (up to **58.75%** at `thr = 0.18`), outperforming `class_weight="balanced"` retraining on Accuracy, Macro F1, and Precision simultaneously.

---

## Highlights at a Glance

| Metric | Result | Why It Matters |
| :--- | :---: | :--- |
| **Models Benchmarked** | **9** | Linear, trees, boosting, MLP, soft voting & stacking under one protocol |
| **Peak OVR ROC-AUC** | **81.78%** | Soft Voting Ensemble (*81.73% single-model best: Target-Encoded RF*) |
| **Peak Default Accuracy** | **69.99%** | Random Forest (OHE) — yet **0.00%** severe-decline recall under `argmax` |
| **Peak Macro F1** | **59.23%** | Target-Encoded RF @ `thr = 0.28` (**+9.69 pts** vs. default, no retraining) |
| **Screening Recall** | **58.75%** | Target-Encoded RF @ `thr = 0.18` for high-sensitivity risk flagging |

---

## Overview & Pipeline

Predicting whether older patients regain walking independence **120 days after hip-fracture surgery** supports discharge planning and targeted rehabilitation. This benchmark frames recovery as a **three-tier outcome** (*Same or Better* · *Worse, Ambulatory* · *Wheelchair / Bedbound*) with strict **Time-Zero discipline** (acute hospital discharge cutoff) and **5-fold cross-fitted Target Encoding**.

```mermaid
flowchart LR
    A["Authorized Table<br/>(untracked config.yaml)"] --> B["Cohort & Time-Zero<br/>Gate"]
    B --> C["5-Fold OOF<br/>Target Encoding"]
    C --> D["9-Model<br/>Benchmark"]
    D --> E["Threshold Tuning &<br/>Domain Importance"]
```

---

## 9-Model Benchmark

Evaluated on a held-out stratified 20% test set under default `argmax` (*aggregate percentages only; zero sample counts disclosed*):

| Model Architecture | Accuracy | Macro F1 | OVR AUC | 5-Fold AUC | Tail Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Voting Ensemble (Soft)** * | 69.74% | 49.72% | **81.78%** | 81.66% | 0.43% |
| **Random Forest (Target-Encoded)** | 69.89% | 49.54% | 81.73% | 81.55% | 0.00% |
| **XGBoost** | 69.44% | 50.17% | 81.67% | 81.54% | 1.51% |
| **Random Forest (OHE)** | **69.99%** | 49.61% | 81.66% | 81.65% | 0.00% |
| **Stacking Ensemble** | 68.88% | **54.04%** | 81.28% | — | 9.94% |
| **LightGBM** | 69.36% | 51.60% | 81.20% | 81.14% | 4.10% |
| **Neural Network (MLP)** | 69.05% | 49.20% | 81.17% | 81.20% | 0.43% |
| **Logistic Regression (L2)** | 68.52% | 50.82% | 80.97% | 80.69% | 3.67% |
| **Decision Tree** | 67.99% | 53.57% | 78.68% | 78.56% | **10.37%** |

*\* Peak OVR ROC-AUC (one-vs-rest macro). Tail Recall = sensitivity on the wheelchair/bedbound minority tier. Stacking outer 5-fold CV AUC omitted to avoid 25x nested fits.*

![9-Model Benchmark](figures/model_benchmark.png)

---

## Threshold Tuning & Domain Drivers

<p align="center">
  <img src="figures/threshold_tradeoff.png" width="49%" alt="Post-Hoc Threshold Tuning"/>
  <img src="figures/feature_importance.png" width="49%" alt="Clinical Domain Permutation Importance"/>
</p>

- **Thresholding dominates retraining:** At `thr = 0.28`, Target-Encoded RF beats `class_weight="balanced"` on **Accuracy** (+1.7 pts), **Macro F1** (+1.6 pts), and **Precision** (+1.8 pts) without distorting base probability rankings.
- **Patient baseline dominates signal:** Pre-admission mobility drives **74.7%** of permutation importance, followed by cognitive & delirium status (**9.3%**), demographics (**6.3%**), and baseline frailty/reserve (**5.4%**).
- **Minimal site confounding:** Masked hospital/site grouping accounts for just **0.1%**, indicating predictions reflect patient-level risk rather than facility artifacts.

---

<details>
<summary><b>🔍 Technical Details: Confusion Matrix, Imbalance Ablation & Repository Structure</b></summary>

### Row-Normalized Confusion Matrix (Default `argmax`)

<p align="center">
  <img src="figures/confusion_matrix.png" width="58%" alt="Normalized Confusion Matrix"/>
</p>

### Imbalance Mitigation Ablation (Target-Encoded Random Forest)

| Strategy | Accuracy | Macro F1 | Tail Recall | Tail Precision |
| :--- | :---: | :---: | :---: | :---: |
| Default (`argmax`, `thr = 0.50`) | **69.89%** | 49.54% | 0.00% | 0.00% |
| `class_weight="balanced"` | 64.96% | 57.67% | 37.58% | 34.52% |
| `class_weight="balanced_subsample"` | 65.24% | 57.87% | 37.37% | 34.53% |
| **Post-Hoc Threshold `0.28`** | **66.62%** | **59.23%** | 36.93% | **36.31%** |
| Post-Hoc Threshold `0.22` | 64.08% | 58.69% | 50.76% | 33.29% |
| Post-Hoc Threshold `0.18` | 61.79% | 57.37% | **58.75%** | 30.91% |

### Engineering Upgrades Post-Datathon
- **Config/schema separation:** `pipeline.ipynb` reads an untracked `config.yaml` (`config.example.yaml` template) — zero hardcoded paths or restricted schema columns.
- **Leakage-free encoding:** Native scikit-learn `TargetEncoder(target_type="multiclass", cv=5)` inside each `Pipeline`; nominal codes never scaled as continuous integers.
- **Clean modern stack:** Python 3.10+, `scikit-learn>=1.5`, XGBoost & LightGBM — zero legacy monkeypatches or committed outputs.

### Repository Tree

```text
post-surgical-mobility-prediction/
├── README.md                  # 60-second visual case study
├── docs/
│   └── report.pdf             # 2-page ReportLab Executive Summary (A4, < 1 MB)
├── figures/                   # 300 DPI aggregate charts + PDF preview banner
│   ├── writeup_preview.png
│   ├── model_benchmark.png
│   ├── threshold_tradeoff.png
│   ├── feature_importance.png
│   └── confusion_matrix.png
├── pipeline.ipynb             # Schema-agnostic 9-model template (outputs scrubbed)
├── config.example.yaml        # Generic placeholder configuration
├── requirements.txt           # Pinned modern dependencies
├── .gitignore                 # Blocks data/, CSVs, models, logs, extra PDFs
└── LICENSE                    # MIT License (code & original write-up only)
```

</details>

---

## Quickstart (Zero-Data Template)

```bash
pip install -r requirements.txt
cp config.example.yaml config.yaml   # Map keys to your own authorized dataset
jupyter notebook pipeline.ipynb
```

## Public References

- [UNSW Health Datathon 2025 — LinkedIn Recap](https://www.linkedin.com/feed/update/urn:li:activity:7405845163169918976/)
- [ACSQHC — Hip Fracture Clinical Care Standard (2023)](https://www.safetyandquality.gov.au/standards/clinical-care-standards/hip-fracture-clinical-care-standard)
- [MIT License](LICENSE) *(applies to code and original documentation only; zero competition data distributed)*
