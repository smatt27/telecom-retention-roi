# VIP Churn Shield 🛡️

**Proactive churn prevention and ROI-driven handset renewal strategy for high-value telecom customers using XGBoost and SHAP.**

![Python](https://img.shields.io/badge/Python-3.10%2B-0F2537?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-0D9488)
![SHAP](https://img.shields.io/badge/Explainability-SHAP-D9483B)
![Course](https://img.shields.io/badge/GCI%20World-2026-334155)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/vip-churn-shield/blob/main/code/Codehip.ipynb)
&nbsp;
**[View Executive Presentation (PDF)](summary/Diapositi.pdf)**

---

## Executive Summary

Wireless telecom operators face high customer acquisition costs, making proactive retention of high-value (VIP) subscribers a critical profitability lever. This project builds an end-to-end early warning and commercial prioritization pipeline on a 100,000-customer telecom dataset to detect churn risk **31–60 days in advance**, explain its drivers with **SHAP**, and translate predictions into a targeted **handset upgrade pilot** with quantified unit economics.

| Key Pilot Metric *(30% Test Sample)* | Value | Strategic Meaning |
| :--- | :--- | :--- |
| **Target Segment** | **1,305 VIP customers** | Top-20% spenders, `P(churn) >= 0.50`, device age `> 350 days` |
| **Capped Campaign Budget** | **$130,500.00 USD** | Up to $100 handset upgrade subsidy per targeted customer |
| **Preserved Annual Revenue** | **$547,365.34 USD** | Assuming 30% retention (391 saved VIPs, 12-month renewal) |
| **Projected Net Annual Benefit** | **$416,865.34 USD** | Preserved revenue minus campaign subsidy cost *(pre-OpEx)* |
| **Annual ROI** | **319.4%** | ~$3.2 return per $1 invested |
| **Gross Payback Period** | **2.86 months (~86 days)** | Recovered in under one quarter |
| **Break-Even Conversion** | **94 customers (7.2%)** | Minimum retention needed to avoid losses |
| **Contribution Margin Floor** | **23.8%** | Minimum operating margin required for profitability |

> **Calculation Note:** Revenue preservation assumes a 30% retention rate and a 12-month horizon prior to deducting ongoing service operating costs.

---

## Business Problem & Hypothesis

### Problem Statement
How can a telecom operator allocate a limited retention budget to protect recurring revenue from high-value customers likely to cancel within the next 31–60 days?

### Core Hypothesis
High-value customers experiencing **recent usage decline (`change_mou`)** and **aging devices (`eqpdays`)** carry an elevated churn risk. Combining an **XGBoost Classifier** with **economic-value filtering** enables proactive technology-refresh campaigns that outperform untargeted retention spending.

### Key EDA Findings
Isolated metrics do not cleanly separate churners from retained customers:
- **Network friction (`drop_vce_Mean + blck_vce_Mean`):** Retained customers averaged **10.21** incidents/month vs. **9.74** for churners.
- **Churn rate by billing tier:** Regular customers **49.83%** vs. VIP Top 20% (**`rev_Mean >= $78.83/month`**, 19,929 customers) **48.47%**.
- **Revenue at risk in critical VIPs:** **9,762** VIP customers suffered a usage drop `> 20%` (`change_mou < -20`), showing a **49.54%** churn rate and putting **$602,165.13 USD/month** (`> $7.2M USD/year`) of recurring revenue at risk (**$611,512** retained vs. **$602,165** lost).

These flat bivariate rates justify using a non-linear ensemble model (**XGBoost**) to capture multi-feature interactions.

---

## Dataset Overview

Two relational tables joined via `Customer_ID` into a `100,000 × 100` analysis dataset:

| File | Granularity | Contents |
| :--- | :--- | :--- |
| `Client.csv` | 1 row per customer | Account tenure, plan, handset age/price, demographics (`100,000 × 50`) |
| `Record.csv` | 1 row per customer | Monthly usage, billing, call-quality metrics, and `churn` target (`100,000 × 51`) |

- **Target variable:** `churn` (`1` = canceled within 31–60 days after observation; overall churn rate: **49.56%**).
- **Missing values:** `< 0.9%` in core hypothesis columns (`change_mou`: 891, `change_rev`: 891, `rev_Mean`: 357).
- **Data Policy:** Raw CSV files are **not included** in this repository.

---

## Methodology & Model Performance

### Preprocessing & Feature Engineering
1. Dropped `Customer_ID` to prevent memorization/overfitting.
2. Encoded categorical variables via `LabelEncoder` and imputed remaining missing numerical features with median values.
3. Created business-aligned features:
   - `incidence_net = drop_vce_Mean + blck_vce_Mean`
   - `is_avalue`: Top 20% monthly revenue (`rev_Mean >= $78.83/month` with zero-imputation; `$78.71/month` with median imputation)
   - `critical_drop`: usage drop `> 20%` (`change_mou < -20`)
4. **Split:** Stratified **70% Train (70,000)** / **30% Test (30,000)** preserving the ~50/50 target balance (`random_state=42`).

### Model Specification & Test Results
**Model:** `XGBoost Classifier` (`n_estimators=300`, `learning_rate=0.05`, `max_depth=6`, `eval_metric='logloss'`, `random_state=42`)

| Evaluation Metric | Score (30k Unseen Test Set) |
| :--- | :--- |
| **Accuracy** | **63.69%** (`0.6369`) |
| **ROC-AUC** | **0.6932** |
| **Recall (Churn = 1)** | **~65%** (`9,637 / 14,869`) |
| **Precision (Churn = 1)** | **63%** (`9,637 / 15,298`) |

**Confusion Matrix (Test Set = 30,000):**

| | Predicted: Stay (0) | Predicted: Churn (1) |
| :--- | :---: | :---: |
| **Actual: Stay (0)** | **9,470** | 5,661 |
| **Actual: Churn (1)** | 5,232 | **9,637** |

---

## Explainability with SHAP

Using `shap.TreeExplainer`, global summary and dependence plots (available in [`code/Codehip.ipynb`](code/Codehip.ipynb) and [`summary/Diapositi.pdf`](summary/Diapositi.pdf)) highlight the main drivers:

1. **`eqpdays` (Device Age — #1 Driver):** Sharp upward shift in churn risk around **300–350 days**, supporting a proactive handset renewal incentive.
2. **`months` (Customer Tenure — #2 Driver):** Inverse relationship; newer subscribers show higher churn risk.
3. **`mou_Mean` & `change_mou` (Usage Level & Trend):** Low baseline minutes and sharp negative drops push predictions toward churn.
4. **Complementary Signals:** `hnd_price`, `uniqsubs`, `drop_vce_Mean`, and `ovrmou_Mean`.

---

## Retention Proposal & Threshold Sensitivity

### Primary Pilot Proposal (`P(churn) >= 0.50` & `eqpdays > 350`)
- **Audience:** 1,305 VIP customers in the 30% validation set (average ARPU: **$116.66/month**).
- **Offer:** Up to **$100 USD** subsidy toward a new device, tied to a **12-month contract renewal**.
- **Unit Economics:** Effective cost per retained customer = **$333.76 USD** (at 30% conversion); **Net Annual Profit = $416,865.34 USD**; **ROI = 319.4%**.
- **Full-Base Equivalent (100,000 customers):** ~4,350 VIPs, ~$435,000 budget, ~$1.39M projected net annual benefit (same ROI and 86-day payback).

### Sensitivity Analysis: Expanded Rule (`eqpdays > 350` OR `critical_drop == 1`)

| Probability Cutoff | Test Target (30%) | Full Base Est. (100%) | Avg ARPU ($/mo) | Net Benefit Test ($) | Net Benefit Est. 100% ($) | ROI (%) | Break-Even (%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `>= 0.40` | 2,910 | 9,700 | $121.68 | $983,732.30 | $3,279,107.68 | 338.1% | 6.87% |
| `>= 0.45` | 2,503 | 8,343 | $121.88 | $846,614.89 | $2,822,049.64 | 338.2% | 6.87% |
| `>= 0.50` | 2,051 | 6,836 | $121.64 | $692,604.17 | $2,308,680.55 | 337.7% | 6.87% |
| `>= 0.55` | 1,574 | 5,246 | $121.14 | $528,743.25 | $1,762,477.49 | 335.9% | 6.93% |
| `>= 0.60` | 1,118 | 3,726 | $121.34 | $375,974.05 | $1,253,246.82 | 336.3% | 6.89% |
| `>= 0.65` | 722 | 2,406 | $118.92 | $236,045.49 | $786,818.31 | 326.9% | 7.06% |

> Higher thresholds (`>= 0.65`) minimize upfront pilot capital while preserving strong ROI (`326.9%`).

---

## Risks & Recommended Next Steps

- **Conversion Risk:** Projections assume 30% acceptance, buffered by the **7.2% break-even** floor.
- **Margin Cannibalization:** Mitigated via a **12-month renewal** requirement and verifying contribution margin exceeds **23.8%**.
- **Causal Validation:** Run a 60-day **A/B test** (80% treatment / 20% control) before scaling to the full customer base.
- **Modeling Improvements:** Benchmark XGBoost against LightGBM / Logistic Regression and monitor model drift quarterly.

---

## Repository Structure

```text
vip-churn-shield/
├── code/
│   └── Codehip.ipynb       # Full analysis, XGBoost training, SHAP & ROI calculations
├── summary/
│   └── Diapositi.pdf       # Final executive presentation
└── README.md
```

---

## How to Reproduce

```bash
# 1. Clone the repository
git clone [https://github.com/YOUR_USERNAME/vip-churn-shield.git](https://github.com/YOUR_USERNAME/vip-churn-shield.git)
cd vip-churn-shield

# 2. Install required libraries
pip install pandas numpy scikit-learn xgboost shap matplotlib seaborn

# 3. Place Client.csv and Record.csv locally (update the data path in the notebook
#    if running outside Google Drive)

# 4. Run the notebook from top to bottom
jupyter notebook code/Codehip.ipynb
```

---

## References & Acknowledgments

- **Course & Dataset:** GCI World 2026 September — Matsuo-Iwasawa Lab, The University of Tokyo (Company A anonymous telecom dataset).
- **SHAP Documentation:** https://shap.readthedocs.io/en/latest/
- **SHAP Paper:** Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions*. NeurIPS.
- 
---

## Author

**Matias Ezequiel Sucharkiewicz**  
*GCI World 2026 Final Project — Data Science & Business Strategy*
