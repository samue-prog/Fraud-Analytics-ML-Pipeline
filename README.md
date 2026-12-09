# Generative AI for Fraud Detection & AML Compliance

An end-to-end Python prototype for **AI-powered fraud detection, risk tiering, and Anti-Money Laundering (AML) compliance monitoring**. The system combines a generative synthetic transaction simulator, a benchmark of five detection models (including Gaussian Mixture Model oversampling and class-weighted Gradient Boosting), counterfactual explainability, and deterministic analyst alert narratives.

> **Note:** All metrics and datasets in this prototype come from simulated transactions with injected fraud typologies (`seed=42`) to validate the end-to-end pipeline. It is a research/prototype build and is not validated for live production deployment.

---

## System Architecture (4 Stages)

1. **Synthetic Data Generation (`Step 1`):**
   - Generates **120,000 transactions** across **4,000 simulated Kenya-based customers** over 90 days (1 July – 28 September 2026), with 17 columns and a **0.52% fraud rate** (620 fraud cases).
   - Combines three label mechanisms: a **latent logistic risk model** (diffuse signal), **injected typologies** (0.4% *card-testing bursts* and *account takeover* money transfers), and **3% label noise**.
   - Enforces strict **chronological splits**: Train (60% / 72,000 rows), Validation (20% / 24,000 rows), Test (20% / 24,000 rows).

2. **Model Training & Generative Oversampling (`Step 2`):**
   - Compares five approaches: Legacy Rule Engine, Logistic Regression (balanced), Plain Histogram-Based Gradient Boosting, **Class-Weighted Gradient Boosting (Champion)**, and **GMM-Oversampled Gradient Boosting**.
   - **Generative AI Component (GMM):** Fits a 4-component Gaussian Mixture Model to log-transformed fraud features to synthesize 1,092 minority-class training rows while preserving plausible categorical combinations.
   - **Cost-Based Threshold Selection:** Minimizes validation cost assuming **$150 per missed fraud** and **$6 per false alert**.

3. **Compliance Workflow & Explainability (`Step 3`):**
   - Applies a **regulatory override** (`REVIEW-REGULATORY` for transactions $\ge \$10,000$).
   - Routes transactions into risk tiers (`HIGH`, `MEDIUM`, `LOW-WATCH`, `CLEAR`).
   - Generates **counterfactual reason codes** by perturbing single features toward typical values and identifying the top three risk drivers.
   - Produces **deterministic, template-based alert narratives** and daily compliance audit summaries (designed so an LLM constrained to the same structured fields can drop in cleanly in production).

4. **Testing, Robustness & Governance (`Steps 4–6`):**
   - Evaluated on the held-out chronological 20% test set (24,000 transactions, 135 frauds).
   - Includes threshold sensitivity sweeps, analyst capacity analysis (top-K precision), per-segment/channel checks, and a **+30% amount drift stress test**.

---

## Model Benchmark Results (Held-Out Test Set: 24,000 Transactions)

| Model | Precision | Recall | False Alerts | Missed Frauds | Cost (USD) | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Rule Engine (Legacy) | 74.8% | 77.0% | 35 | 31 | $4,860 | n/a |
| Logistic Regression (Balanced) | 84.9% | 74.8% | 18 | 34 | $5,208 | 0.767 |
| Gradient Boosting (Plain) | 96.3% | 76.3% | 4 | 32 | $4,824 | 0.787 |
| **GB with Class Weights (Champion)** | **91.2%** | **77.0%** | **10** | **31** | **$4,710** | **0.784** |
| GB with GMM Oversampling | 98.1% | 76.3% | 2 | 32 | $4,812 | 0.782 |

### Key Findings
* **~70% Fewer False Alerts:** The champion model cuts false positives from **35 to 10** compared to the legacy rule engine at identical recall (**77.0%**).
* **100% Structured Typology Capture:** Caught **48/48** card-testing bursts and **55/55** account takeovers.
* **Analyst Capacity View:** Top 50 alerts achieve **100% precision** (37% of all fraud); top 100 alerts capture **99 frauds (73% recall)**.
* **Diffuse Fraud Limitation:** Caught **1/32** diffuse, low-signal background frauds—demonstrating that richer customer-level rolling behavioral features are required to push recall above ~77%.
* **Drift Stress Test (+30% Amounts):** PR-AUC held steady (`0.781`) and recall remained `77%`, while fixed-threshold false alerts doubled (`10` $\to$ `22`), underscoring the need for regular threshold recalibration.

---

## Compliance Risk Tiers (Test Set Performance)

| Tier | Rule | Transactions | Confirmed Fraud | Fraud Rate | Operational Action |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `REVIEW-REGULATORY` | Amount $\ge \$10,000$ | 0 | n/a | n/a | Compliance officer review & reporting check |
| `HIGH` | Score $\ge 0.93$ | 103 | 102 | 99.0% | Immediate analyst review; consider hold |
| `MEDIUM` | Score $0.465$ to $0.93$ | 11 | 2 | 18.2% | Same-day analyst review |
| `LOW-WATCH` | Score $0.19$ to $0.465$ | 290 | 1 | 0.3% | No alert; add customer to watch list |
| `CLEAR` | Score $< 0.19$ | 23,596 | 30 | 0.1% | No action |

### Example Generated Alert Narrative
```text
Txn 97538 | 2026-09-12 01:06 | customer 2403 | 3,013.92 USD at money_transfer
via atm in NG. Model risk score 0.97 -> HIGH. Drivers: unusually large amount;
amount far above this customer's normal spend; foreign / higher-risk country.
```

---

## Repository Structure

```text
├── data/
│   ├── synthetic_transactions.csv     # 120,000 simulated transactions (seed=42)
│   └── flagged_alerts_sample.csv      # 500-row sample of scored & explained alerts
├── docs/
│   └── project_report.pdf             # Full 6-step technical & governance report
├── src/                               # Pipeline scripts (generation, training, scoring, reporting)
├── requirements.txt
└── README.md
```
*(Update folder/file paths above to match your exact repository layout.)*

---

## Getting Started

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
cd YOUR_REPO_NAME

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the pipeline
python main.py
```

---

## Governance, Ethics & Roadmap

* **Human-in-the-Loop:** The model is strictly advisory—it prioritizes the analyst queue and never autonomously freezes accounts or files Suspicious Activity Reports (SARs), mitigating customer harm and tipping-off risks.
* **Regulatory & Fairness Considerations:** Built with awareness of Kenya's **Data Protection Act, 2019** and AML reporting obligations. Foreign transactions showed a higher false-positive rate (`0.3%` vs. `<0.05%` domestic), requiring fairness audits before any production use.
* **Planned Enhancements:**
  1. True rolling customer-level velocity features (1h, 24h, 7d) to detect diffuse fraud.
  2. Unsupervised anomaly detection (Isolation Forests / Autoencoders) alongside supervised scoring.
  3. Entity-link graph features (shared devices/beneficiaries) for mule and fraud-ring detection.
  4. Probability calibration, analyst feedback loop (active learning), and guardrailed LLM case summaries.
