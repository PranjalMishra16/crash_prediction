# 🚗 Predicting Crash Outcomes

**What U.S. crash data from 1997–2002 tells us about who survives**

An end-to-end data analytics project combining ETL, clustering, classification, and regression to predict fatality and injury severity from police-reported crash data.

---

## 📋 Project Overview

This project analyzes the **NASS-CDS crash dataset (1997–2002)** to uncover patterns in crash severity and build machine learning models that predict accident outcomes. It combines **exploratory data analysis**, **unsupervised learning** (K-Means + PCA), and **supervised learning** (logistic regression, decision tree, linear regression) to answer three questions:

1. What crash characteristics most increase the probability of death?
2. Do crashes naturally group into distinct, identifiable risk profiles?
3. How well can injury severity be predicted from crash features alone?

The audience is **policymakers, automakers, insurers, and public-health teams** — every percentage point of fatality risk translates to real lives.

---

## 📊 The Dataset

**Source:** NASS-CDS (front-seat occupants in tow-away crashes), 1997–2002

| Metric | Value |
|---|---|
| Police-reported crashes | **26,217** |
| Features per record | **16** |
| Fatality rate (imbalanced) | **4.5%** |

**Features include:**
- **Crash conditions** — impact speed band, frontal vs. side
- **Safety equipment** — airbag available, airbag deployed, seatbelt use
- **Occupant info** — age, sex, role (driver/passenger)
- **Vehicle context** — vehicle year, accident year
- **Outcome** — survived/died, injury severity (0–4)

---

## 🛠️ Tech Stack

- **Python** — core language
- **SQLite + SQL** — ETL and data querying
- **Pandas, NumPy** — data manipulation
- **Scikit-learn** — clustering, classification, regression
- **Matplotlib / Seaborn** — visualization

---

## 🔍 Approach

A five-stage end-to-end analytics pipeline:

| # | Stage | Methods |
|---|---|---|
| 01 | **ETL** | SQLite + SQL queries |
| 02 | **Cluster** | K-Means (k=3) + PCA for dimensionality reduction |
| 03 | **Classify** | Logistic Regression + Decision Tree (survival) |
| 04 | **Regress** | Linear regression (0–4 injury severity) |
| 05 | **Interpret** | Stakeholder-focused insights |

**Why these methods?** The dataset has mixed numeric + categorical features and an imbalanced binary outcome. Classification (logistic + tree) predicts survival, K-Means surfaces unlabeled crash patterns, and linear regression tests how well a 0–4 severity score can be predicted.

---

## 📈 Key Findings

### 🚨 Finding 01 — Impact speed is the single biggest killer

> **63× higher fatality risk at 55+ km/h vs. 1–9 km/h**

The relationship is non-linear: every speed band roughly triples risk over the previous one. Strong support for speed-management policy.

### 🧩 Finding 02 — Three distinct crash profiles emerge

K-Means (k=3) on standardized features revealed:

| Cluster | Size | Profile |
|---|---|---|
| **0** | 8,797 | Modern airbag-equipped cars, mixed speeds — moderate risk |
| **1** | 5,539 | Newer vehicles, low-speed impacts, high seatbelt use — **safest** |
| **2** | 11,727 | Older vehicles (pre-airbag), more high-speed crashes — **highest risk** |

### ⚖️ Finding 03 — Logistic Regression vs. Decision Tree

- **Decision Tree wins on paper** — accuracy 1.00, F1 0.94. But fatalities are rare, so accuracy is misleading.
- **Logistic Regression wins for safety** — 95% recall on fatalities vs. 91%. It catches more of the people we can't afford to miss.

### 📉 Finding 04 — Predicting injury severity is harder

- **R² = 0.28** — linear regression explains ~28% of variance in injury severity
- **MSE = 1.16** — on a 0–4 scale, predictions land within ~1 level on average

Severity is genuinely multi-factor — no single variable strongly correlates with it (confirmed by the correlation heatmap). The model captures the trend but can't pin down exact outcomes. That's a real-world finding, not a modeling failure.

---

## 🎯 Recommendations by Stakeholder

- **Policymakers** — Continue investing in speed-management and seatbelt enforcement. The data shows the largest mortality reductions come from the speed lever.
- **Automakers** — The pre-airbag cluster's 5.7% fatality rate is direct evidence that modern safety tech meaningfully saves lives — keep advancing it.
- **Insurers** — Use crash characteristics (speed band, frontal vs. side, vehicle age) alongside demographic factors for more accurate risk pricing.
- **Public health** — Target outreach at drivers of older vehicles — clustering identifies them as the highest-fatality-rate group in the data.

---

## 📂 Project Structure

```
├── notebook.ipynb       # Main analysis and modeling
├── presentation.pptx    # Project explanation
└── README.md            # Documentation
```

---

## 🚀 How to Run

1. **Install dependencies**
   ```bash
   pip install pandas numpy scikit-learn matplotlib seaborn
   ```

2. **Run the notebook**
   ```bash
   jupyter notebook
   ```

---

## 💡 Future Improvements

- Implement advanced models (Random Forest, XGBoost)
- Perform hyperparameter tuning
- Improve feature engineering
- Use cross-validation for better evaluation
- Apply class-imbalance techniques (SMOTE, class weights) given the 4.5% fatality rate
- Expand dataset beyond 1997–2002 for improved generalization

---

## 👤 Author

**Pranjal Mishra**
Northeastern University · ALY-2100 · Prof. Ravi Chamarti · Spring 2026
