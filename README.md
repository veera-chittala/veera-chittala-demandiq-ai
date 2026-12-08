# DEMANDIQ AI – Intelligent B2B Lead Scoring & Revenue Prediction Platform

Enterprise B2B Go-To-Market (GTM) intelligence, predictive lead/account scoring, experimentation, explainability, and model monitoring platform built with Python, Streamlit, Scikit-learn, Plotly, SHAP, SciPy, and SQLite.

## Project Structure

```
Demandbase_Project/
├── data/
│   ├── leads.csv
│   └── demandiq.db
├── models/
│   ├── demandiq_models.pkl
│   └── lead_scoring_model.pkl
├── notebooks/
│   ├── analysis.py
│   └── eda_summary.png
├── src/
│   ├── __init__.py
│   ├── database.py
│   ├── features.py
│   ├── gtm_analytics.py
│   ├── ml_pipeline.py
│   ├── modules_ui.py
│   └── ui_theme.py
├── app.py
└── README.md
```

## Platform Modules

- **Executive Overview:** KPI summary cards, engagement-decile conversion trends, company tier conversion rates, priority breakdown, probability distribution, and optional `lead_source` attribution.
- **1. Account Intelligence:** Buying-committee depth, industry/region filters, and account-level engagement metrics.
- **2. Buyer Intent Analysis:** Composite Buyer Intent Index (`0–100`) and conversion lift across `Surging`, `Warm`, and `Passive` stages.
- **3. Firmographic Intelligence:** ICP lift and conversion analysis by company size tier (`SMB`, `Mid-Market`, `Enterprise`), industry, and region.
- **4. Technographic Intelligence:** Tech stack penetration and conversion propensity analysis.
- **5. Lead Scoring & Conversion Prediction:** Searchable/sortable lead-ranking engine plus interactive single-lead predictor with SHAP explanations, probabilistic disclaimer, and SQLite persistence.
- **6. Account-Level Scoring & Ranking:** Configurable multi-stakeholder ABM account scoring and quadrant analysis.
- **7. AI Recommendation Engine:** Cosine `NearestNeighbors` converted lookalike discovery and counterfactual Next-Best-Action uplift simulation.
- **8. Customer Segmentation:** Scikit-learn `KMeans` clustering with `PCA` 2D projection and Silhouette evaluation.
- **9. Advertising & Campaign Optimization:** Channel ROAS analysis and `SLSQP` diminishing-returns budget reallocation optimizer.
- **10. Explainable AI (SHAP):** Global SHAP importance, SHAP summary scatter plot, and local lead-level waterfall attributions.
- **11. A/B Testing & Experimentation:** Two-proportion Z-test, 95% confidence intervals, statistical power, and Bayesian Beta posterior simulation.
- **12. Model Monitoring & Data Drift:** Population Stability Index (PSI) and 2-sample Kolmogorov-Smirnov (`ks_2samp`) drift detection.
- **Machine Learning Laboratory:** Stratified benchmarking and 5-fold cross-validation across Logistic Regression, Random Forest Classifier, and Decision Tree Classifier.

## Setup & Execution

```powershell
cd "c:\Users\veera\OneDrive\Documents\Demandbase_Project"
python notebooks/analysis.py
streamlit run app.py
```
