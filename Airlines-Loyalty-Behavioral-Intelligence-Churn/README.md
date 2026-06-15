# Airline Loyalty Behavioral Intelligence

An end-to-end Machine Learning pipeline and interactive Business Intelligence Dashboard designed to transition an airline's loyalty program from a reactive state to a proactive, data-driven customer retention engine.

## 🚀 Overview

Airline loyalty programs generate immense amounts of behavioral data, yet many organizations rely on lagging indicators (like static Customer Lifetime Value) and wait for a customer to formally cancel before attempting retention. 

This project solves this by:
1. **Defining "Silent Churn"**: Recognizing customers who have stopped engaging (0 flights, 0 points redeemed in 6 months) even if they haven't formally closed their account.
2. **Predicting Churn Risk**: Using a Random Forest Classifier trained on historical behavior to predict future disengagement *before* it happens.
3. **Behavioral Segmentation**: Using K-Means clustering to discover 4 unique customer personas based on actual engagement rather than arbitrary card tiers.
4. **Actionable Operations**: Providing a Streamlit dashboard where a non-technical marketing manager can instantly view high-risk customers, simulate ROI, and execute automated retention playbooks.

## 🛠️ Technology Stack
* **Language**: Python 3
* **Data Processing**: Pandas, NumPy
* **Machine Learning**: Scikit-Learn
* **Dashboard / UI**: Streamlit
* **Visualizations**: Plotly Express, Seaborn, Matplotlib

## 📊 Key Findings & Insights
* **The CLV Metric is Broken**: Correlation analysis revealed that the internal `CLV` (Customer Lifetime Value) metric has exactly **0.00 correlation** with actual recent flight activity. Relying on it for future marketing spend is a sunk-cost fallacy.
* **The 4 Behavioral Personas**: By clustering the user base, we found clear distinctions between *VIP Point Hoarders* (highly engaged, high value) and *High Salary Occasional* flyers (buy expensive tickets but rarely fly).
* **Recency vs. Frequency**: The most critical driver of churn wasn't a demographic factor like Age or Salary, but rather the dropoff in flight frequency over the trailing 6 months compared to their historical average.

## 🖥️ Running the Dashboard

The project features a comprehensive 6-page interactive Streamlit dashboard containing executive KPIs, interactive seasonal charts, a priority at-risk queue, and a campaign ROI calculator.

To run the dashboard locally:

1. Ensure you have the required dependencies installed:
   ```bash
   pip install pandas numpy scikit-learn streamlit matplotlib seaborn plotly joblib
   ```
2. Run the application from your terminal:
   ```bash
   streamlit run app.py
   ```

## 📁 Repository Structure
* `data_pipeline.py`: Handles data cleaning (negative salaries, targeted demographic imputation) and feature engineering using a strict chronological split to prevent data leakage.
* `train_model.py`: Trains the Random Forest predictive churn model.
* `segmentation.py`: Executes the K-Means clustering algorithm.
* `generate_notebook.py`: Generates the `analysis_results.ipynb` Jupyter Notebook for interactive data science exploration.
* `app.py`: The main Streamlit dashboard application.

## 📝 Business Recommendations
Based on the modeling, we recommend three actionable strategies:
1. **The VIP Reactivation Playbook**: Direct concierge calls with complimentary upgrades for high-risk *VIP Point Hoarders*.
2. **The Tier Defense Bonus**: Automated 5,000 bonus point offers for high-risk premium tier members (Aurora/Nova) if they book within 14 days.
3. **Decommission Static CLV**: Replace the lagging CLV metric with a "Forward Value Score" heavily weighted by the ML churn probability.
