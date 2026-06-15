import json

notebook = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Comprehensive Airline Loyalty Analysis & Insights\n",
                "This notebook provides an in-depth view of the behavioral and demographic trends within our loyalty program. We explore key performance indicators, churn risk, customer segmentation, and detailed visualizations to support strategic decisions."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import pandas as pd\n",
                "import numpy as np\n",
                "import matplotlib.pyplot as plt\n",
                "import seaborn as sns\n",
                "import joblib\n",
                "import warnings\n",
                "warnings.filterwarnings('ignore')\n",
                "\n",
                "sns.set_theme(style='whitegrid', context='talk')\n",
                "model = joblib.load('churn_model.pkl')\n",
                "kmeans = joblib.load('kmeans_model.pkl')\n",
                "scaler = joblib.load('seg_scaler.pkl')\n",
                "df = pd.read_csv('val_data.csv')\n",
                "flight_df = pd.read_csv('datasets/Customer Flight Activity.csv')\n",
                "\n",
                "print('Assets loaded. Total Validation Members:', len(df))"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 1. Executive Churn Overview\n",
                "First, we predict the churn probability for every active member using our trained Random Forest model. We define 'High Risk' as a >60% probability of leaving."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "cat_features = ['Province', 'Gender', 'Education', 'Marital Status', 'Loyalty Card']\n",
                "num_features = ['Salary', 'CLV', 'Hist_Total_Flights', 'Hist_Distance', \n",
                "                'Hist_Points_Accumulated', 'Hist_Points_Redeemed', 'Hist_Dollar_Cost', \n",
                "                'L6M_Total_Flights', 'L6M_Distance']\n",
                "\n",
                "df['Churn_Prob'] = model.predict_proba(df[cat_features + num_features])[:, 1]\n",
                "df['Risk_Category'] = pd.cut(df['Churn_Prob'], bins=[-0.1, 0.3, 0.6, 1.0], labels=['Low Risk', 'Medium Risk', 'High Risk'])\n",
                "\n",
                "risk_counts = df['Risk_Category'].value_counts()\n",
                "plt.figure(figsize=(8, 8))\n",
                "plt.pie(risk_counts, labels=risk_counts.index, autopct='%1.1f%%', colors=['#2ecc71', '#f1c40f', '#e74c3c'], startangle=140)\n",
                "plt.title('Customer Base Risk Distribution')\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 2. Demographic Breakdown of At-Risk Customers\n",
                "Are certain tiers or regions churning faster than others?"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "fig, axes = plt.subplots(1, 2, figsize=(18, 6))\n",
                "\n",
                "# Risk by Loyalty Card\n",
                "sns.countplot(data=df, x='Loyalty Card', hue='Risk_Category', palette='muted', ax=axes[0])\n",
                "axes[0].set_title('Churn Risk by Loyalty Card Tier')\n",
                "\n",
                "# Risk by Province\n",
                "sns.countplot(data=df, y='Province', hue='Risk_Category', palette='muted', ax=axes[1])\n",
                "axes[1].set_title('Churn Risk by Province')\n",
                "plt.tight_layout()\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 3. Behavioral Segmentation (The 4 Personas)\n",
                "We use machine learning clustering to divide our customers based purely on behavior, ignoring their static loyalty tiers."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "seg_cols = ['Salary', 'Hist_Total_Flights', 'Hist_Distance', 'Hist_Points_Redeemed', 'Hist_Points_Accumulated']\n",
                "df['Cluster'] = kmeans.predict(scaler.transform(df[seg_cols].fillna(0)))\n",
                "persona_map = {0: 'Moderate Flyers', 1: 'High Salary Occasional', 2: 'Low Engagement', 3: 'VIP Point Hoarders'}\n",
                "df['Persona'] = df['Cluster'].map(persona_map)\n",
                "\n",
                "fig, ax = plt.subplots(figsize=(12, 6))\n",
                "sns.scatterplot(data=df, x='Hist_Total_Flights', y='Hist_Points_Accumulated', hue='Persona', alpha=0.6, palette='bright', ax=ax)\n",
                "ax.set_title('Flights vs Points Accumulated by Persona')\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 4. Seasonal Flight Trends\n",
                "When do our customers fly the most? Analyzing the raw flight activity data to identify peak seasonality."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "monthly_flights = flight_df.groupby('Month')['Total Flights'].sum().reset_index()\n",
                "month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']\n",
                "monthly_flights['Month'] = month_names\n",
                "\n",
                "plt.figure(figsize=(12, 5))\n",
                "sns.lineplot(data=monthly_flights, x='Month', y='Total Flights', marker='o', linewidth=2.5, color='royalblue')\n",
                "plt.title('Aggregate Seasonal Flight Volume')\n",
                "plt.ylabel('Total Flights Booked')\n",
                "plt.grid(True, linestyle='--')\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 5. The CLV Critique (Why CLV is misleading)\n",
                "Does a high Customer Lifetime Value (CLV) mean the customer is actually flying frequently?"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "fig, axes = plt.subplots(1, 2, figsize=(18, 6))\n",
                "sns.regplot(data=df.sample(2000), x='CLV', y='Hist_Total_Flights', scatter_kws={'alpha':0.3}, line_kws={'color':'red'}, ax=axes[0])\n",
                "axes[0].set_title('CLV vs Historical Flights (No Correlation)')\n",
                "\n",
                "sns.regplot(data=df.sample(2000), x='CLV', y='Hist_Points_Redeemed', scatter_kws={'alpha':0.3}, line_kws={'color':'red'}, ax=axes[1])\n",
                "axes[1].set_title('CLV vs Points Redeemed (No Correlation)')\n",
                "plt.tight_layout()\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 6. Retention ROI Simulation\n",
                "Visualizing how cost per contact and conversion rates impact our total saved revenue."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "high_risk_count = len(df[df['Churn_Prob'] > 0.6])\n",
                "costs = np.arange(5, 50, 5)\n",
                "conversions = np.linspace(0.05, 0.25, 5)\n",
                "roi_matrix = np.zeros((len(costs), len(conversions)))\n",
                "\n",
                "avg_value = 800\n",
                "for i, c in enumerate(costs):\n",
                "    for j, conv in enumerate(conversions):\n",
                "        total_cost = high_risk_count * c\n",
                "        saved_rev = high_risk_count * conv * avg_value\n",
                "        roi_matrix[i, j] = ((saved_rev - total_cost) / total_cost) * 100\n",
                "\n",
                "plt.figure(figsize=(10, 6))\n",
                "sns.heatmap(roi_matrix, annot=True, fmt='.0f', cmap='RdYlGn', \n",
                "            xticklabels=[f'{int(x*100)}%' for x in conversions], \n",
                "            yticklabels=[f'${x}' for x in costs])\n",
                "plt.title('Campaign Net ROI (%) Matrix')\n",
                "plt.xlabel('Campaign Conversion Rate')\n",
                "plt.ylabel('Cost per Intervention ($)')\n",
                "plt.show()"
            ]
        }
    ],
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "codemirror_mode": {"name": "ipython", "version": 3},
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "name": "python",
            "nbconvert_exporter": "python",
            "pygments_lexer": "ipython3",
            "version": "3.9.0"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

with open(r'd:\summer4thsem\IITGProject\analysis_results.ipynb', 'w') as f:
    json.dump(notebook, f, indent=2)

print("Comprehensive notebook generated successfully.")
