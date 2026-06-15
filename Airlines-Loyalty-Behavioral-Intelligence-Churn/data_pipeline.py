import pandas as pd
import numpy as np
import os
import datetime

datasets_dir = r"d:\summer4thsem\IITGProject\datasets"

def clean_loyalty_history():
    print("Cleaning Customer Loyalty History...")
    path = os.path.join(datasets_dir, "Customer Loyalty History.csv")
    df = pd.read_csv(path)
    
    # Fix column name if BOM is present
    if '\ufeffLoyalty Number' in df.columns:
        df.rename(columns={'\ufeffLoyalty Number': 'Loyalty Number'}, inplace=True)
        
    # 1. Fix negative salaries
    df['Salary'] = df['Salary'].abs()
    
    # 2. Impute missing salaries for College graduates
    # We will use the median salary grouped by Loyalty Card and Gender from non-missing records
    median_salaries = df[df['Salary'].notnull()].groupby(['Loyalty Card', 'Gender'])['Salary'].median()
    
    def fill_salary(row):
        if pd.isnull(row['Salary']):
            try:
                return median_salaries[row['Loyalty Card'], row['Gender']]
            except KeyError:
                return df['Salary'].median() # Fallback
        return row['Salary']
        
    df['Salary'] = df.apply(fill_salary, axis=1)
    
    # Create Date columns
    df['Enrollment Date'] = pd.to_datetime(df['Enrollment Year'].astype(str) + '-' + df['Enrollment Month'].astype(str).str.zfill(2) + '-01')
    
    # Cancellation Date
    df['Cancellation Date'] = pd.NaT
    mask = df['Cancellation Year'].notnull()
    df.loc[mask, 'Cancellation Date'] = pd.to_datetime(df.loc[mask, 'Cancellation Year'].astype(int).astype(str) + '-' + df.loc[mask, 'Cancellation Month'].astype(int).astype(str).str.zfill(2) + '-01')
    
    return df

def load_flight_activity():
    print("Loading Customer Flight Activity...")
    path = os.path.join(datasets_dir, "Customer Flight Activity.csv")
    df = pd.read_csv(path)
    
    if '\ufeffLoyalty Number' in df.columns:
        df.rename(columns={'\ufeffLoyalty Number': 'Loyalty Number'}, inplace=True)
        
    df['Activity Date'] = pd.to_datetime(df['Year'].astype(str) + '-' + df['Month'].astype(str).str.zfill(2) + '-01')
    return df

def engineer_features(loyalty_df, flight_df, as_of_date_str, target_months=6):
    print(f"Engineering features as of {as_of_date_str}...")
    as_of_date = pd.to_datetime(as_of_date_str)
    target_end_date = as_of_date + pd.DateOffset(months=target_months)
    
    # Only include customers who enrolled before the as_of_date
    active_customers = loyalty_df[loyalty_df['Enrollment Date'] < as_of_date].copy()
    
    # And haven't cancelled BEFORE the as_of_date
    active_customers = active_customers[(active_customers['Cancellation Date'].isnull()) | (active_customers['Cancellation Date'] >= as_of_date)]
    
    # Features (from activities strictly before as_of_date)
    historical_activity = flight_df[flight_df['Activity Date'] < as_of_date]
    
    # Target (from activities in the target window)
    target_activity = flight_df[(flight_df['Activity Date'] >= as_of_date) & (flight_df['Activity Date'] < target_end_date)]
    
    # --- Target Calculation ---
    # Churn = Explicitly cancelled in target window OR 0 flights and 0 points redeemed in target window
    target_agg = target_activity.groupby('Loyalty Number').agg({
        'Total Flights': 'sum',
        'Points Redeemed': 'sum'
    }).reset_index()
    
    # Merge with active customers to find silent churners
    churn_df = pd.merge(active_customers[['Loyalty Number', 'Cancellation Date']], target_agg, on='Loyalty Number', how='left')
    churn_df['Total Flights'].fillna(0, inplace=True)
    churn_df['Points Redeemed'].fillna(0, inplace=True)
    
    # Explicit churn
    explicit_churn = (churn_df['Cancellation Date'] >= as_of_date) & (churn_df['Cancellation Date'] < target_end_date)
    # Silent churn
    silent_churn = (churn_df['Total Flights'] == 0) & (churn_df['Points Redeemed'] == 0) & (churn_df['Cancellation Date'].isnull() | (churn_df['Cancellation Date'] >= target_end_date))
    
    churn_df['Target_Churn'] = (explicit_churn | silent_churn).astype(int)
    
    # --- Feature Aggregation ---
    # Aggregate all-time history
    hist_agg = historical_activity.groupby('Loyalty Number').agg({
        'Total Flights': 'sum',
        'Distance': 'sum',
        'Points Accumulated': 'sum',
        'Points Redeemed': 'sum',
        'Dollar Cost Points Redeemed': 'sum'
    }).reset_index()
    hist_agg.rename(columns={
        'Total Flights': 'Hist_Total_Flights',
        'Distance': 'Hist_Distance',
        'Points Accumulated': 'Hist_Points_Accumulated',
        'Points Redeemed': 'Hist_Points_Redeemed',
        'Dollar Cost Points Redeemed': 'Hist_Dollar_Cost'
    }, inplace=True)
    
    # Aggregate last 6 months
    l6m_date = as_of_date - pd.DateOffset(months=6)
    l6m_activity = historical_activity[historical_activity['Activity Date'] >= l6m_date]
    l6m_agg = l6m_activity.groupby('Loyalty Number').agg({
        'Total Flights': 'sum',
        'Distance': 'sum'
    }).reset_index()
    l6m_agg.rename(columns={
        'Total Flights': 'L6M_Total_Flights',
        'Distance': 'L6M_Distance'
    }, inplace=True)
    
    # Merge Features
    features_df = active_customers.copy()
    features_df = pd.merge(features_df, hist_agg, on='Loyalty Number', how='left')
    features_df = pd.merge(features_df, l6m_agg, on='Loyalty Number', how='left')
    
    # Fill NaN for customers with zero flight history
    fill_cols = ['Hist_Total_Flights', 'Hist_Distance', 'Hist_Points_Accumulated', 'Hist_Points_Redeemed', 'Hist_Dollar_Cost', 'L6M_Total_Flights', 'L6M_Distance']
    features_df[fill_cols] = features_df[fill_cols].fillna(0)
    
    # Merge Target
    final_df = pd.merge(features_df, churn_df[['Loyalty Number', 'Target_Churn']], on='Loyalty Number', how='inner')
    
    return final_df

def main():
    loyalty_df = clean_loyalty_history()
    flight_df = load_flight_activity()
    
    # Generate Training Set (As of June 30, 2017)
    train_df = engineer_features(loyalty_df, flight_df, '2017-07-01', target_months=6)
    train_df.to_csv('train_data.csv', index=False)
    print(f"Train data saved: {train_df.shape}")
    
    # Generate Validation Set (As of Dec 31, 2017)
    val_df = engineer_features(loyalty_df, flight_df, '2018-01-01', target_months=6)
    val_df.to_csv('val_data.csv', index=False)
    print(f"Validation data saved: {val_df.shape}")

if __name__ == "__main__":
    main()
