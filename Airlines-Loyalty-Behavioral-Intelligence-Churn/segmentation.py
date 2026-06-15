import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import joblib

def main():
    print("Loading data for segmentation...")
    train_df = pd.read_csv('train_data.csv')
    
    # Features for segmentation
    # Focus on behavioral and high-level demographics
    seg_features = [
        'Salary', 
        'Hist_Total_Flights', 
        'Hist_Distance', 
        'Hist_Points_Redeemed', 
        'Hist_Points_Accumulated'
    ]
    
    X_seg = train_df[seg_features].fillna(0)
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_seg)
    
    # K-Means Clustering
    print("Training K-Means with k=4...")
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_scaled)
    
    train_df['Cluster'] = clusters
    
    # Analyze Clusters
    print("\nCluster Profiling:")
    cluster_means = train_df.groupby('Cluster')[seg_features].mean()
    print(cluster_means)
    
    # Let's map cluster IDs to human-readable persona names based on averages
    # We will do this dynamically in the Streamlit app based on the centroids, 
    # but let's just save the model and scaler here.
    
    joblib.dump(kmeans, 'kmeans_model.pkl')
    joblib.dump(scaler, 'seg_scaler.pkl')
    print("\nSaved kmeans_model.pkl and seg_scaler.pkl")
    
    # Let's also do a quick correlation check for CLV
    print("\n--- CLV Correlation Analysis ---")
    corr = train_df[['CLV'] + seg_features].corr()
    print(corr['CLV'].sort_values(ascending=False))

if __name__ == "__main__":
    main()
