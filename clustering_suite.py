import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

def run_clustering_pipeline():
    print("--- 1. Generating Synthetic Customer Metric Data Matrix ---")
    np.random.seed(42)
    n_customers = 200

    # Creating dataset simulating customer metrics
    df = pd.DataFrame({
        'CustomerID': range(1001, 1001 + n_customers),
        'MonthlyCharges': np.random.uniform(300, 1500, n_customers),
        'PaymentDelayDays': np.random.randint(0, 30, n_customers)
    })

    print(f"Loaded {len(df)} records into Pandas DataFrame successfully.\n")

    print("--- 2. Executing Unsupervised K-Means Machine Learning ---")
    # Extract feature matrix X
    X = df[['MonthlyCharges', 'PaymentDelayDays']].values

    # Initialize K-Means model with 3 clusters
    n_clusters = 3
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df['ClusterSegment'] = kmeans.fit_predict(X)

    print("--- 3. Cluster Segment Summary Analysis ---")
    for i in range(n_clusters):
        segment = df[df['ClusterSegment'] == i]
        avg_charge = segment['MonthlyCharges'].mean()
        avg_delay = segment['PaymentDelayDays'].mean()
        print(f"Segment {i} (Count: {len(segment)}): Avg Charges = ₹{avg_charge:.2f}, Avg Delay = {avg_delay:.1f} days")

    print("\n--- 4. Generating Visualization Plot ---")
    plt.figure(figsize=(8, 5))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    
    for i in range(n_clusters):
        plt.scatter(X[df['ClusterSegment'] == i, 0], X[df['ClusterSegment'] == i, 1], 
                    s=50, c=colors[i], label=f'Cluster {i}')

    # Plot Cluster Centroids
    plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], 
                s=200, c='black', marker='X', label='Centroids')

    plt.title('AI-Inclusive Customer Behavior Clustering Suite')
    plt.xlabel('Monthly Charges (₹)')
    plt.ylabel('Payment Delay Days')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    
    # Save output plot locally
    plt.savefig('cluster_visualization.png')
    print("Plot successfully saved as 'cluster_visualization.png'.")

if __name__ == '__main__':
    run_clustering_pipeline()