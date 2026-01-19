import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler

def run_kmeans_demo():
    print("--- k-Means Demo ---")

    # 1. Generate Synthetic Data (Blobs)
    X, _ = make_blobs(n_samples=300, centers=4, cluster_std=0.60, random_state=0)

    # 2. Scale Data (Important for k-Means)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 3. Train Model
    k = 4
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    model.fit(X_scaled)

    # 4. Get Results
    y_kmeans = model.predict(X_scaled)
    centroids = model.cluster_centers_

    # 5. Visualize
    plt.figure(figsize=(10, 6))
    
    # Plot data points colored by cluster
    plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=y_kmeans, s=50, cmap='viridis', label='Data Points')
    
    # Plot centroids
    plt.scatter(centroids[:, 0], centroids[:, 1], c='red', s=200, alpha=0.9, marker='X', label='Centroids')
    
    plt.title(f'k-Means Clustering (k={k})')
    plt.xlabel('Feature 1 (Standardized)')
    plt.ylabel('Feature 2 (Standardized)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.savefig('kmeans_plot.png')
    print("Plot saved to 'kmeans_plot.png'")

if __name__ == "__main__":
    run_kmeans_demo()
