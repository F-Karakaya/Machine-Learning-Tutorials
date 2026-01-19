import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import AgglomerativeClustering
from sklearn.datasets import make_blobs
from scipy.cluster.hierarchy import dendrogram, linkage

def run_hierarchical_clustering_demo():
    print("--- Hierarchical Clustering Demo ---")

    # 1. Generate Synthetic Data
    X, _ = make_blobs(n_samples=50, centers=3, n_features=2, random_state=42, cluster_std=1.5)

    # 2. Visualize the Dendrogram (Helper from SciPy)
    # This shows how clusters are merged step-by-step
    plt.figure(figsize=(12, 5))
    plt.title("Hierarchical Clustering Dendrogram")
    # 'ward' minimizes the variance of the clusters being merged
    dendrogram(linkage(X, method='ward'))
    plt.xlabel("Sample Index")
    plt.ylabel("Distance")
    
    plt.savefig('dendrogram_plot.png')
    print("Dendrogram saved to 'dendrogram_plot.png'")

    # 3. Train Model (Agglomerative)
    # We can choose k based on the dendrogram, or pick a number
    k = 3
    model = AgglomerativeClustering(n_clusters=k, linkage='ward')
    model.fit(X)
    labels = model.labels_

    # 4. Visualize Clusters
    plt.figure(figsize=(10, 6))
    plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='rainbow', s=70, edgecolor='k')
    plt.title(f'Hierarchical Clustering (Agglomerative, k={k})')
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    
    plt.savefig('hierarchical_clusters.png')
    print("Cluster plot saved to 'hierarchical_clusters.png'")

if __name__ == "__main__":
    run_hierarchical_clustering_demo()
