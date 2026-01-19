import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler

def run_pca_demo():
    print("--- PCA Demo ---")

    # 1. Load Data (Iris has 4 dimensions/features)
    data = load_iris()
    X = data.data
    y = data.target
    target_names = data.target_names

    print(f"Original shape: {X.shape}")

    # 2. Scale Data (CRITICAL for PCA)
    # PCA is sensitive to the scale of the features
    X_scaled = StandardScaler().fit_transform(X)

    # 3. Apply PCA
    # Reduce from 4 dimensions to 2
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)

    print(f"Reduced shape: {X_pca.shape}")
    print(f"Explained Variance Ratio: {pca.explained_variance_ratio_}")
    print(f"Total Variance Preserved: {sum(pca.explained_variance_ratio_):.2f}")

    # 4. Visualize
    plt.figure(figsize=(10, 6))
    colors = ['navy', 'turquoise', 'darkorange']
    lw = 2

    for color, i, target_name in zip(colors, [0, 1, 2], target_names):
        plt.scatter(X_pca[y == i, 0], X_pca[y == i, 1], color=color, alpha=.8, lw=lw,
                    label=target_name)
    
    plt.legend(loc='best', shadow=False, scatterpoints=1)
    plt.title('PCA of Iris Dataset')
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.grid(True, alpha=0.3)
    
    plt.savefig('pca_plot.png')
    print("Plot saved to 'pca_plot.png'")

if __name__ == "__main__":
    run_pca_demo()
