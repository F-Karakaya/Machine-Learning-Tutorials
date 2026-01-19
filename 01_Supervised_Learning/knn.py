import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler

def run_knn_demo():
    print("--- k-NN Demo ---")

    # 1. Generate synthetic data (Non-linear pattern: Moons)
    X, y = make_moons(n_samples=200, noise=0.2, random_state=42)

    # 2. Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 3. Scale Features (CRITICAL for k-NN)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 4. Train Model
    k = 5
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train_scaled, y_train)

    # 5. Predict & Evaluate
    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    print(f"k-NN (k={k}) Accuracy: {acc:.2f}")

    # 6. Visualize Decision Boundary
    plt.figure(figsize=(10, 6))
    
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    
    # Meshgrid needs to be scaled for prediction, but we want to plot in original space?
    # Actually, easiest is to just plot in the scaled space or scale the meshgrid.
    # Let's plot in scaled space for consistency.
    xx, yy = np.meshgrid(np.arange(X_train_scaled[:, 0].min()-1, X_train_scaled[:, 0].max()+1, 0.05),
                         np.arange(X_train_scaled[:, 1].min()-1, X_train_scaled[:, 1].max()+1, 0.05))
    
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    plt.contourf(xx, yy, Z, alpha=0.3, cmap='viridis')
    plt.scatter(X_train_scaled[:, 0], X_train_scaled[:, 1], c=y_train, cmap='viridis', edgecolor='k', s=50)
    plt.title(f'k-NN (k={k}) Decision Boundary (Standardized Data)')
    plt.xlabel('Feature 1 (Standardized)')
    plt.ylabel('Feature 2 (Standardized)')
    
    plt.savefig('knn_plot.png')
    print("Plot saved to 'knn_plot.png'")

if __name__ == "__main__":
    run_knn_demo()
