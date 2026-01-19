import numpy as np
import matplotlib.pyplot as plt
from sklearn import svm
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.datasets import make_circles
from sklearn.preprocessing import StandardScaler

def run_svm_demo():
    print("--- SVM Demo ---")

    # 1. Generate Non-Linear Data (Concentric Circles)
    X, y = make_circles(n_samples=200, factor=0.5, noise=0.1, random_state=42)

    # 2. Split Data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 3. Scale Features (CRITICAL for SVM)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 4. Train Model with RBF Kernel (Radial Basis Function)
    # The RBF kernel allows SVM to fit non-linear boundaries
    model = svm.SVC(kernel='rbf', C=1.0, gamma='scale')
    model.fit(X_train_scaled, y_train)

    # 5. Predict
    y_pred = model.predict(X_test_scaled)

    # 6. Evaluate
    acc = accuracy_score(y_test, y_pred)
    print(f"SVM Accuracy: {acc:.2f}")

    # 7. Visualize Decision Boundary
    plt.figure(figsize=(10, 6))
    
    # Create meshgrid
    xx, yy = np.meshgrid(np.arange(X_train_scaled[:, 0].min()-0.5, X_train_scaled[:, 0].max()+0.5, 0.02),
                         np.arange(X_train_scaled[:, 1].min()-0.5, X_train_scaled[:, 1].max()+0.5, 0.02))
    
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    plt.contourf(xx, yy, Z, alpha=0.3, cmap='coolwarm')
    plt.scatter(X_train_scaled[:, 0], X_train_scaled[:, 1], c=y_train, cmap='coolwarm', edgecolor='k', s=50)
    plt.title('SVM with RBF Kernel Decision Boundary')
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    
    plt.savefig('svm_plot.png')
    print("Plot saved to 'svm_plot.png'")

if __name__ == "__main__":
    run_svm_demo()
