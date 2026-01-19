import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.datasets import load_wine
import seaborn as sns

def run_random_forest_demo():
    print("--- Random Forest Demo ---")

    # 1. Load Data (Wine Dataset - slightly harder than Iris)
    data = load_wine()
    X = data.data
    y = data.target
    target_names = data.target_names

    # 2. Split Data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 3. Train Model
    # n_estimators = number of trees
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # 4. Predict
    y_pred = model.predict(X_test)

    # 5. Evaluate
    acc = accuracy_score(y_test, y_pred)
    print(f"Random Forest Accuracy: {acc:.2f}")

    # 6. Visualize Feature Importance
    # Random Forests provide a nice way to see which features matter most
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    plt.figure(figsize=(10, 6))
    plt.title("Feature Importances")
    plt.bar(range(X.shape[1]), importances[indices], align="center")
    plt.xticks(range(X.shape[1]), np.array(data.feature_names)[indices], rotation=45, ha='right')
    plt.tight_layout()
    
    plt.savefig('random_forest_importance.png')
    print("Plot saved to 'random_forest_importance.png'")

if __name__ == "__main__":
    run_random_forest_demo()
