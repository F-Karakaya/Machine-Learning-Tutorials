import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.datasets import load_iris

def run_decision_tree_demo():
    print("--- Decision Tree Demo ---")

    # 1. Load Data (Iris Dataset)
    data = load_iris()
    X = data.data
    y = data.target
    feature_names = data.feature_names
    target_names = data.target_names

    # 2. Split Data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 3. Train Model
    # Max depth limits the complexity to prevent overfitting
    model = DecisionTreeClassifier(max_depth=3, random_state=42) 
    model.fit(X_train, y_train)

    # 4. Predict
    y_pred = model.predict(X_test)

    # 5. Evaluate
    acc = accuracy_score(y_test, y_pred)
    print(f"Decision Tree Accuracy: {acc:.2f}")

    # 6. Visualize the Tree
    plt.figure(figsize=(12, 8))
    plot_tree(model, feature_names=feature_names, class_names=target_names, filled=True)
    plt.title("Decision Tree Visualization")
    
    plt.savefig('decision_tree_plot.png')
    print("Plot saved to 'decision_tree_plot.png'")

if __name__ == "__main__":
    run_decision_tree_demo()
