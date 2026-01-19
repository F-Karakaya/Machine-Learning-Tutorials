import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_val_score, KFold, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_iris

def run_cv_demo():
    print("--- Cross-Validation Demo ---")

    # 1. Load Data
    data = load_iris()
    X = data.data
    y = data.target

    # 2. Define Model
    model = LogisticRegression(max_iter=200)

    # 3. Basic K-Fold CV
    # Split into 5 chunks
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    scores_kf = cross_val_score(model, X, y, cv=kf)

    print(f"K-Fold Scores: {scores_kf}")
    print(f"Mean Accuracy: {scores_kf.mean():.2f} (+/- {scores_kf.std() * 2:.2f})")

    # 4. Stratified K-Fold CV
    # Ensures each fold has the same portion of samples for each class
    # (Important for imbalanced data, though Iris is balanced)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores_skf = cross_val_score(model, X, y, cv=skf)

    print(f"\nStratified K-Fold Scores: {scores_skf}")
    print(f"Mean Accuracy: {scores_skf.mean():.2f}")

    # 5. Visualization of Variance
    plt.figure(figsize=(8, 5))
    plt.bar(['Fold 1', 'Fold 2', 'Fold 3', 'Fold 4', 'Fold 5'], scores_kf, color='skyblue')
    plt.axhline(y=scores_kf.mean(), color='red', linestyle='--', label='Mean Accuracy')
    plt.ylim(0.8, 1.05) # Zoom in to see differences
    plt.ylabel('Accuracy Score')
    plt.title('Performance Variation across Cross-Validation Folds')
    plt.legend()
    
    plt.savefig('cv_scores.png')
    print("Plot saved to 'cv_scores.png'")

if __name__ == "__main__":
    run_cv_demo()
