import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score, 
                             recall_score, f1_score, roc_curve, auc, RocCurveDisplay)
from sklearn.datasets import make_classification

def run_metrics_demo():
    print("--- Evaluation Metrics Demo ---")

    # 1. Generate Imbalanced Data (90% Class 0, 10% Class 1)
    X, y = make_classification(n_samples=1000, n_classes=2, weights=[0.9, 0.1], 
                               random_state=42)

    # 2. Split Data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 3. Train Model
    model = LogisticRegression()
    model.fit(X_train, y_train)
    
    # Predict Class and Probabilities
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # 4. Calculate Metrics
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f} (Misleading for imbalanced data!)")
    print(f"Precision: {precision_score(y_test, y_pred):.2f}")
    print(f"Recall: {recall_score(y_test, y_pred):.2f}")
    print(f"F1 Score: {f1_score(y_test, y_pred):.2f}")
    
    cm = confusion_matrix(y_test, y_pred)
    print("\nConfusion Matrix:\n", cm)

    # 5. ROC Curve
    fpr, tpr, thresholds = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    print(f"\nROC AUC: {roc_auc:.2f}")

    # 6. Visualize ROC
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC)')
    plt.legend(loc="lower right")
    
    plt.savefig('roc_curve.png')
    print("Plot saved to 'roc_curve.png'")

if __name__ == "__main__":
    run_metrics_demo()
