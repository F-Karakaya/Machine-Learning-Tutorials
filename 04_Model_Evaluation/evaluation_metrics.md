# Evaluation Metrics

## 🧠 Beyond Accuracy

Accuracy ($ \frac{Correct}{Total} $) is often not enough, especially if classes are imbalanced (e.g., 99% of emails are NOT spam).

## 📊 Confusion Matrix
A table showing actual vs. predicted classes:
- **True Positive (TP)**: Predicted Yes, Actual Yes.
- **True Negative (TN)**: Predicted No, Actual No.
- **False Positive (FP)**: Predicted Yes, Actual No (Type I Error).
- **False Negative (FN)**: Predicted No, Actual Yes (Type II Error).

## 📏 Key Metrics

### 1. Precision
$$ \frac{TP}{TP + FP} $$
- "Of all the positives I predicted, how many were actually positive?"
- Important when False Positives are costly (e.g., spam filter).

### 2. Recall (Sensitivity)
$$ \frac{TP}{TP + FN} $$
- "Of all the actual positives, how many did I find?"
- Important when False Negatives are costly (e.g., cancer diagnosis).

### 3. F1-Score
$$ 2 \times \frac{Precision \times Recall}{Precision + Recall} $$
- Harmonic mean of Precision and Recall. Good balance.

### 4. ROC-AUC (Receiver Operating Characteristic)
- Plots **True Positive Rate** vs. **False Positive Rate** at different thresholds.
- **AUC (Area Under Curve)**: 1.0 is perfect, 0.5 is random guessing.

## 💻 Example Code
See [evaluation_metrics.py](./evaluation_metrics.py) for a complete implementation.
