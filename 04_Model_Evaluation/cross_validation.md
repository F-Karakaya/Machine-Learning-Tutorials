# Cross-Validation

## 🧠 The Problem with Train/Test Split

If you split your data once (e.g., 80/20), your test score depends heavily on *which* points ended up in the test set. You might get lucky (good score) or unlucky (bad score).

## 🔄 K-Fold Cross-Validation

**K-Fold Cross-Validation** solves this by repeating the split $k$ times.
1. Split data into $k$ equal parts (folds).
2. Train on $k-1$ folds, test on the remaining 1 fold.
3. Repeat $k$ times, using a different fold as the test set each time.
4. Average the scores.

$$ Mean Score = \frac{1}{k} \sum_{i=1}^{k} Score_i $$

## ✅ Comparison

| Method | Description | Pros | Cons |
| :--- | :--- | :--- | :--- |
| **Train/Test Split** | Split once. | Fast. | High variance in evaluation. |
| **K-Fold CV** | Split $k$ times. | Robust estimate of performance. | Slower (trains $k$ models). |
| **Stratified K-Fold** | Preserves class percentages. | Good for imbalanced data. | Slower. |

## 💻 Example Code
See [cross_validation.py](./cross_validation.py) for a complete implementation.
