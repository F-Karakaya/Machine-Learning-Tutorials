# Encoding Categorical Data

## 🧠 Why Encode?

Machine Learning models require **numerical input**. They cannot understand text like "Red", "Blue", or "Green" directly. We must convert these categories into numbers.

## 🔠 Common Techniques

### 1. Label Encoding
Assigns a unique integer to each category.
- **Red** -> 0
- **Green** -> 1
- **Blue** -> 2
- **Warning**: This introduces an ordinal relationship (e.g., 2 > 1) which might mislead the model if the categories are nominal (unordered).

### 2. One-Hot Encoding
Creates a new binary column for each category.
- **Red** -> [1, 0, 0]
- **Green** -> [0, 1, 0]
- **Blue** -> [0, 0, 1]
- **Safe**: No false ordinal relationship.
- **Drawback**: Can create very high-dimensional data (many columns) if there are many unique categories.

## 🛠️ When to Use
- **Label Encoding**: For ordinal data (Low, Medium, High).
- **One-Hot Encoding**: For nominal data (France, Spain, Germany).

## 💻 Example Code
See [encoding.py](./encoding.py) for a complete implementation.
