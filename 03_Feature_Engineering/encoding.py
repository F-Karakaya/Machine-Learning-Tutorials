import pandas as pd
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

def run_encoding_demo():
    print("--- Encoding Demo ---")

    # 1. Create Dummy Data
    data = {'Color': ['Red', 'Green', 'Blue', 'Green', 'Red'],
            'Size': ['S', 'M', 'L', 'XL', 'M']}
    df = pd.DataFrame(data)
    print("Original Data:\n", df)

    # 2. Label Encoding (Good for Ordinal data, e.g., Size)
    # Note: LabelEncoder assigns numbers alphabetically by default, 
    # so we might need manual mapping for Size to ensure S < M < L < XL
    le = LabelEncoder()
    df['Color_Encoded'] = le.fit_transform(df['Color'])
    print("\nLabel Encoded Color (Not recommended for nominal):\n", df[['Color', 'Color_Encoded']])

    # Manual Mapping for Size (Correct Ordinal approach)
    size_mapping = {'S': 1, 'M': 2, 'L': 3, 'XL': 4}
    df['Size_Encoded'] = df['Size'].map(size_mapping)
    print("\nMapped Size (Ordinal):\n", df[['Size', 'Size_Encoded']])

    # 3. One-Hot Encoding (Good for Nominal data, e.g., Color)
    # Using pandas get_dummies is often easier for quick analysis
    df_onehot = pd.get_dummies(df, columns=['Color'], prefix='Color')
    print("\nOne-Hot Encoded (Pandas):\n", df_onehot.head())

    # Using sklearn OneHotEncoder (Better for pipelines)
    ohe = OneHotEncoder(sparse_output=False)
    color_reshaped = df[['Color']] # Reshape to 2D array
    color_ohe = ohe.fit_transform(color_reshaped)
    print("\nOne-Hot Encoded (sklearn output matches categories):\n", color_ohe)
    print("Categories:", ohe.categories_)

if __name__ == "__main__":
    run_encoding_demo()
