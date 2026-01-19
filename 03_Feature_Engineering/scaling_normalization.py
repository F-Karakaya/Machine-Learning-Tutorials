import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, MinMaxScaler

def run_scaling_demo():
    print("--- Scaling & Normalization Demo ---")

    # 1. Create Dummy Data
    # Feature 1: Income (10k to 100k)
    # Feature 2: Age (0 to 100)
    data = np.array([
        [50000, 30],
        [60000, 35],
        [100000, 45],
        [20000, 20],
        [15000, 25]
    ])
    
    df = pd.DataFrame(data, columns=['Income', 'Age'])
    print("Original Data:\n", df.head())

    # 2. Standardization
    scaler_std = StandardScaler()
    scaled_std = scaler_std.fit_transform(data)
    df_std = pd.DataFrame(scaled_std, columns=['Income', 'Age'])
    print("\nStandardized (Mean=0, Std=1):\n", df_std.head())
    print("Mean:", scaled_std.mean(axis=0))
    print("Std:", scaled_std.std(axis=0))

    # 3. Min-Max Scaling
    scaler_minmax = MinMaxScaler()
    scaled_mm = scaler_minmax.fit_transform(data)
    df_mm = pd.DataFrame(scaled_mm, columns=['Income', 'Age'])
    print("\nMin-Max Scaled (0-1):\n", df_mm.head())

    # 4. Visualization
    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.scatter(df['Income'], df['Age'], color='blue', s=100)
    plt.title("Original Data")
    plt.xlabel('Income')
    plt.ylabel('Age')

    plt.subplot(1, 3, 2)
    plt.scatter(df_std['Income'], df_std['Age'], color='red', s=100)
    plt.title("Standardized")
    plt.xlabel('Income (Scaled)')
    plt.ylabel('Age (Scaled)')

    plt.subplot(1, 3, 3)
    plt.scatter(df_mm['Income'], df_mm['Age'], color='green', s=100)
    plt.title("Min-Max Scaled")
    plt.xlabel('Income (0-1)')
    plt.ylabel('Age (0-1)')

    plt.tight_layout()
    plt.savefig('scaling_plot.png')
    print("Plot saved to 'scaling_plot.png'")

if __name__ == "__main__":
    run_scaling_demo()
