import sys
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import subprocess

def main():
    if len(sys.argv) < 2:
        print("Usage: python visualize.py <preprocessed_csv>")
        sys.exit(1)

    preprocessed_path = sys.argv[1]
    raw_path = "data_raw.csv"

    print(f"[visualize] Using {raw_path} for plotting (raw data)")
    print(f"[visualize] Using {preprocessed_path} for clustering")

    # --- Load the raw data for visualization ---
    df = pd.read_csv(raw_path)

    # 1️⃣ Correlation heatmap (numeric columns)
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(num_cols) >= 2:
        plt.figure(figsize=(8,6))
        corr = df[num_cols].corr()
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm")
        plt.title("Correlation Heatmap (Raw Data)")
        plt.tight_layout()
        plt.savefig("summary_plot.png", dpi=300)
        plt.close()

    # 2️⃣ 2D Histogram: Age vs Hours-per-week
    if {"age", "hours-per-week"}.issubset(df.columns):
        plt.figure(figsize=(7,5))
        plt.hist2d(df["age"], df["hours-per-week"], bins=(30, 30), cmap="viridis")
        plt.colorbar(label="Frequency")
        plt.xlabel("Age")
        plt.ylabel("Hours per Week")
        plt.title("2D Histogram: Age vs Hours-per-week (Raw Data)")
        plt.tight_layout()
        plt.savefig("age_hours_hist2d.png", dpi=300)
        plt.close()

    # 3️⃣ Histogram: fnlwgt
    if "fnlwgt" in df.columns:
        plt.figure(figsize=(7,5))
        plt.hist(df["fnlwgt"], bins=30, color="skyblue", edgecolor="black")
        plt.title("Distribution of fnlwgt (Raw Data)")
        plt.xlabel("fnlwgt")
        plt.ylabel("Frequency")
        plt.tight_layout()
        plt.savefig("fnlwgt_histogram.png", dpi=300)
        plt.close()

    # 4️⃣ Boxplot: Age vs Income
    if {"age", "income"}.issubset(df.columns):
        plt.figure(figsize=(7,5))
        sns.boxplot(data=df, x="income", y="age")
        plt.title("Age Distribution by Income (Raw Data)")
        plt.tight_layout()
        plt.savefig("age_income_boxplot.png", dpi=300)
        plt.close()

    print("[visualize] Saved:")
    print(" - summary_plot.png")
    print(" - age_hours_hist2d.png")
    print(" - fnlwgt_histogram.png")
    print(" - age_income_boxplot.png")

    # --- Run clustering on the preprocessed data ---
    subprocess.run(["python", "cluster.py", preprocessed_path], check=True)

if __name__ == "__main__":
    main()
