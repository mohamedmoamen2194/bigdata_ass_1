import sys
import pandas as pd
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

def main():
    # Check command-line argument
    if len(sys.argv) < 2:
        print("Usage: python cluster.py <preprocessed_csv>")
        sys.exit(1)

    # Load the preprocessed data
    path = sys.argv[1]
    df = pd.read_csv(path)

    # Encode income as numeric (if not already)
    if 'income' in df.columns:
        df['income_encoded'] = df['income'].apply(lambda x: 1 if '>50K' in str(x) else 0)
    else:
        print("[cluster] No 'income' column found, exiting.")
        sys.exit(1)

    # Select PCA columns + income_encoded
    pca_cols = [col for col in df.columns if col.startswith("PCA_")]
    features = ['income_encoded'] + pca_cols
    X = df[features]

    # Run K-Means with 7 clusters
    kmeans = KMeans(n_clusters=7, random_state=42, n_init=10)
    df['cluster'] = kmeans.fit_predict(X)

    # Save number of samples per cluster
    cluster_counts = df['cluster'].value_counts().sort_index()
    with open("clusters.txt", "w") as f:
        for cluster_id, count in cluster_counts.items():
            f.write(f"Cluster {cluster_id}: {count} samples\n")

    # Visualization (using PCA_1 and PCA_2)
    if "PCA_1" in df.columns and "PCA_2" in df.columns:
        plt.figure(figsize=(8, 6))
        plt.scatter(df["PCA_1"], df["PCA_2"], c=df["cluster"], cmap="tab10", s=20)
        plt.title("K-Means Clusters (K=7) using PCA_1 and PCA_2")
        plt.xlabel("PCA_1")
        plt.ylabel("PCA_2")
        plt.colorbar(label="Cluster")
        plt.tight_layout()
        plt.savefig("clusters_plot.png")
        plt.close()

    print("[cluster] Wrote clusters.txt and clusters_plot.png")

if __name__ == "__main__":
    main()
