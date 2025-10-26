import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA

df = pd.read_csv("data_raw.csv")
print("Original shape:", df.shape)

df.replace([' ?', '?'], np.nan, inplace=True)

df.drop_duplicates(inplace=True)

df.dropna(inplace=True)
print("After cleaning:", df.shape)

target_column = 'income'
categorical_cols = df.select_dtypes(include=['object']).columns.drop(target_column)
numeric_cols = df.select_dtypes(exclude=['object']).columns

le = LabelEncoder()
for col in categorical_cols:
    df[col] = le.fit_transform(df[col].astype(str))

scaler = StandardScaler()
df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

important_features = []

with open("feature_importance.txt", "r") as file:
    lines = file.readlines()

for line in lines[1:]:
    parts = line.strip().split()
    if len(parts) == 2:
        print("processing")
        feature, importance_str = parts
        try:
            importance = float(importance_str)
            if importance > 0.02:
                important_features.append(feature)
        except ValueError:
            continue

print(important_features)

important_features = [f for f in important_features if f in df.columns]
df_selected = df[important_features].copy()
print(f"Selected top {len(important_features)} features based on importance.")

pca = PCA(n_components=0.95)
pca_features = pca.fit_transform(df_selected)

pca_df = pd.DataFrame(
    pca_features,
    columns=[f"PCA_{i+1}" for i in range(pca_features.shape[1])]
)

print(f"PCA reduced features to {pca_features.shape[1]} components "
      f"(explained variance = {pca.explained_variance_ratio_.sum():.2f})")


if 'age' in df.columns:
    df['age_binned'] = pd.cut(df['age'], bins=5, labels=False)


df_preprocessed = pd.concat([df_selected.reset_index(drop=True),
                             pca_df,
                             df[['age_binned', target_column]].reset_index(drop=True)],
                            axis=1)

df_preprocessed.to_csv("data_preprocessed.csv", index=False)
print("Feature-importance-based preprocessing complete! "
      "Saved as data_preprocessed.csv")
