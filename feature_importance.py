import pandas as pd
import numpy as np

df = pd.read_csv('data_raw.csv')

df.replace(' ?', np.nan, inplace=True)
df.replace('?', np.nan, inplace=True)

from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier


df["income"] = df["income"].str.strip()
df["income"] = df["income"].map({">50K": 1, "<=50K": 0})

categorical_cols = df.select_dtypes(include=["object"])
numeric_cols = df.select_dtypes(exclude=["object"]).columns

le = LabelEncoder()
for col in categorical_cols:
    df[col] = le.fit_transform(df[col].astype(str))

X = df.drop("income", axis=1)
y = df["income"]

model = RandomForestClassifier(random_state=42)
model.fit(X, y)

importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)

with open("feature_importance.txt", "w") as f:
    f.write("Feature Importances (Random Forest):\n")
    f.write(importances.to_string())

print("Feature importances saved to insight1.txt")

