import os
import joblib
import pandas as pd

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler

os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)

iris = load_iris()

df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

df = df.drop_duplicates()

numeric_cols = df.select_dtypes(
    include=["int64", "float64"]
).columns

for col in numeric_cols:
    df[col] = df[col].fillna(df[col].median())

feature_cols = list(numeric_cols)

scaler = StandardScaler()

df[feature_cols] = scaler.fit_transform(
    df[feature_cols]
)

df.to_csv(
    "data/cleaned_data.csv",
    index=False
)

joblib.dump(
    scaler,
    "models/scaler.pkl"
)

joblib.dump(
    feature_cols,
    "models/feature_columns.pkl"
)

print("Preprocessing completed successfully.")