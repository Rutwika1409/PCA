import joblib
import pandas as pd

model = joblib.load("models/kmeans.pkl")
scaler = joblib.load("models/scaler.pkl")
feature_cols = joblib.load("models/feature_columns.pkl")


def predict_cluster(values):
    sample = pd.DataFrame([values], columns=feature_cols)

    sample_scaled = scaler.transform(sample)

    cluster = model.predict(sample_scaled)

    return int(cluster[0])