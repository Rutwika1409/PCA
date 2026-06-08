import joblib
import streamlit as st

from predict import predict_cluster

st.set_page_config(
    page_title="Iris Flower Clustering",
    page_icon="🌸",
    layout="centered"
)

feature_cols = joblib.load(
    "models/feature_columns.pkl"
)

cluster_mapping = joblib.load(
    "models/cluster_mapping.pkl"
)

st.title("🌸 Iris Flower Clustering System")

st.write(
    """
    This application uses a trained K-Means clustering model
    to group Iris flowers based on their measurements.
    """
)

st.subheader("Available Flower Categories")

species_names = sorted(
    set(cluster_mapping.values())
)

for species in species_names:
    st.write(f"• {species.title()}")

st.divider()

st.subheader("Enter Flower Measurements")

inputs = []

for col in feature_cols:

    value = st.number_input(
        label=col,
        min_value=0.0,
        value=0.0,
        step=0.1
    )

    inputs.append(value)

if st.button("Predict Cluster"):

    cluster = predict_cluster(inputs)

    flower_name = cluster_mapping.get(
        cluster,
        "Unknown"
    )

    st.success(
        f"Cluster Number: {cluster}"
    )

    st.info(
        f"Predicted Flower Category: {flower_name.title()}"
    )