import os
import joblib
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

os.makedirs("models", exist_ok=True)

df = pd.read_csv(
    "data/cleaned_data.csv"
)

best_k = 3

final_model = KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=20
)
final_model.fit(df)

joblib.dump(
    final_model,
    "models/kmeans.pkl"
)

iris = pd.read_csv('data/cleaned_data.csv')

mapping_df = pd.DataFrame(df)

mapping_df["cluster"] = final_model.labels_
mapping_df["species"] = iris.target

cluster_mapping = {}

for cluster in sorted(mapping_df["cluster"].unique()):

    species_counts = (
        mapping_df[
            mapping_df["cluster"] == cluster
        ]["species"]
        .value_counts()
    )

    dominant_species = species_counts.idxmax()

    cluster_mapping[cluster] = (
        iris.target_names[dominant_species]
    )

joblib.dump(
    cluster_mapping,
    "models/cluster_mapping.pkl"
)

print("\nCluster Mapping")

for cluster, name in cluster_mapping.items():
    print(
        f"Cluster {cluster} -> {name.title()}"
    )

print("\nModel saved successfully.")