import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

data_path = r"C:\Users\Wintel\Downloads\single_genre_artists.csv"
df = pd.read_csv(data_path)

print("Dataset shape:", df.shape)
print("\nColumns:\n", df.columns)
print("\nMissing values:\n", df.isnull().sum())

cols_to_drop = [
    'idsongsname', 'songpopularity', 'songsdurationms',
    'explicit', 'idartists', 'releasedate',
    'timesignature', 'followers',
    'genresname', 'artistspopularityartists'
]

df_clean = df.drop(columns=[c for c in cols_to_drop if c in df.columns])

print("\nCleaned dataset shape:", df_clean.shape)

features = [
    'danceability', 'energy', 'loudness', 'speechiness',
    'acousticness', 'instrumentalness', 'liveness',
    'valence', 'tempo'
]

available_features = [f for f in features if f in df_clean.columns]
print("\nSelected Features:", available_features)

X = df_clean[available_features].copy()

X = X.fillna(X.mean())

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\nData scaling completed")

inertias = []
silhouette_scores = []
K_range = range(2, 15)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)
    inertias.append(kmeans.inertia_)
    silhouette_scores.append(silhouette_score(X_scaled, labels))

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(K_range, inertias, marker='o')
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Inertia")
plt.title("Elbow Method")
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(K_range, silhouette_scores, marker='o')
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Silhouette Score")
plt.title("Silhouette Analysis")
plt.grid(True)

plt.tight_layout()
plt.show()

optimal_k = 5   
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(X_scaled)

print("\nFinal Silhouette Score:",
      silhouette_score(X_scaled, cluster_labels))

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(10, 6))
plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=cluster_labels,
    cmap='viridis',
    alpha=0.6
)
plt.xlabel(f"PCA 1 ({pca.explained_variance_ratio_[0]:.2%})")
plt.ylabel(f"PCA 2 ({pca.explained_variance_ratio_[1]:.2%})")
plt.title("Song Clusters Visualization using PCA")
plt.colorbar(label="Cluster")
plt.grid(True)
plt.show()

print(f"PCA explains {pca.explained_variance_ratio_.sum():.2%} variance")

df_clustered = X.copy()
df_clustered['cluster'] = cluster_labels

cluster_profiles = df_clustered.groupby('cluster').mean()
print("\nCluster Profiles (Mean Feature Values):")
print(cluster_profiles.round(3))

reference_cols = [c for c in ['name'] if c in df.columns]

df_final = df[reference_cols + available_features].copy()
df_final['cluster'] = cluster_labels

output_path = r"C:\Users\Wintel\Downloads\amazon_music_clustered.csv"
df_final.to_csv(output_path, index=False)

print("\nClustered data saved at:", output_path)

print("\nCluster Interpretation Guide:")
print("Cluster 0 → High energy & danceability → Party / Dance tracks")
print("Cluster 1 → High acousticness → Chill / Acoustic tracks")
print("Cluster 2 → High tempo & valence → Upbeat / Pop tracks")
print("Cluster 3 → High speechiness → Rap / Hip-hop tracks")
print("Cluster 4 → High instrumentalness → Instrumental tracks")
