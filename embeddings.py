import json
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

filename = "optimized-requirements.json"

# JSON-Datei einlesen
with open(filename, "r", encoding="utf-8") as file:
    data = json.load(file)

# Alle Texte in eine Liste extrahieren
requirements = [item["text"] for item in data]

# Lokales Embedding-Modell laden
model = SentenceTransformer("all-MiniLM-L6-v2")

# Embeddings (numerische Vektoren) erzeugen
embeddings = model.encode(requirements)

# Clustering (z. B. K-Means)
num_clusters = 8
kmeans = KMeans(n_clusters=num_clusters, random_state=42)
clusters = kmeans.fit_predict(embeddings)

# Ergebnisse anzeigen
df = pd.DataFrame({
    "Requirement": requirements,
    "Cluster": clusters
}).sort_values("Cluster")

print(df)

# Cluster in JSON speichern
cluster_dict = {}
for i in range(num_clusters):
    cluster_dict[f"cluster {i+1}"] = df[df["Cluster"] == i]["Requirement"].tolist()

with open("clustered_requirements.json", "w", encoding="utf-8") as f:
    json.dump(cluster_dict, f, ensure_ascii=False, indent=4)

print("Cluster wurden in 'clustered_requirements.json' gespeichert.")

# Optional: Clustering visualisieren
pca = PCA(n_components=2)
reduced = pca.fit_transform(embeddings)

plt.figure(figsize=(8, 6))
plt.scatter(reduced[:, 0], reduced[:, 1], c=clusters, cmap="Set2")
for i, txt in enumerate(range(len(requirements))):
    plt.annotate(txt, (reduced[i, 0], reduced[i, 1]))
plt.title("Requirement Clusters (Embedding Visualization)")
plt.show()
