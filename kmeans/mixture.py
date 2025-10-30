import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN, Birch
from sklearn.metrics import silhouette_score, adjusted_rand_score

# 1) Cargar dataset
wine = load_wine()
X = pd.DataFrame(wine.data, columns=wine.feature_names)
y = wine.target  # etiquetas reales (solo para evaluar)
breakpoint()
# 2) Dividir train / test
X_train, X_test, y_train, y_test = train_test_split(X, y, 
                                                    test_size=0.3, 
                                                    random_state=42,
                                                    stratify=y)

# 3) Exploración básica
print(X_train.describe())
sns.pairplot(X_train.iloc[:,:5])  # primeras 5 variables para ver correlaciones
plt.show()

# 4) Preprocesamiento
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# Reducimos a 2D para graficar (PCA)
pca = PCA(n_components=2)
X_train_pca = pca.fit_transform(X_train_scaled)

plt.figure(figsize=(6,5))
plt.scatter(X_train_pca[:,0], X_train_pca[:,1], c=y_train, cmap="viridis", alpha=0.7)
plt.title("Datos de entrenamiento proyectados con PCA (coloreados por clase real)")
plt.show()

# 5) Clustering con diferentes algoritmos
results = {}

# --- KMeans ---
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
labels_kmeans = kmeans.fit_predict(X_train_scaled)
results['KMeans'] = {
    "silhouette": silhouette_score(X_train_scaled, labels_kmeans),
    "ARI": adjusted_rand_score(y_train, labels_kmeans)
}

# --- DBSCAN ---
dbscan = DBSCAN(eps=1.5, min_samples=5)
labels_dbscan = dbscan.fit_predict(X_train_scaled)
if len(set(labels_dbscan)) > 1:
    results['DBSCAN'] = {
        "silhouette": silhouette_score(X_train_scaled, labels_dbscan),
        "ARI": adjusted_rand_score(y_train, labels_dbscan)
    }
else:
    results['DBSCAN'] = {"silhouette": None, "ARI": None}

# --- Birch ---
birch = Birch(n_clusters=3)
labels_birch = birch.fit_predict(X_train_scaled)
results['Birch'] = {
    "silhouette": silhouette_score(X_train_scaled, labels_birch),
    "ARI": adjusted_rand_score(y_train, labels_birch)
}

# 6) Comparación de resultados
print("Resultados de clustering (Train):")
for alg, metrics in results.items():
    print(f"{alg}: Silhouette={metrics['silhouette']}, ARI={metrics['ARI']}")

# Visualización de cada clustering en espacio PCA
fig, axes = plt.subplots(1, 3, figsize=(15,5))
algorithms = [("KMeans", labels_kmeans), ("DBSCAN", labels_dbscan), ("Birch", labels_birch)]
for ax, (name, labels) in zip(axes, algorithms):
    scatter = ax.scatter(X_train_pca[:,0], X_train_pca[:,1], 
                         c=labels, cmap="viridis", alpha=0.7)
    ax.set_title(name)
plt.show()
