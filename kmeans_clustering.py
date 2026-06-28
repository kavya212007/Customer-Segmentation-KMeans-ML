import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# 1. Load dataset
df = pd.read_csv("Mall_Customers.csv")

# 2. Select features
X = df[['Annual Income (k$)', 'Spending Score (1-100)']].values

# 3. Scale data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Elbow + Silhouette Method
wcss = []
silhouette_scores = []

# IMPORTANT FIX: safe range
max_k = min(10, len(df) - 1)
K_range = range(2, max_k + 1)

for k in K_range:
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)

    wcss.append(kmeans.inertia_)

    # Silhouette only if valid
    if len(set(labels)) > 1:
        score = silhouette_score(X_scaled, labels)
    else:
        score = 0

    silhouette_scores.append(score)

# 5. Plot Elbow + Silhouette Graph
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(K_range, wcss, marker='o')
plt.title("Elbow Method")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("WCSS")

plt.subplot(1, 2, 2)
plt.plot(K_range, silhouette_scores, marker='o', color='green')
plt.title("Silhouette Score")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Score")

plt.tight_layout()
plt.show()

# 6. Train final model (choose k=5 or best from graph)
optimal_k = 5
kmeans = KMeans(n_clusters=optimal_k, init='k-means++', random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X_scaled)

# 7. Visualize clusters
plt.figure(figsize=(8, 6))

sns.scatterplot(
    x='Annual Income (k$)',
    y='Spending Score (1-100)',
    hue='Cluster',
    data=df,
    palette='viridis',
    s=100
)

# Cluster centers
centers = scaler.inverse_transform(kmeans.cluster_centers_)
plt.scatter(centers[:, 0], centers[:, 1],
            c='red', s=250, marker='X', label='Centroids')

plt.title("Customer Segments using K-Means")
plt.legend()
plt.show()

# 8. Cluster summary
print("\nCluster Summary:")
print(df.groupby('Cluster')[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']].mean())

# 9. Save output
df.to_csv("Clustered_Customers.csv", index=False)
print("\nSaved as Clustered_Customers.csv")