import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
import joblib
import os

df = pd.read_csv("data/Mall_Customers.csv")

X = df[["Annual Income (k$)", "Spending Score (1-100)"]]

wcss = []

for i in range(1, 11):
    kmeans = KMeans(
        n_clusters=i,
        random_state=42,
        n_init=10
    )

    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

plt.plot(range(1, 11), wcss, marker="o")
plt.title("Elbow Method")
plt.xlabel("Clusters")
plt.ylabel("WCSS")
plt.savefig("elbow.png")

model = KMeans(
    n_clusters=5,
    random_state=42,
    n_init=10
)

model.fit(X)

os.makedirs("models", exist_ok=True)

joblib.dump(
    model,
    "models/kmeans.pkl"
)

print("Model trained successfully")