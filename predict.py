import pandas as pd
import joblib

model = joblib.load("models/kmeans.pkl")

income = float(input("Enter Annual Income (k$): "))
score = float(input("Enter Spending Score (1-100): "))

data = pd.DataFrame({
    "Annual Income (k$)": [income],
    "Spending Score (1-100)": [score]
})

cluster = model.predict(data)[0]

print(f"\nCustomer belongs to Cluster {cluster}")