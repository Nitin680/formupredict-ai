import numpy as np
import pandas as pd

np.random.seed(42)
n = 100

binder = np.random.uniform(1, 5, n)          # binder (%)
disintegrant = np.random.uniform(2, 8, n)    # disintegrant (%)
force = np.random.uniform(5, 20, n)          # compression force (kN)

# Hardness: increases with binder and force, decreases slightly with disintegrant
hardness = 2 + 0.8 * binder + 0.25 * force - 0.15 * disintegrant + np.random.normal(0, 0.3, n)

# Disintegration time (seconds): increases with binder and force, decreases with disintegrant
disint_time = 60 + 15 * binder + 4 * force - 8 * disintegrant + np.random.normal(0, 8, n)

df = pd.DataFrame({
    "binder_%": binder.round(2),
    "disintegrant_%": disintegrant.round(2),
    "compression_force": force.round(2),
    "hardness": hardness.round(2),
    "disintegration_time": disint_time.round(1),
})

df.to_csv("formulation.csv", index=False)
print(df.head())
print("Rows:", len(df))