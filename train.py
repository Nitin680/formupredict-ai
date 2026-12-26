import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# 1. Load the data
df = pd.read_csv("formulation.csv")

X = df[["binder_%", "disintegrant_%", "compression_force"]]
targets = ["hardness", "disintegration_time"]

best_models = {}

for target in targets:
    y = df[target]

    # 2. Split into training (80%) and testing (20%) data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
    }

    print(f"\n=== Target: {target} ===")
    best_score = -999

    # 3. Train both models and compare them
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        mae = mean_absolute_error(y_test, pred)
        r2 = r2_score(y_test, pred)
        print(f"{name}: MAE = {mae:.3f}, R2 = {r2:.3f}")

        # Keep the model with the higher R2 score
        if r2 > best_score:
            best_score = r2
            best_models[target] = model

# 4. Save the best models
joblib.dump(best_models, "model.pkl")
print("\nModel saved as model.pkl")