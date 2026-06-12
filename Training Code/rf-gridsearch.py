import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

file_path = "/content/drive/MyDrive/induction_OTG_motor.csv"
df = pd.read_csv(file_path)

df = df.sample(frac=1, random_state=42).reset_index(drop=True)

df["RUL_hours"] = df["RUL_hours"].clip(0, 22000)

df["Load_Index"] = df["Output_Current"] / (df["Speed"] + 1)
df["Power"] = df["Output_Current"] * df["Output_Voltage"]
df["Thermal_Load"] = df["Temperature"] * df["Output_Current"]

features = [
    "DC_Bus_Voltage",
    "Frequency",
    "High_Resolution_Output_Current",
    "Output_Current",
    "Output_Voltage",
    "Speed",
    "Temperature",
    "Load_Index",
    "Power",
    "Thermal_Load"
]

target = "RUL_hours"

X = df[features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

param_grid = {
    'n_estimators': [100, 200, 400],
    'max_depth': [10, 16, 20],
    'min_samples_split': [2, 4, 8],
    'min_samples_leaf': [1, 2, 4]
}

cv = KFold(n_splits=5, shuffle=True, random_state=42)

rf = RandomForestRegressor(random_state=42, n_jobs=-1)

grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=cv,
    scoring='neg_root_mean_squared_error',
    verbose=2,
    n_jobs=-1
)

print("Training Grid Search...")
grid_search.fit(X_train, y_train)

print("\nBest Parameters:")
print(grid_search.best_params_)

model = grid_search.best_estimator_

y_pred = model.predict(X_test)

mae  = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2   = r2_score(y_test, y_pred)

print("\n===== PERFORMANCE =====")
print(f"MAE  : {mae:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"R2   : {r2:.4f}")

plt.figure(figsize=(8,6))
plt.scatter(y_test, y_pred, alpha=0.6)

limit = np.percentile(np.concatenate([y_test, y_pred]), 99)
plt.plot([0, limit], [0, limit], 'r--')

plt.xlabel("Actual RUL")
plt.ylabel("Predicted RUL")
plt.title("Actual vs Predicted (Grid Search)")
plt.grid(True)
plt.show()

joblib.dump(model, "rf_gridsearch_model.joblib")
print("Model saved!")