import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split, RandomizedSearchCV, KFold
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

param_dist = {
    'n_estimators': np.arange(100, 600, 50),
    'max_depth': [None, 10, 16, 20, 30],
    'min_samples_split': np.arange(2, 10),
    'min_samples_leaf': np.arange(1, 5)
}

# param_dist = {
#     'n_estimators': np.arange(300, 1000, 50),      # lebih banyak trees
#     'max_depth': [None, 20, 30, 40, 50],            # lebih dalam
#     'min_samples_split': np.arange(2, 6),           # lebih ketat
#     'min_samples_leaf': [1, 2],                     # fokus ke nilai kecil
#     'max_features': ['sqrt', 'log2', 0.5, 0.7],    # tambah ini
#     'bootstrap': [True, False],                     # tambah ini
#     'max_samples': [0.8, 0.9, None],               # tambah ini (bagging fraction)
# }

cv = KFold(n_splits=5, shuffle=True, random_state=42)

rf = RandomForestRegressor(random_state=42, n_jobs=-1)

random_search = RandomizedSearchCV(
    estimator=rf,
    param_distributions=param_dist,
    n_iter=25,
    cv=cv,
    scoring='neg_root_mean_squared_error',
    random_state=42,
    verbose=2,
    n_jobs=-1
)

print("Training Random Search...")
random_search.fit(X_train, y_train)

print("\nBest Parameters:")
print(random_search.best_params_)

model = random_search.best_estimator_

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
plt.title("Actual vs Predicted (Random Search)")
plt.grid(True)
plt.show()

joblib.dump(model, "rf_randomsearch_model.joblib")
print("Model saved!")