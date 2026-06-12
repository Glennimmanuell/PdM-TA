import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split, RandomizedSearchCV, KFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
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

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

param_dist = {
    'hidden_layer_sizes': [(50,), (100,), (100,50), (150,100)],
    'activation': ['relu', 'tanh'],
    'alpha': np.logspace(-5, -1, 20),
    'learning_rate_init': np.logspace(-4, -2, 20),
    'solver': ['adam']
}

cv = KFold(n_splits=5, shuffle=True, random_state=42)

model = MLPRegressor(max_iter=500, random_state=42)

random_search = RandomizedSearchCV(
    estimator=model,
    param_distributions=param_dist,
    n_iter=25,
    cv=cv,
    scoring='neg_root_mean_squared_error',
    random_state=42,
    verbose=2,
    n_jobs=-1
)

print("Training Random Search MLP...")
random_search.fit(X_train_scaled, y_train)

print("\nBest Parameters:")
print(random_search.best_params_)

best_model = random_search.best_estimator_

y_pred = best_model.predict(X_test_scaled)

mae  = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2   = r2_score(y_test, y_pred)

print("\n===== PERFORMANCE =====")
print(f"MAE  : {mae:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"R2   : {r2:.4f}")

joblib.dump(best_model, "mlp_random_model.joblib")
joblib.dump(scaler, "mlp_scaler.joblib")