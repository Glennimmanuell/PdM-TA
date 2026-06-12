import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

file_path = "/content/drive/MyDrive/induction_OTG_motor.csv"
df = pd.read_csv(file_path)

print("Shape:", df.shape)
print(df.head())

plt.figure(figsize=(10, 6))
plt.scatter(df['Temperature'], df['Output_Current'], alpha=0.6)
plt.title('Hubungan antara Temperature dan Output_Current')
plt.xlabel('Temperature')
plt.ylabel('Output_Current')
plt.grid(True)
plt.tight_layout()
plt.show()

df = df.sample(frac=1, random_state=42).reset_index(drop=True)
print("Nilai RUL tertinggi:", df["RUL_hours"].max())

df["RUL_hours"] = df["RUL_hours"].clip(0,22000)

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
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTrain size:", len(X_train))
print("Test size :", len(X_test))

model = RandomForestRegressor(
    n_estimators=400, #jumlah decision tree yang akan dibuat
    max_depth=16, #kedalaman percabangan (node)
    min_samples_split=4, #minimum pemecahan data pada suatu node, semisal 1 node ada 6 data maka split harus lebih kecil dari 6 agar data lebih detail dan tidak underfitting
    min_samples_leaf=2, #misal 1 node ada 10 data, model ingin membelah jadi kanan 9 kiri 1 (split ditolak karna minim leaf = 2 dimana 1 < 2)
    random_state=42,
    n_jobs=-1
)

print("\nTraining Random Forest...")
model.fit(X_train, y_train)

print("Training selesai!")

y_pred = model.predict(X_test)

mae  = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2   = r2_score(y_test, y_pred)

print("\n===== MODEL PERFORMANCE =====")
print(f"MAE  : {mae:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"R2   : {r2:.4f}")

plt.figure(figsize=(8,6))

plt.scatter(y_test, y_pred, alpha=0.6)

limit = np.percentile(np.concatenate([y_test, y_pred]), 99)

plt.xlim(0, limit)
plt.ylim(0, limit)

plt.plot([0, limit], [0, limit], 'r--')

plt.xlabel("Actual RUL")
plt.ylabel("Predicted RUL")
plt.title("Actual vs Predicted RUL")

plt.grid(True)
plt.tight_layout()
plt.show()

model_filename = "rul_random_forest_model.joblib"
joblib.dump(model, model_filename, compress=3)
print("\nModel berhasil disimpan sebagai:", model_filename)