from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

BASE = Path(__file__).parent
DATA = BASE / "data" / "C-MAPSS"
MODELS = BASE / "models"
MODELS.mkdir(exist_ok=True)

columns = (
    ["engine_id", "cycle", "setting_1", "setting_2", "setting_3"]
    + [f"sensor_{i}" for i in range(1, 22)]
)

def read_nasa(filename):
    df = pd.read_csv(
        DATA / filename,
        sep=r"\s+",
        header=None
    )
    df = df.dropna(axis=1, how="all")
    if df.shape[1] != 26:
        raise ValueError(
            f"{filename}: expected 26 columns, got {df.shape[1]}"
        )
    df.columns = columns
    return df

print("\n1. Loading NASA C-MAPSS FD001...")
train = read_nasa("train_FD001.txt")
test = read_nasa("test_FD001.txt")

rul_path = DATA / "RUL_FD001.txt"
true_rul = pd.read_csv(rul_path, sep=r"\s+", header=None).iloc[:, 0].to_numpy()

# Remaining useful life for every training cycle.
max_cycles = train.groupby("engine_id")["cycle"].max()
train["RUL"] = train.apply(
    lambda row: max_cycles.loc[row["engine_id"]] - row["cycle"],
    axis=1
)

# Common capped RUL target.
train["RUL"] = train["RUL"].clip(upper=125)

feature_columns = (
    ["cycle", "setting_1", "setting_2", "setting_3"]
    + [f"sensor_{i}" for i in range(1, 22)]
)

X_train = train[feature_columns].fillna(0)
y_train = train["RUL"]

# Evaluate on the final observation of each test engine.
test_last = (
    test.sort_values(["engine_id", "cycle"])
    .groupby("engine_id")
    .tail(1)
    .sort_values("engine_id")
)

if len(test_last) != len(true_rul):
    raise ValueError(
        "Number of test engines does not match RUL label count."
    )

X_test = test_last[feature_columns].fillna(0)
y_test = true_rul

print(f"Training observations: {len(X_train)}")
print(f"Test engines: {len(X_test)}")

print("\n2. Training Random Forest RUL model...")

rul_model = RandomForestRegressor(
    n_estimators=120,
    max_features=0.8,
    min_samples_leaf=2,
    n_jobs=-1,
    random_state=42
)

rul_model.fit(X_train, y_train)
predictions = np.maximum(0, rul_model.predict(X_test))

mae = float(mean_absolute_error(y_test, predictions))
rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))

# NASA asymmetric scoring function.
errors = predictions - y_test
scores = np.where(
    errors < 0,
    np.exp(-errors / 13) - 1,
    np.exp(errors / 10) - 1
)
nasa_score = float(np.sum(scores))

print("\n3. Training Isolation Forest anomaly model...")

sensor_columns = [
    f"sensor_{i}" for i in range(1, 22)
]

anomaly_scaler = StandardScaler()
X_anomaly = anomaly_scaler.fit_transform(
    train[sensor_columns].fillna(0)
)

anomaly_model = IsolationForest(
    n_estimators=120,
    contamination=0.03,
    random_state=42,
    n_jobs=-1
)
anomaly_model.fit(X_anomaly)

print("\n4. Saving models...")

joblib.dump(rul_model, MODELS / "nasa_rul_model.pkl")
joblib.dump(anomaly_model, MODELS / "nasa_anomaly_model.pkl")
joblib.dump(anomaly_scaler, MODELS / "nasa_anomaly_scaler.pkl")

metadata = {
    "dataset": "NASA C-MAPSS FD001",
    "model": "RandomForestRegressor",
    "anomalyModel": "IsolationForest",
    "trainingRows": int(len(X_train)),
    "testEngines": int(len(X_test)),
    "features": feature_columns,
    "anomalyFeatures": sensor_columns,
    "rulCap": 125,
    "mae": mae,
    "rmse": rmse,
    "nasaScore": nasa_score
}

with open(MODELS / "nasa_metrics.json", "w") as f:
    json.dump(metadata, f, indent=4)

print("\n========== NASA FD001 RESULTS ==========")
print(f"MAE:        {mae:.3f} cycles")
print(f"RMSE:       {rmse:.3f} cycles")
print(f"NASA Score: {nasa_score:.3f}")
print("========================================")

print("\nSaved files:")
for path in MODELS.glob("nasa_*"):
    print(f" - {path.name}")

print("\nNASA FD001 model training completed successfully.")
print("Note: Evaluation uses the official FD001 test engines and RUL labels.")
