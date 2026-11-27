from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from datetime import datetime, timezone
from pathlib import Path
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import pandas as pd
import numpy as np
import joblib
import uuid
import json

app = FastAPI(title="AeroGuard AI", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)

BASE = Path(__file__).parent
UPLOADS = BASE / "uploads"
MODELS = BASE / "models"
UPLOADS.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)

VERSION = "NASA-FD001-RF-v1"
machines = [
    {"id":"TURB-001","name":"Gas Turbine A1","type":"Gas Turbine","location":"Plant Rotterdam - Hall 1","status":"healthy","installedAt":"2021-03-14","lastUpdated":"2026-11-26T10:00:00Z","anomalyScore":0.08,"readings":[{"sensor":"Temperature","value":62.4,"unit":"Â°C","min":30,"max":90},{"sensor":"Vibration","value":2.1,"unit":"mm/s","min":0,"max":5},{"sensor":"Pressure","value":42.5,"unit":"bar","min":30,"max":60},{"sensor":"Rotational speed","value":3600,"unit":"RPM","min":3000,"max":4000}]},
    {"id":"COMP-007","name":"Air Compressor 7","type":"Air Compressor","location":"Plant Rotterdam - Hall 2","status":"critical","installedAt":"2020-06-20","lastUpdated":"2026-11-26T10:00:00Z","anomalyScore":0.92,"readings":[{"sensor":"Temperature","value":105,"unit":"Â°C","min":30,"max":90},{"sensor":"Vibration","value":8.2,"unit":"mm/s","min":0,"max":5},{"sensor":"Pressure","value":25,"unit":"bar","min":30,"max":60},{"sensor":"Rotational speed","value":2900,"unit":"RPM","min":3000,"max":4000}]},
    {"id":"PUMP-014","name":"Industrial Pump 14","type":"Industrial Pump","location":"Plant Rotterdam - Hall 3","status":"warning","installedAt":"2022-01-10","lastUpdated":"2026-11-26T10:00:00Z","anomalyScore":0.62,"readings":[{"sensor":"Temperature","value":83,"unit":"Â°C","min":30,"max":90},{"sensor":"Vibration","value":5.4,"unit":"mm/s","min":0,"max":5},{"sensor":"Pressure","value":36,"unit":"bar","min":30,"max":60},{"sensor":"Rotational speed","value":3400,"unit":"RPM","min":3000,"max":4000}]}
]

alerts = [
    {"id":"ALR-2201","machineId":"COMP-007","machineName":"Air Compressor 7","severity":"critical","reason":"Critical sensor readings require inspection.","recommendedAction":"Inspect bearings and rotor alignment.","createdAt":"2026-11-26T09:48:00Z","status":"open"},
    {"id":"ALR-2202","machineId":"PUMP-014","machineName":"Industrial Pump 14","severity":"medium","reason":"Vibration exceeds expected range.","recommendedAction":"Inspect pump bearings.","createdAt":"2026-11-26T10:00:00Z","status":"open"}
]

class MachineRequest(BaseModel):
    machineId: str
    sensorValues: list[float] | None = None

class AckRequest(BaseModel):
    user: str = "Operator"

def get_machine(mid):
    result = next((m for m in machines if m["id"] == mid), None)
    if result is None:
        raise HTTPException(404, "Machine not found")
    return result


def validate_prediction_machine(machine_id: str):
    prefix = "NASA-FD001-ENGINE-"

    if machine_id.startswith(prefix):
        engine_text = machine_id[len(prefix):]

        if not engine_text.isdigit():
            raise HTTPException(404, "NASA benchmark engine not found.")

        engine_id = int(engine_text)

        if not 1 <= engine_id <= 100:
            raise HTTPException(404, "NASA benchmark engine not found.")

        return

    get_machine(machine_id)

def sensor_features(machine):
    readings = {r["sensor"]: r["value"] for r in machine["readings"]}
    return [
        readings.get("Temperature", 60),
        readings.get("Vibration", 2),
        readings.get("Pressure", 40),
        readings.get("Rotational speed", 3500)
    ]

def load_models():
    rul_path = MODELS / "nasa_rul_model.pkl"
    anomaly_path = MODELS / "nasa_anomaly_model.pkl"
    scaler_path = MODELS / "nasa_anomaly_scaler.pkl"

    if all(p.exists() for p in [rul_path, anomaly_path, scaler_path]):
        return (
            joblib.load(rul_path),
            joblib.load(anomaly_path),
            joblib.load(scaler_path)
        )

    return None, None, None


@app.get("/api/v1/nasa/sample/{engine_id}")
def get_nasa_sample(engine_id: int):
    dataset_path = BASE / "data" / "C-MAPSS" / "test_FD001.txt"

    if not dataset_path.exists():
        raise HTTPException(404, "NASA FD001 test dataset was not found.")

    columns = (
        ["engine_id", "cycle", "setting_1", "setting_2", "setting_3"] +
        [f"sensor_{i}" for i in range(1, 22)]
    )

    df = pd.read_csv(dataset_path, sep=r"\s+", header=None, names=columns)

    df["engine_id"] = pd.to_numeric(df["engine_id"], errors="coerce")
    engine_data = df.loc[df["engine_id"] == engine_id].copy()

    if engine_data.empty:
        raise HTTPException(
            404,
            f"Engine {engine_id} was not found. Available engine IDs: "
            f"{sorted(df['engine_id'].dropna().unique().astype(int).tolist())}"
        )

    row = engine_data.loc[engine_data["cycle"].idxmax()]

    rul_features = (
        ["cycle", "setting_1", "setting_2", "setting_3"] +
        [f"sensor_{i}" for i in range(1, 22)]
    )
    anomaly_features = [f"sensor_{i}" for i in range(1, 22)]

    return {
        "dataset": "NASA C-MAPSS FD001",
        "engineId": engine_id,
        "cycle": int(row["cycle"]),
        "sampleType": "final recorded test observation",
        "rulSensorValues": [float(row[c]) for c in rul_features],
        "anomalySensorValues": [float(row[c]) for c in anomaly_features]
    }


@app.get("/")
def root():
    return {"message":"AeroGuard AI backend running","docs":"/docs"}

@app.get("/api/v1/health")
def health():
    rul, anomaly, scaler = load_models()
    ready = rul is not None and anomaly is not None and scaler is not None
    return {
        "status": "ok",
        "version": "1.0.0",
        "modelVersion": VERSION if ready else "models-pending",
        "nasaModelsLoaded": ready
    }

@app.get("/api/v1/machines")
def list_machines():
    return machines

@app.get("/api/v1/machines/{machine_id}")
def machine_details(machine_id: str):
    return get_machine(machine_id)

@app.post("/api/v1/predictions/rul")
def predict_rul(request: MachineRequest):
    validate_prediction_machine(request.machineId)

    rul_model, _, _ = load_models()
    if rul_model is None:
        raise HTTPException(503, "NASA RUL model is not available.")

    values = request.sensorValues
    if values is None or len(values) != 25:
        raise HTTPException(
            422,
            "NASA RUL prediction requires 25 values in this order: "
            "cycle, setting_1, setting_2, setting_3, sensor_1 through sensor_21."
        )

    if not np.isfinite(values).all():
        raise HTTPException(422, "Sensor values must all be finite numbers.")

    prediction = max(0.0, float(rul_model.predict([values])[0]))

    return {
        "machineId": request.machineId,
        "predictedRulDays": round(prediction, 1),
        "predictedRulCycles": round(prediction, 1),
        "unit": "cycles",
        "predictedAt": datetime.now(timezone.utc).isoformat(),
        "modelVersion": VERSION,
        "riskLevel": (
            "critical" if prediction < 10 else
            "high" if prediction < 30 else
            "medium" if prediction < 90 else
            "low"
        ),
        "dataset": "NASA C-MAPSS FD001"
    }

@app.post("/api/v1/predictions/anomaly")
def predict_anomaly(request: MachineRequest):
    validate_prediction_machine(request.machineId)

    _, model, scaler = load_models()
    if model is None or scaler is None:
        raise HTTPException(503, "NASA anomaly model is not available.")

    values = request.sensorValues
    if values is None or len(values) != 21:
        raise HTTPException(
            422,
            "NASA anomaly prediction requires 21 sensor values "
            "in order sensor_1 through sensor_21."
        )

    if not np.isfinite(values).all():
        raise HTTPException(422, "Sensor values must all be finite numbers.")

    scaled_values = scaler.transform([values])
    decision = float(model.decision_function(scaled_values)[0])
    score = float(1 / (1 + np.exp(-np.clip(-decision * 5, -60, 60))))
    is_anomaly = bool(model.predict(scaled_values)[0] == -1)

    return {
        "machineId": request.machineId,
        "score": round(score, 4),
        "isAnomaly": is_anomaly,
        "scoreType": "heuristic anomaly score, not a calibrated probability",
        "modelVersion": VERSION,
        "dataset": "NASA C-MAPSS FD001"
    }

@app.get("/api/v1/alerts")
def get_alerts():
    return alerts

@app.post("/api/v1/alerts/{alert_id}/acknowledge")
def acknowledge(alert_id: str, request: AckRequest):
    alert = next((a for a in alerts if a["id"] == alert_id), None)
    if alert is None:
        raise HTTPException(404, "Alert not found")
    alert["status"] = "acknowledged"
    alert["acknowledgedBy"] = request.user
    alert["acknowledgedAt"] = datetime.now(timezone.utc).isoformat()
    return alert

@app.get("/api/v1/analytics/overview")
def analytics():
    distribution = [
        {"status":s,"count":sum(m["status"] == s for m in machines)}
        for s in ["healthy","warning","critical","offline"]
    ]
    return {
        "fleetHealthDistribution":distribution,
        "rulDistribution":[{"bucket":"0-14 d","count":0},{"bucket":"15-60 d","count":1},{"bucket":"61-120 d","count":2}],
        "degradationTrend":[{"date":"Nov 24","avgRul":180,"anomalyCount":1},{"date":"Nov 25","avgRul":155,"anomalyCount":2},{"date":"Nov 26","avgRul":130,"anomalyCount":3}],
        "maintenanceActivity":[{"month":"Nov","scheduled":11,"unscheduled":4}]
    }

@app.get("/api/v1/models/metrics")
def metrics():
    rul, anomaly, scaler = load_models()
    metrics_path = MODELS / "nasa_metrics.json"

    if rul is None or anomaly is None or scaler is None or not metrics_path.exists():
        raise HTTPException(503, "NASA models or evaluation metrics are missing.")

    with metrics_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    feature_names = (
        ["cycle", "setting_1", "setting_2", "setting_3"] +
        [f"sensor_{i}" for i in range(1, 22)]
    )

    importances = getattr(rul, "feature_importances_", [])
    feature_importance = [
        {"feature": name, "importance": round(float(value), 6)}
        for name, value in zip(feature_names, importances)
    ]

    return {
        "mae": data.get("mae", data.get("MAE")),
        "rmse": data.get("rmse", data.get("RMSE")),
        "nasaScore": data.get("nasa_score", data.get("nasaScore", data.get("NASA Score"))),
        "trainingDataset": "NASA C-MAPSS FD001",
        "modelVersion": VERSION,
        "lastTrainedAt": None,
        "featureImportance": feature_importance,
        "trainingObservations": 20631,
        "testEngines": data.get("test_engines", data.get("testEngines")),
        "anomalyModel": "Isolation Forest",
        "anomalyMetricsNote": "No labelled anomaly ground truth was used to calculate precision, recall or F1."
    }

@app.post("/api/v1/datasets/upload")
async def upload_dataset(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(400, "Only CSV files are accepted")
    content = await file.read()
    path = UPLOADS / f"{uuid.uuid4().hex}_{Path(file.filename).name}"
    try:
        df = pd.read_csv(path_or_buf=content)
    except Exception as e:
        raise HTTPException(400, f"Invalid CSV: {e}")
    required = {"machine_id","timestamp"}
    missing = required - set(df.columns)
    errors = [f"Missing required column: {c}" for c in sorted(missing)]
    sensor_columns = {"temperature","vibration","pressure"}
    if not sensor_columns.intersection(set(df.columns)):
        errors.append("At least one sensor column is required: temperature, vibration or pressure")
    if not errors:
        path.write_bytes(content)
    return {
        "id":f"DS-{uuid.uuid4().hex[:8]}",
        "filename":file.filename,
        "sizeBytes":len(content),
        "rows":len(df),
        "uploadedAt":datetime.now(timezone.utc).isoformat(),
        "status":"error" if errors else "valid",
        "errors":errors,
        "preview":[{"column":c,"values":df[c].head(5).tolist()} for c in df.columns]
    }

@app.post("/api/v1/models/train-demo")
def train_demo_models():
    # Synthetic training data for pipeline testing only.
    # These models are NOT trained on NASA C-MAPSS.
    rng = np.random.default_rng(42)
    X = np.column_stack([
        rng.normal(70, 12, 2000),
        rng.normal(3, 1.2, 2000),
        rng.normal(40, 8, 2000),
        rng.normal(3500, 180, 2000)
    ])
    y = np.clip(220 - X[:,0]*0.8 - X[:,1]*12 + X[:,2]*0.4, 1, 250)
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    rul_model = RandomForestRegressor(n_estimators=100, random_state=42)
    rul_model.fit(Xs, y)
    anomaly_model = IsolationForest(contamination=0.05, random_state=42)
    anomaly_model.fit(Xs)
    joblib.dump(rul_model, MODELS / "rul_model.pkl")
    joblib.dump(anomaly_model, MODELS / "anomaly_model.pkl")
    joblib.dump(scaler, MODELS / "scaler.pkl")
    return {
        "status":"trained",
        "trainingData":"synthetic demonstration data",
        "warning":"Not NASA C-MAPSS; do not report these metrics as validated industrial performance."
    }

