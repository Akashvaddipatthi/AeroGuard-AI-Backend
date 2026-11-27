import json
import os
import urllib.request
import urllib.error

import pytest

BASE = os.getenv("AEROGUARD_API", "http://127.0.0.1:8000/api/v1")


def api_request(path, method="GET", payload=None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        BASE + path,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"},
    )

    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8")
        try:
            body = json.loads(body)
        except json.JSONDecodeError:
            pass
        return error.code, body


@pytest.fixture(scope="module")
def nasa_sample():
    status, data = api_request("/nasa/sample/1")
    assert status == 200
    return data


def test_health_and_models_loaded():
    status, data = api_request("/health")
    assert status == 200
    assert data["status"] == "ok"
    assert data["nasaModelsLoaded"] is True


def test_nasa_sample_has_expected_sensor_features(nasa_sample):
    assert nasa_sample["dataset"] == "NASA C-MAPSS FD001"
    assert nasa_sample["engineId"] == 1
    assert len(nasa_sample["rulSensorValues"]) == 25
    assert len(nasa_sample["anomalySensorValues"]) == 21


def test_model_metrics_are_available():
    status, data = api_request("/models/metrics")
    assert status == 200
    assert data["trainingObservations"] == 20631
    assert data["testEngines"] == 100
    assert data["mae"] > 0
    assert data["rmse"] > 0
    assert data["nasaScore"] > 0


def test_rul_prediction_returns_cycles(nasa_sample):
    status, data = api_request(
        "/predictions/rul",
        "POST",
        {
            "machineId": "NASA-FD001-ENGINE-1",
            "sensorValues": nasa_sample["rulSensorValues"],
        },
    )
    assert status == 200
    assert isinstance(data["predictedRulCycles"], (int, float))
    assert data["predictedRulCycles"] >= 0
    assert data["unit"] == "cycles"


def test_anomaly_prediction_returns_model_result(nasa_sample):
    status, data = api_request(
        "/predictions/anomaly",
        "POST",
        {
            "machineId": "NASA-FD001-ENGINE-1",
            "sensorValues": nasa_sample["anomalySensorValues"],
        },
    )
    assert status == 200
    assert isinstance(data["score"], (int, float))
    assert isinstance(data["isAnomaly"], bool)
