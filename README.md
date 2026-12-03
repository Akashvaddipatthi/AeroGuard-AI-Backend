## Live Backend

**Backend API:** https://aeroguard-ai-backend-rsbv.onrender.com

**Health Check:** https://aeroguard-ai-backend-rsbv.onrender.com/api/v1/health

**API Documentation:** https://aeroguard-ai-backend-rsbv.onrender.com/docs

**Deployment Status:** Live


# AeroGuard AI
### Intelligent Equipment Failure Prediction and Remaining Useful Life Estimation

AeroGuard AI is a predictive-maintenance prototype that combines machine learning models, a FastAPI backend and a React dashboard to estimate equipment Remaining Useful Life (RUL) and identify unusual sensor patterns.

## Key Features

- Remaining Useful Life prediction using Random Forest Regression.
- Sensor anomaly detection using Isolation Forest.
- NASA C-MAPSS FD001 dataset integration.
- REST API built with FastAPI.
- Model performance metrics and feature importance.
- Machine fleet, maintenance alerts and analytics dashboard.
- Dataset CSV upload and validation endpoint.
- Automated API smoke tests using pytest.

## Technology Stack

**Backend:** Python, FastAPI, Uvicorn  
**Machine Learning:** Scikit-learn, Random Forest, Isolation Forest  
**Data Processing:** Pandas, NumPy  
**Model Persistence:** Joblib  
**Frontend:** React, TypeScript, Vite  
**Testing:** Pytest  

## Model Evaluation

The current RUL model was trained using NASA C-MAPSS FD001.

| Metric | Result |
|---|---:|
| Training observations | 20,631 |
| Test engines | 100 |
| MAE | 13.72 cycles |
| RMSE | 18.27 cycles |
| NASA scoring metric | 585.26 |

The model estimates RUL in cycles, not days.

The anomaly detector uses Isolation Forest. Labelled anomaly ground truth was not used to calculate precision, recall or F1. Its score must not be interpreted as a calibrated probability.

## Project Structure

```text
aeroguard-ai-backend/
├── main.py
├── train_model.py
├── requirements.txt
├── requirements-dev.txt
├── tests/
│   └── test_api_smoke.py
├── models/
│   ├── nasa_rul_model.pkl
│   ├── nasa_anomaly_model.pkl
│   ├── nasa_anomaly_scaler.pkl
│   └── nasa_metrics.json
└── data/
    └── C-MAPSS/
```

The React frontend is maintained separately.

## Setup

### 1. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

### 3. Prepare model artifacts and dataset

Place the required trained model files in the `models/` directory.

Place the NASA C-MAPSS FD001 training and test files in `data/C-MAPSS/` when retraining or reproducing the evaluation.

Use the project's training script and verify its expected input/output paths before retraining.

### 4. Start the API

```powershell
python -m uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

API base URL:

`http://127.0.0.1:8000/api/v1`

Interactive API documentation:

`http://127.0.0.1:8000/docs`

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/v1/health` | Backend and model health |
| GET | `/api/v1/nasa/sample/{engine_id}` | NASA test-engine sensor sample |
| GET | `/api/v1/machines` | Machine fleet |
| GET | `/api/v1/machines/{machine_id}` | Machine details |
| POST | `/api/v1/predictions/rul` | RUL prediction |
| POST | `/api/v1/predictions/anomaly` | Anomaly detection |
| GET | `/api/v1/alerts` | Maintenance alerts |
| POST | `/api/v1/alerts/{alert_id}/acknowledge` | Acknowledge alert |
| GET | `/api/v1/analytics/overview` | Analytics summary |
| GET | `/api/v1/models/metrics` | Model metrics |
| POST | `/api/v1/datasets/upload` | Upload dataset |
| POST | `/api/v1/models/train-demo` | Demo training endpoint |

## Automated Tests

Start the backend first, then run:

```powershell
python -m pytest tests/ -v
```

The API smoke tests verify health, NASA sample feature dimensions, model metrics, RUL prediction and anomaly prediction.

## Frontend

The React frontend is maintained in a separate project directory.

Install its dependencies and start it with:

```powershell
npm install
npm run dev
```

Configure the frontend API base URL as:

`http://localhost:8000/api/v1`

## Limitations and Responsible Use

- This is a prototype and research/portfolio project, not a certified industrial safety system.
- NASA C-MAPSS FD001 is a turbofan simulation benchmark; results do not establish performance on real industrial equipment.
- Industrial deployment requires domain-specific data, validation and monitoring.
- Anomaly detection has not been evaluated against labelled fault ground truth.
- The demo industrial fleet and NASA benchmark predictions are separate workflows.

## Future Improvements

- Database persistence for machines, predictions and maintenance events.
- CI pipeline and expanded automated test coverage.
- Containerized deployment.
- Model drift monitoring and retraining workflow.
- Validation on real industrial sensor datasets.

---
Developed as a machine-learning and software-engineering portfolio project.
