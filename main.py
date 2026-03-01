import os
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# FastAPI App
app = FastAPI(
    title="Sigiriya Digital Twin - Risk Prediction API",
    description="Backend API serving risk prediction models (Fog, Slip, Heat Stress).",
    version="1.0.0"
)

# Paths to models
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "Visualization", "Risk Prediction")

# Global dict to store models
models = {}

@app.on_event("startup")
def load_models():
    """Load the machine learning models on app startup."""
    try:
        models["fog_risk"] = joblib.load(os.path.join(MODELS_DIR, "best_fog_risk_model.joblib"))
        models["slip_risk"] = joblib.load(os.path.join(MODELS_DIR, "best_slip_risk_model.joblib"))
        models["heat_stress"] = joblib.load(os.path.join(MODELS_DIR, "best_heat_stress_model.joblib"))
        print("Successfully loaded all models.")
    except Exception as e:
        print(f"Error loading models: {e}")


# Input Schema
class PredictionRequest(BaseModel):
    temp_api: float
    hum_api: float
    wind_api: float
    rain_api: float
    cloud_api: float
    temp_local: float
    hum_local: float
    wind_local: float
    rain_local: float
    visitor_count: int
    hour: int

# Output Schema
class PredictionResponse(BaseModel):
    fog_risk: int
    slip_risk: int
    heat_stress: int

@app.get("/")
def health_check():
    """Simple endpoint to verify the backend is running."""
    loaded = all(k in models for k in ["fog_risk", "slip_risk", "heat_stress"])
    return {
        "status": "online",
        "models_loaded": loaded
    }

@app.post("/predict", response_model=PredictionResponse)
def predict_risks(request: PredictionRequest):
    """
    Takes weather and visitor parameters and returns
    predictions for fog risk, slip risk, and heat stress.
    """
    if not all(k in models for k in ["fog_risk", "slip_risk", "heat_stress"]):
        raise HTTPException(status_code=503, detail="Models are not loaded.")

    try:
        # Convert request to pandas DataFrame as expected by the models
        input_data = pd.DataFrame([request.model_dump()])

        # Make predictions
        fog_pred = int(models["fog_risk"].predict(input_data)[0])
        slip_pred = int(models["slip_risk"].predict(input_data)[0])
        heat_pred = int(models["heat_stress"].predict(input_data)[0])

        return PredictionResponse(
            fog_risk=fog_pred,
            slip_risk=slip_pred,
            heat_stress=heat_pred
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
