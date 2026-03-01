# Sigiriya Digital Twin - Risk Prediction API

This is the backend API for the Sigiriya Digital Twin project, serving machine learning models for risk prediction (Fog, Slip, and Heat Stress) using FastAPI and Uvicorn.

## Prerequisites

- Python 3.9+
- Pip

## Setup Instructions

1. **Clone the repository** (if applicable):
   ```bash
   git clone <your-repo-url>
   cd visualization_backend
   ```

2. **Create a virtual environment**:
   ```bash
   python3 -m venv .venv
   ```

3. **Activate the virtual environment**:
   - On macOS/Linux:
     ```bash
     source .venv/bin/activate
     ```
   - On Windows:
     ```cmd
     .venv\Scripts\activate
     ```

4. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Running the API

Start the backend server using Uvicorn:

```bash
uvicorn main:app --reload
```

The API will be available at `http://127.0.0.1:8000`.

## API Endpoints

### 1. Health Check
- **Endpoint**: `GET /`
- **Description**: Verifies that the backend is running and the models are successfully loaded.
- **Example Response**:
  ```json
  {
      "status": "online",
      "models_loaded": true
  }
  ```

### 2. Predict Risk
- **Endpoint**: `POST /predict`
- **Description**: Accepts 11 environmental parameters and returns risk predictions.
- **Payload Example**:
  ```json
  {
      "temp_api": 29.5,
      "hum_api": 78.2,
      "wind_api": 3.1,
      "rain_api": 0.0,
      "cloud_api": 55.0,
      "temp_local": 30.1,
      "hum_local": 80.5,
      "wind_local": 2.5,
      "rain_local": 0.0,
      "visitor_count": 150,
      "hour": 14
  }
  ```
- **Response Example**:
  ```json
  {
      "fog_risk": 0,
      "slip_risk": 0,
      "heat_stress": 2
  }
  ```

## Models Location
The pre-trained machine learning models (`.joblib` files) are located in the `Visualization/Risk Prediction` directory. They are automatically loaded when the FastAPI server starts.
