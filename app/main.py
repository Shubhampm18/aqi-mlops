# app/main.py
import os
import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib

# ------------------------------
# Load model artifacts
# ------------------------------
model = joblib.load('models/best_aqi_model.pkl')
scaler = joblib.load('models/scaler.pkl')
city_dummy_cols = joblib.load('models/city_dummy_cols.pkl')
numeric_cols = joblib.load('models/numeric_cols.pkl')
cities = joblib.load('models/cities.pkl')

# ------------------------------
# FastAPI app
# ------------------------------
app = FastAPI(title="AQI Prediction API")

# Enable CORS – required for frontend to call the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static files (HTML, CSS, JS) from the "static" folder
static_dir = os.path.join(os.path.dirname(__file__), "static")
if not os.path.exists(static_dir):
    os.makedirs(static_dir)
app.mount("/static", StaticFiles(directory=static_dir), name="static")

# ------------------------------
# Root endpoint returns the HTML page
# ------------------------------
@app.get("/", response_class=HTMLResponse)
async def root():
    html_path = os.path.join(static_dir, "index.html")
    if os.path.exists(html_path):
        with open(html_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse(content="<h1>AQI Predictor</h1><p>Frontend not found.</p>")

# ------------------------------
# Prediction endpoint (unchanged)
# ------------------------------
class PredictionInput(BaseModel):
    city: str
    pm25: float
    pm10: float
    month: int

@app.post("/predict")
def predict(input: PredictionInput):
    if input.city not in cities:
        raise HTTPException(status_code=400, detail=f"City not recognized. Available: {cities}")

    numeric_features = np.array([[input.pm25, input.pm10, input.month]])
    numeric_scaled = scaler.transform(numeric_features)

    city_dummy = np.zeros(len(city_dummy_cols))
    city_index = city_dummy_cols.index(f"city_{input.city}")
    city_dummy[city_index] = 1

    features = np.hstack([numeric_scaled.flatten(), city_dummy])
    prediction = model.predict([features])[0]

    return {"city": input.city, "aqi": round(prediction, 2)}