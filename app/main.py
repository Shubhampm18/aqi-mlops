# app/main.py
import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import os

# Load artifacts
model = joblib.load('models/best_aqi_model.pkl')
scaler = joblib.load('models/scaler.pkl')
city_dummy_cols = joblib.load('models/city_dummy_cols.pkl')
numeric_cols = joblib.load('models/numeric_cols.pkl')
cities = joblib.load('models/cities.pkl')

app = FastAPI(title="AQI Prediction API", description="Predict numeric AQI from city, pm25, pm10, month")

class PredictionInput(BaseModel):
    city: str
    pm25: float
    pm10: float
    month: int

@app.get("/")
def root():
    return {"message": "AQI Prediction API is running"}

@app.post("/predict")
def predict(input: PredictionInput):
    # Validate city
    if input.city not in cities:
        raise HTTPException(status_code=400, detail=f"City not recognized. Available: {cities}")
    
    # Create feature vector in the same order as training
    # Start with numeric features: pm25, pm10, month
    numeric_features = np.array([[input.pm25, input.pm10, input.month]])
    numeric_scaled = scaler.transform(numeric_features)
    
    # Create city dummy row (all zeros, then set the correct city column)
    city_dummy = np.zeros(len(city_dummy_cols))
    city_index = city_dummy_cols.index(f"city_{input.city}")
    city_dummy[city_index] = 1
    
    # Combine numeric and city dummy
    features = np.hstack([numeric_scaled.flatten(), city_dummy])
    
    # Predict
    prediction = model.predict([features])[0]
    
    return {"city": input.city, "aqi": round(prediction, 2)}