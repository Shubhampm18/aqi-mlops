# src/preprocess.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib
import os

def main():
    # Load raw data (adjust path if needed)
    df = pd.read_csv('data/raw/air_quality.csv')
    print("Shape:", df.shape)

    # Convert date and extract month
    df['date'] = pd.to_datetime(df['date'])
    df['month'] = df['date'].dt.month

    # Select features and target
    features = ['city', 'pm25', 'pm10', 'month']
    target = 'aqi'

    # Drop rows with missing values (none in your case, but safe)
    df = df.dropna(subset=features + [target])

    # One‑hot encode city
    city_dummies = pd.get_dummies(df['city'], prefix='city')
    df = pd.concat([df, city_dummies], axis=1)

    # Drop original city, date, and other pollutant columns (same as Kaggle)
    df = df.drop(columns=['city', 'date', 'aqi_category', 'no2', 'so2', 'co', 'o3'])

    print("Feature engineering complete")
    print("Columns:", df.columns.tolist())
    print("Shape:", df.shape)

    # Split X, y
    X = df.drop(columns=[target])
    y = df[target]

    # Identify numeric columns and city dummies
    numeric_cols = ['pm25', 'pm10', 'month']
    city_dummy_cols = [c for c in X.columns if c.startswith('city_')]

    # Scale numeric features
    scaler = StandardScaler()
    X_scaled = X.copy()
    X_scaled[numeric_cols] = scaler.fit_transform(X[numeric_cols])

    # Save all artifacts (same as Kaggle)
    os.makedirs('models', exist_ok=True)
    joblib.dump(scaler, 'models/scaler.pkl')
    joblib.dump(city_dummy_cols, 'models/city_dummy_cols.pkl')
    joblib.dump(numeric_cols, 'models/numeric_cols.pkl')
    joblib.dump(X.columns.tolist(), 'models/feature_columns.pkl')

    # Save preprocessed data for training
    X_scaled.to_csv('models/X_preprocessed.csv', index=False)
    y.to_csv('models/y_preprocessed.csv', index=False)

    # Extract city names for the dropdown
    cities = [col.replace('city_', '') for col in city_dummy_cols]
    joblib.dump(cities, 'models/cities.pkl')

    print("Preprocessing complete. Artifacts saved in 'models/'.")

if __name__ == '__main__':
    main()