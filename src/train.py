# src/train.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import time
import mlflow
import mlflow.sklearn

def main():
    # Load preprocessed data
    X = pd.read_csv('models/X_preprocessed.csv')
    y = pd.read_csv('models/y_preprocessed.csv').squeeze()

    # Split data (same random_state)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Models to compare (exactly as in Kaggle)
    models = {
        'Linear Regression': LinearRegression(),
        'Ridge Regression': Ridge(alpha=1.0),
        'Lasso Regression': Lasso(alpha=0.01),
        'Decision Tree': DecisionTreeRegressor(random_state=42),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
        'XGBoost': XGBRegressor(n_estimators=100, random_state=42, verbosity=0)
    }

    results = []
    best_model = None
    best_mae = float('inf')

    # Set up MLflow experiment
    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("AQI_Model_Comparison")

    for name, model in models.items():
        with mlflow.start_run(run_name=name):
            start = time.time()
            model.fit(X_train, y_train)
            train_time = time.time() - start

            y_pred = model.predict(X_test)
            mae = mean_absolute_error(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            r2 = r2_score(y_test, y_pred)

            # Log parameters and metrics
            mlflow.log_params(model.get_params())
            mlflow.log_metric("mae", mae)
            mlflow.log_metric("rmse", rmse)
            mlflow.log_metric("r2", r2)
            mlflow.log_metric("train_time_seconds", train_time)

            # Log model
            mlflow.sklearn.log_model(model, artifact_path=f"model_{name.replace(' ', '_')}")

            results.append({
                'Model': name,
                'MAE': mae,
                'RMSE': rmse,
                'R²': r2,
                'Train Time (s)': train_time
            })

            if mae < best_mae:
                best_mae = mae
                best_model = model

    # Show results
    results_df = pd.DataFrame(results).sort_values('MAE')
    print(results_df.to_string(index=False))

    # Save best model (Lasso) locally
    joblib.dump(best_model, 'models/best_aqi_model.pkl')
    print(f" Best model: {best_model.__class__.__name__} with MAE: {best_mae:.4f}")
    print("Saved as 'models/best_aqi_model.pkl'")

if __name__ == '__main__':
    main()