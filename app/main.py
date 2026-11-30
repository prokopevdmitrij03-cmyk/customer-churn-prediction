from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pickle
import numpy as np
import pandas as pd
from pathlib import Path

# Загружаем модель и scaler
BASE_DIR = Path(__file__).parent.parent

with open(BASE_DIR / "models" / "churn_model.pkl", "rb") as f:
    model = pickle.load(f)

with open(BASE_DIR / "models" / "scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

with open(BASE_DIR / "models" / "model_columns.pkl", "rb") as f:
    model_columns = pickle.load(f)

# Создаём FastAPI приложение
app = FastAPI(
    title="Customer Churn Prediction API",
    description="API для предсказания оттока клиентов",
    version="1.0.0"
)

# Модель данных для запроса
class CustomerData(BaseModel):
    gender: int
    SeniorCitizen: int
    Partner: int
    Dependents: int
    tenure: float
    PhoneService: int
    MultipleLines: int
    InternetService: str  # "DSL", "Fiber optic", "No"
    OnlineSecurity: int
    OnlineBackup: int
    DeviceProtection: int
    TechSupport: int
    StreamingTV: int
    StreamingMovies: int
    Contract: str  # "Month-to-month", "One year", "Two year"
    PaperlessBilling: int
    PaymentMethod: str  # "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
    MonthlyCharges: float
    TotalCharges: float

# Корневой endpoint
@app.get("/")
def root():
    return {
        "message": "Customer Churn Prediction API",
        "docs": "/docs",
        "version": "1.0.0"
    }

# Endpoint для предсказания
@app.post("/predict")
def predict(customer: CustomerData):
    try:
        # Преобразуем в DataFrame
        data = pd.DataFrame([customer.dict()])
        
        # One-Hot Encoding для категориальных признаков
        data = pd.get_dummies(data, columns=['InternetService', 'Contract', 'PaymentMethod'])
        
        # Добавляем недостающие колонки (если есть)
        for col in model_columns:
            if col not in data.columns:
                data[col] = 0
        
        # Убираем лишние колонки
        data = data[model_columns]
        
        # Масштабируем числовые признаки
        num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
        data[num_cols] = scaler.transform(data[num_cols])
        
        # Предсказание
        prediction = model.predict(data)[0]
        probability = model.predict_proba(data)[0, 1]
        
        return {
            "churn_prediction": int(prediction),
            "churn_probability": round(float(probability), 4),
            "interpretation": "Высокий риск оттока" if probability > 0.5 else "Низкий риск оттока"
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Health check
@app.get("/health")
def health():
    return {"status": "healthy"}