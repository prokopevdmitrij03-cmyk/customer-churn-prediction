import streamlit as st
import pickle
import pandas as pd
import numpy as np
from pathlib import Path

# Заголовок
st.set_page_config(page_title="Customer Churn Prediction", page_icon="📊", layout="wide")

st.title("📊 Customer Churn Prediction")
st.markdown("Предсказание оттока клиентов телекоммуникационной компании")

# Загружаем модель
BASE_DIR = Path(__file__).parent.parent

@st.cache_resource
def load_model():
    with open(BASE_DIR / "models" / "churn_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open(BASE_DIR / "models" / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open(BASE_DIR / "models" / "model_columns.pkl", "rb") as f:
        columns = pickle.load(f)
    return model, scaler, columns

model, scaler, model_columns = load_model()

# Форма ввода данных
st.sidebar.header("Введите данные клиента")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Пол", ["Female", "Male"])
    SeniorCitizen = st.selectbox("Пожилой гражданин", ["No", "Yes"])
    Partner = st.selectbox("Партнёр", ["No", "Yes"])
    Dependents = st.selectbox("Иждивенцы", ["No", "Yes"])
    tenure = st.slider("Срок (месяцы)", 0, 72, 12)
    PhoneService = st.selectbox("Телефон", ["No", "Yes"])
    MultipleLines = st.selectbox("Несколько линий", ["No", "Yes", "No phone service"])

with col2:
    InternetService = st.selectbox("Интернет", ["DSL", "Fiber optic", "No"])
    OnlineSecurity = st.selectbox("Онлайн-безопасность", ["No", "Yes"])
    OnlineBackup = st.selectbox("Онлайн-резерв", ["No", "Yes"])
    DeviceProtection = st.selectbox("Защита устройства", ["No", "Yes"])
    TechSupport = st.selectbox("Техподдержка", ["No", "Yes"])
    StreamingTV = st.selectbox("Стриминг ТВ", ["No", "Yes"])
    StreamingMovies = st.selectbox("Стриминг фильмов", ["No", "Yes"])

col3, col4 = st.columns(2)

with col3:
    Contract = st.selectbox("Контракт", ["Month-to-month", "One year", "Two year"])
    PaperlessBilling = st.selectbox("Безбумажные счета", ["No", "Yes"])

with col4:
    PaymentMethod = st.selectbox("Способ оплаты", 
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
    MonthlyCharges = st.number_input("Ежемесячные платежи ($)", 0.0, 200.0, 70.0)
    TotalCharges = st.number_input("Общие начисления ($)", 0.0, 10000.0, 1000.0)

# Кнопка предсказания
if st.button("🔮 Предсказать", type="primary"):
    # Подготовка данных
    data = pd.DataFrame({
        'gender': [1 if gender == "Male" else 0],
        'SeniorCitizen': [1 if SeniorCitizen == "Yes" else 0],
        'Partner': [1 if Partner == "Yes" else 0],
        'Dependents': [1 if Dependents == "Yes" else 0],
        'tenure': [tenure],
        'PhoneService': [1 if PhoneService == "Yes" else 0],
        'MultipleLines': [1 if MultipleLines == "Yes" else 0],
        'InternetService': [InternetService],
        'OnlineSecurity': [1 if OnlineSecurity == "Yes" else 0],
        'OnlineBackup': [1 if OnlineBackup == "Yes" else 0],
        'DeviceProtection': [1 if DeviceProtection == "Yes" else 0],
        'TechSupport': [1 if TechSupport == "Yes" else 0],
        'StreamingTV': [1 if StreamingTV == "Yes" else 0],
        'StreamingMovies': [1 if StreamingMovies == "Yes" else 0],
        'Contract': [Contract],
        'PaperlessBilling': [1 if PaperlessBilling == "Yes" else 0],
        'PaymentMethod': [PaymentMethod],
        'MonthlyCharges': [MonthlyCharges],
        'TotalCharges': [TotalCharges]
    })
    
    # One-Hot Encoding
    data = pd.get_dummies(data, columns=['InternetService', 'Contract', 'PaymentMethod'])
    
    # Добавляем недостающие колонки
    for col in model_columns:
        if col not in data.columns:
            data[col] = 0
    
    data = data[model_columns]
    
    # Масштабирование
    num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    data[num_cols] = scaler.transform(data[num_cols])
    
    # Предсказание
    prediction = model.predict(data)[0]
    probability = model.predict_proba(data)[0, 1]
    
    # Вывод результатов
    st.markdown("---")
    st.subheader("📈 Результат")
    
    col_res1, col_res2 = st.columns(2)
    
    with col_res1:
        if prediction == 1:
            st.error("⚠️ ВЫСОКИЙ РИСК ОТТОКА")
        else:
            st.success("✅ НИЗКИЙ РИСК ОТТОКА")
    
    with col_res2:
        st.metric("Вероятность оттока", f"{probability:.1%}")
    
    # Прогресс-бар
    st.progress(probability)
    
    # Рекомендации
    st.markdown("---")
    st.subheader("💡 Рекомендации")
    
    if probability > 0.5:
        if Contract == "Month-to-month":
            st.write("• Предложить долгосрочный контракт со скидкой")
        if InternetService == "Fiber optic":
            st.write("• Проверить качество Fiber optic связи")
        if OnlineSecurity == "No":
            st.write("• Предложить подключить Online Security")
        if TechSupport == "No":
            st.write("• Предложить техподдержку")
        if PaymentMethod == "Electronic check":
            st.write("• Предложить автоматическую оплату")
    else:
        st.write("• Клиент лоялен, можно предложить апселл")