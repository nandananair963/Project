import streamlit as st
import pandas as pd
import requests
from sklearn.ensemble import RandomForestClassifier

# Page Setup
st.set_page_config(page_title="Noida AQI AI Alert System", page_icon="🌫️", layout="centered")

st.title("🌫️ AI Air Quality Alert System (Noida)")
st.caption("CBSE Class 11 AI Capstone Project | SDG 13: Climate Action")

# 1. Train the Random Forest AI Model
@st.cache_resource
def load_and_train_model():
    df = pd.read_csv("noida_aqi_data.csv")
    X = df[["pm2_5", "pm10", "no2", "wind_speed"]]
    y = df["tomorrow_risk"]
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    return model

model = load_and_train_model()

# 2. Fetch Live Noida Air Quality & Weather from Open-Meteo (No API Key Needed)
def fetch_live_noida_data():
    aqi_url = "https://open-meteo.com"
    weather_url = "https://open-meteo.com"
    
    try:
        aqi_res = requests.get(aqi_url, timeout=5).json()
        weather_res = requests.get(weather_url, timeout=5).json()
        
        pm25 = aqi_res["current"]["pm2_5"]
        pm10 = aqi_res["current"]["pm10"]
        no2 = aqi_res["current"]["nitrogen_dioxide"]
        wind = weather_res["current"]["wind_speed_10m"]
        return pm25, pm10, no2, wind, True
    except Exception:
        return 140.0, 260.0, 60.0, 5.2, False

st.subheader("📡 Live Noida Sensor Readings")
pm25, pm10, no2, wind, is_live = fetch_live_noida_data()

if is_live:
    st.success("Connected to Live Satellite & Weather Feed (Noida, UP)")
else:
    st.warning("Using fallback sample readings (Check internet connection)")

col1, col2, col3, col4 = st.columns(4)
col1.metric("PM 2.5", f"{pm25} µg/m³")
col2.metric("PM 10", f"{pm10} µg/m³")
col3.metric("NO₂", f"{no2} µg/m³")
col4.metric("Wind Speed", f"{wind} km/h")

st.divider()

# 3. Interactive Simulator for Viva Demonstration
st.subheader("🤖 AI Tomorrow Risk Predictor")
st.write("Adjust sliders below to simulate different pollution/weather conditions during your presentation:")

sim_pm25 = st.slider("PM 2.5 (µg/m³)", 10.0, 400.0, float(pm25))
sim_pm10 = st.slider("PM 10 (µg/m³)", 20.0, 600.0, float(pm10))
sim_no2 = st.slider("NO₂ (µg/m³)", 5.0, 150.0, float(no2))
sim_wind = st.slider("Wind Speed (km/h)", 0.5, 30.0, float(wind))

# Predict using AI Model
input_data = pd.DataFrame([[sim_pm25, sim_pm10, sim_no2, sim_wind]], 
                          columns=["pm2_5", "pm10", "no2", "wind_speed"])
prediction = model.predict(input_data)[0]

st.subheader("📢 School Advisory Output:")
if prediction == "Safe":
    st.success(f"**PREDICTION: {prediction.upper()}** — Outdoor morning assembly and PE classes can proceed normally.")
elif prediction == "Moderate":
    st.warning(f"**PREDICTION: {prediction.upper()}** — Limit heavy outdoor sports; advise sensitive/asthmatic students to wear masks.")
else:
    st.error(f"**PREDICTION: {prediction.upper()}** — HIGH ALERT! Cancel outdoor sports and hold morning assembly indoors.")
