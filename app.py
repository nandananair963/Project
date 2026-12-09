import streamlit as st
import pandas as pd
import requests
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from datetime import datetime

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Noida AeroGuard AI | School AQI Predictor",
    page_icon="🛡️",
    layout="wide"
)

# Custom CSS for a sleek dashboard look
st.markdown("""
    <style>
    .main {background-color: #f8f9fa;}
    .stMetric {background-color: #ffffff; padding: 15px; border-radius: 10px; box-shadow: 0 2px 4px rgba(0,0,0,0.05);}
    </style>
""", unsafe_allow_html=True)

# --- HEADER ---
col_title, col_badge = st.columns([4, 1])
with col_title:
    st.title("🛡️ Noida AeroGuard AI")
    st.markdown("**Predictive School Air Quality & Health Advisory System** | *CBSE Class 11 AI Capstone (Code 843)*")
with col_badge:
    st.info("🌍 **UN SDG 13 & 3**\nClimate & Health")

st.divider()

# --- 1. TRAIN MACHINE LEARNING MODEL ---
@st.cache_resource
def load_and_train_model():
    df = pd.read_csv("noida_aqi_data.csv")
    features = ["pm2_5", "pm10", "no2", "wind_speed"]
    X = df[features]
    y = df["tomorrow_risk"]
    
    model = RandomForestClassifier(n_estimators=150, random_state=42)
    model.fit(X, y)
    
    # Extract feature importance for Viva explanation
    importances = pd.DataFrame({
        "Factor": ["PM 2.5", "PM 10", "Nitrogen Dioxide (NO₂)", "Wind Speed"],
        "Importance (%)": (model.feature_importances_ * 100).round(1)
    }).sort_values(by="Importance (%)", ascending=True)
    
    return model, importances

model, feature_importances = load_and_train_model()

# --- 2. FETCH LIVE NOIDA DATA (FIXED OPEN-METEO ENDPOINTS) ---
@st.cache_data(ttl=600) # Refresh every 10 minutes
def fetch_live_noida_data():
    # Exact Open-Meteo API URLs for Noida (Lat: 28.5355, Lon: 77.3910)
    aqi_url = "https://air-quality-api.open-meteo.com/v1/air-quality?latitude=28.5355&longitude=77.3910&current=pm10,pm2_5,nitrogen_dioxide&hourly=pm2_5,pm10&forecast_days=1"
    weather_url = "https://api.open-meteo.com/v1/forecast?latitude=28.5355&longitude=77.3910&current=wind_speed_10m,temperature_2m"
    
    try:
        aqi_res = requests.get(aqi_url, timeout=6).json()
        weather_res = requests.get(weather_url, timeout=6).json()
        
        pm25 = aqi_res["current"]["pm2_5"]
        pm10 = aqi_res["current"]["pm10"]
        no2 = aqi_res["current"]["nitrogen_dioxide"]
        wind = weather_res["current"]["wind_speed_10m"]
        temp = weather_res["current"]["temperature_2m"]
        
        # Hourly forecast dataframe for charting
        hourly_df = pd.DataFrame({
            "Time": pd.to_datetime(aqi_res["hourly"]["time"]),
            "PM 2.5 (µg/m³)": aqi_res["hourly"]["pm2_5"],
            "PM 10 (µg/m³)": aqi_res["hourly"]["pm10"]
        })
        
        return pm25, pm10, no2, wind, temp, hourly_df, True
    except Exception:
        # Fallback data if offline
        fallback_df = pd.DataFrame({
            "Time": pd.date_range(start=datetime.now(), periods=24, freq="H"),
            "PM 2.5 (µg/m³)": [140 + (i % 5)*10 for i in range(24)],
            "PM 10 (µg/m³)": [260 + (i % 5)*15 for i in range(24)]
        })
        return 142.0, 265.0, 62.0, 5.2, 18.5, fallback_df, False

pm25, pm10, no2, wind, temp, hourly_df, is_live = fetch_live_noida_data()

# --- LIVE METRICS ROW ---
st.subheader("📡 Live Noida Telemetry (Sector 62 / NCR Grid)")
if is_live:
    st.caption("🟢 Connected to Live Open-Meteo Satellite Feed | Auto-updates every 10 mins")
else:
    st.caption("🟡 Offline Mode: Displaying cached Noida winter baseline data")

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("PM 2.5", f"{pm25} µg/m³", delta="Primary Pollutant", delta_color="inverse")
m2.metric("PM 10", f"{pm10} µg/m³")
m3.metric("NO₂ Level", f"{no2} µg/m³")
m4.metric("Wind Speed", f"{wind} km/h", delta="Dispersion Factor")
m5.metric("Temperature", f"{temp} °C")

st.divider()

# --- 3. INTERACTIVE AI SIMULATOR & PREDICTION ENGINE ---
left_col, right_col = st.columns([1, 1.3], gap="large")

with left_col:
    st.subheader("🎛️ Scenario Simulator")
    st.caption("Move sliders to test how weather & pollution shifts affect tomorrow's school risk:")
    
    sim_pm25 = st.slider("PM 2.5 Concentration (µg/m³)", 10.0, 400.0, float(pm25))
    sim_pm10 = st.slider("PM 10 Concentration (µg/m³)", 20.0, 600.0, float(pm10))
    sim_no2 = st.slider("Nitrogen Dioxide - NO₂ (µg/m³)", 5.0, 150.0, float(no2))
    sim_wind = st.slider("Wind Speed (km/h)", 0.5, 30.0, float(wind))

    # Run AI Prediction & Get Probabilities
    input_data = pd.DataFrame([[sim_pm25, sim_pm10, sim_no2, sim_wind]], 
                              columns=["pm2_5", "pm10", "no2", "wind_speed"])
    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]
    classes = model.classes_
    
    # Map probabilities cleanly
    prob_dict = dict(zip(classes, probabilities))
    confidence = round(max(probabilities) * 100, 1)

with right_col:
    st.subheader("🤖 AI Risk Assessment & Confidence")
    
    if prediction == "Safe":
        st.success(f"### ✅ TOMORROW'S FORECAST: SAFE ({confidence}% AI Confidence)")
        st.write("**Action Plan:** Air quality is within healthy limits. Morning assembly, outdoor PE classes, and sports practice can proceed normally.")
        notice_status = "NORMAL SCHEDULE: All outdoor assemblies and sports activities will proceed as planned."
    elif prediction == "Moderate":
        st.warning(f"### ⚠️ TOMORROW'S FORECAST: MODERATE ({confidence}% AI Confidence)")
        st.write("**Action Plan:** Elevated particulate matter detected. Shorten outdoor assembly to 10 minutes and exempt students with asthma/respiratory conditions.")
        notice_status = "PRECAUTIONARY ADVISORY: Outdoor sports will be limited. Sensitive students are advised to wear N95 masks."
    else:
        st.error(f"### 🚨 TOMORROW'S FORECAST: HAZARDOUS ({confidence}% AI Confidence)")
        st.write("**Action Plan:** Severe smog alert! Cancel all outdoor sports/PE periods, shift morning assembly indoors, and keep classroom windows closed.")
        notice_status = "HIGH POLLUTION ALERT: All outdoor activities and morning assemblies are suspended tomorrow. Classes will be held strictly indoors."

    # Probability Breakdown Bar Chart
    prob_df = pd.DataFrame({
        "Risk Level": list(prob_dict.keys()),
        "Probability (%)": [round(v * 100, 1) for v in prob_dict.values()]
    })
    fig_prob = px.bar(
        prob_df, x="Probability (%)", y="Risk Level", orientation="h",
        color="Risk Level",
        color_discrete_map={"Safe": "#28a745", "Moderate": "#ffc107", "Hazardous": "#dc3545"},
        title="Random Forest Decision Confidence Breakdown",
        height=220
    )
    fig_prob.update_layout(showlegend=False, margin=dict(l=10, r=10, t=35, b=10))
    st.plotly_chart(fig_prob, use_container_width=True)

st.divider()

# --- 4. ANALYTICS & VIVA EXPLAINABILITY TABS ---
tab1, tab2, tab3 = st.tabs(["📈 24-Hour Noida Forecast", "🧠 How the AI Thinks (Explainability)", "📩 Auto-School Circular"])

with tab1:
    st.markdown("**Hourly Particulate Matter Trend in Noida (Next 24 Hours)**")
    fig_trend = px.area(
        hourly_df, x="Time", y=["PM 2.5 (µg/m³)", "PM 10 (µg/m³)"],
        color_discrete_sequence=["#ff4b4b", "#ffa15a"]
    )
    fig_trend.update_layout(height=320, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig_trend, use_container_width=True)

with tab2:
    col_exp1, col_exp2 = st.columns([1.2, 1])
    with col_exp1:
        st.markdown("**Feature Importance: What drives the AI's decision?**")
        fig_imp = px.bar(
            feature_importances, x="Importance (%)", y="Factor", orientation="h",
            color_discrete_sequence=["#1f77b4"]
        )
        fig_imp.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig_imp, use_container_width=True)
    with col_exp2:
        st.markdown("**Viva Talking Points:**")
        st.info("""
        * **Algorithm:** Random Forest Classifier (combines 150 decision trees to prevent overfitting).
        * **Why Wind Speed matters:** Low wind speed traps pollutants near the ground (temperature inversion), turning moderate pollution into a hazardous smog event.
        * **Real-Time Pipeline:** Uses REST APIs (`requests`) to fetch live JSON telemetry from Open-Meteo satellites.
        """)

with tab3:
    st.markdown("**Ready-to-Send Parent & Staff Notification (Generated by AI)**")
    circular_text = f"""SUBJECT: School Air Quality & Outdoor Activity Advisory - {datetime.now().strftime('%d %b %Y')}

Dear Parents and Staff,

Based on real-time satellite telemetry from Noida (PM 2.5: {sim_pm25} µg/m³, Wind Speed: {sim_wind} km/h) and our AI Predictive Model, tomorrow's air quality risk level is classified as: {prediction.upper()}.

{notice_status}

Regards,
School Administration | Noida AeroGuard AI System"""
    st.code(circular_text, language="text")
