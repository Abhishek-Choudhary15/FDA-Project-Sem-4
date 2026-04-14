import sys
import os

from pathlib import Path

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from src.fetch_data import get_coordinates, get_air_quality

# -------------------------------
# CONFIG
# -------------------------------
st.set_page_config(page_title="AQI Predictor (Live)", layout="centered")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR.parent / "models" / "aqi_model.pkl"
FI_PATH = BASE_DIR.parent / "models" / "feature_importance.png"

# -------------------------------
# LOAD MODEL
# -------------------------------
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

# -------------------------------
# CACHE API CALLS (avoid rate limit)
# -------------------------------
@st.cache_data(ttl=300)
def fetch_city_data(city):
    lat, lon = get_coordinates(city)
    return get_air_quality(lat, lon)

# -------------------------------
# AQI CATEGORY
# -------------------------------
def get_aqi_category(aqi):
    if aqi <= 50:
        return "Good", "green"
    elif aqi <= 100:
        return "Moderate", "yellow"
    elif aqi <= 200:
        return "Poor", "orange"
    elif aqi <= 300:
        return "Very Poor", "red"
    else:
        return "Severe", "violet"

# -------------------------------
# UI
# -------------------------------
st.title("🌍 Live AQI Predictor")
st.caption("Fetch real-time pollutant data → Predict AQI")

city = st.text_input("Enter City", "Delhi")

if st.button("Fetch Live AQI"):
    try:
        data = fetch_city_data(city)

        st.markdown("### Live Pollutant Data")
        st.json(data)

        input_df = pd.DataFrame([data])

        prediction = float(model.predict(input_df)[0])
        category, color = get_aqi_category(prediction)

        st.markdown("---")
        st.subheader(f"Predicted AQI: **{prediction:.2f}**")
        st.markdown(f"### AQI Category: :{color}[{category}]")

        # Chart
        st.markdown("### Pollutant Levels")
        st.bar_chart(input_df.T)

        # Feature importance
        st.markdown("### Model Feature Importance")
        if FI_PATH.exists():
            st.image(str(FI_PATH), use_container_width=True)
        else:
            importance = model.feature_importances_
            features = ['CO','NO2','O3','PM10','PM2.5','SO2']
            fig, ax = plt.subplots()
            ax.barh(features, importance)
            st.pyplot(fig)

    except Exception as e:
        st.error(f"Error: {e}")