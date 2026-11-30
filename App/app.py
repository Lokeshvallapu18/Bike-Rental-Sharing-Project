
import streamlit as st
import pandas as pd
import joblib
import os
from datetime import date

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Bike Sharing Demand Prediction",
    page_icon="🚲",
    layout="wide"
)

# --------------------------------
# CUSTOM CSS - NAVY & MERCURY THEME
# --------------------------------

st.markdown("""
<style>

/* Main background */
.stApp {
    background: #07152F;
    color: #E8EDF5;
}

/* Main headings */
h1, h2, h3 {
    color: #C0C0C0 !important;
}

/* Normal text and labels */
p, label, span {
    color: #E8EDF5;
}

/* Input fields */
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background-color: #19365F;
    border: 1px solid #C0C0C0;
}

/* Slider colour */
div[data-testid="stSlider"] [role="slider"] {
    background-color: #C0C0C0;
}

/* Slider track */
div[data-testid="stSlider"] div[data-baseweb="slider"] {
    color: #C0C0C0;
}

/* Date picker */
div[data-testid="stDateInput"] input {
    background-color: #19365F;
    color: #FFFFFF;
    border: 1px solid #C0C0C0;
}

/* Buttons */
.stButton > button {
    background-color: #C0C0C0;
    color: #07152F !important;
    border: 1px solid #E8EDF5;
    border-radius: 10px;
    font-weight: bold;
}

/* Button hover */
.stButton > button:hover {
    background-color: #E8EDF5;
    color: #07152F !important;
    border: 1px solid #C0C0C0;
}

/* Dividers */
hr {
    border-color: #C0C0C0;
}

</style>
""", unsafe_allow_html=True)

# --------------------------------
# PROJECT PATHS
# --------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "Models")

# --------------------------------
# LOAD TRAINED MODEL AND FILES
# --------------------------------

model = joblib.load(
    os.path.join(
        MODEL_DIR,
        "Bike_Rental_sharing_project_best_rf_model.pkl"
    )
)

scaled_features = joblib.load(
    os.path.join(
        MODEL_DIR,
        "Bike_Sharing_Scaled_Features.pkl"
    )
)

scaler = joblib.load(
    os.path.join(
        MODEL_DIR,
        "Bike_Rental_project_scaler.pkl"
    )
)

# --------------------------------
# VALIDATE FEATURE CONFIGURATION
# --------------------------------

features = [
    'year',
    'month',
    'hour',
    'weekday',
    'temp',
    'humidity',
    'windspeed',
    'season_fall',
    'season_springer',
    'season_summer',
    'season_winter',
    'holiday_No',
    'holiday_Yes',
    'workingday_No work',
    'workingday_Working Day',
    'weathersit_Clear',
    'weathersit_Heavy Rain',
    'weathersit_Light Snow',
    'weathersit_Mist'
]

if list(scaler.feature_names_in_) != scaled_features:
    st.error("Scaler feature names do not match the saved scaled features.")
    st.stop()

if not set(scaled_features).issubset(features):
    st.error("Some scaled features are missing from model features.")
    st.stop()

# --------------------------------
# STREAMLIT APPLICATION
# --------------------------------

st.title("🚲 Bike Sharing Demand Prediction")

st.write(
    "Predict the number of bikes rented based on "
    "date, time and weather conditions."
)

st.header("Enter Bike Rental Details")

# --------------------------------
# DATE AND TIME INPUTS
# --------------------------------

date_col, hour_col = st.columns([2, 1])

with date_col:
    selected_date = st.date_input(
        "DATE",
        value=date(2012, 6, 15),
        min_value=date(2011, 1, 1),
        max_value=date(2012, 12, 31),
        format="YYYY/MM/DD"
    )

with hour_col:
    hr = st.selectbox(
        "HOUR",
        list(range(24)),
        index=8,
        format_func=lambda x: f"{x:02d}:00"
    )

# Extract date features
year = selected_date.year
month = selected_date.month

# Dataset weekday: Sunday = 0
weekday = (selected_date.weekday() + 1) % 7

st.divider()

# --------------------------------
# WEATHER CONDITIONS
# --------------------------------

st.subheader("Weather Conditions")

col1, col2 = st.columns(2)

with col1:
    season = st.selectbox(
        "Select Season",
        ["springer", "summer", "fall", "winter"]
    )

    holiday = st.selectbox(
        "Is it a holiday?",
        ["No", "Yes"]
    )

with col2:
    workingday = st.selectbox(
        "Is it a working day?",
        ["Working Day", "No work"]
    )

    weather = st.selectbox(
        "Select Weather",
        ["Clear", "Mist", "Light Snow", "Heavy Rain"]
    )

col3, col4, col5 = st.columns(3)

with col3:
    temp = st.slider(
        "Temperature",
        0.0, 1.0, 0.5
    )

with col4:
    hum = st.slider(
        "Humidity",
        0.0, 1.0, 0.5
    )

with col5:
    windspeed = st.slider(
        "Wind Speed",
        0.0, 1.0, 0.2
    )

st.divider()

# --------------------------------
# PREDICTION
# --------------------------------

if st.button("Predict Bike Rentals", use_container_width=True):

    input_data = {}

    # Numerical features
    input_data["year"] = year
    input_data["month"] = month
    input_data["hour"] = hr
    input_data["weekday"] = weekday
    input_data["temp"] = temp
    input_data["humidity"] = hum
    input_data["windspeed"] = windspeed

    # Season encoding
    input_data["season_fall"] = int(season == "fall")
    input_data["season_springer"] = int(season == "springer")
    input_data["season_summer"] = int(season == "summer")
    input_data["season_winter"] = int(season == "winter")

    # Holiday encoding
    input_data["holiday_No"] = int(holiday == "No")
    input_data["holiday_Yes"] = int(holiday == "Yes")

    # Working day encoding
    input_data["workingday_No work"] = int(
        workingday == "No work"
    )
    input_data["workingday_Working Day"] = int(
        workingday == "Working Day"
    )

    # Weather encoding
    input_data["weathersit_Clear"] = int(weather == "Clear")
    input_data["weathersit_Heavy Rain"] = int(
        weather == "Heavy Rain"
    )
    input_data["weathersit_Light Snow"] = int(
        weather == "Light Snow"
    )
    input_data["weathersit_Mist"] = int(weather == "Mist")

    # Create DataFrame in exact training feature order
    input_df = pd.DataFrame(
        [input_data],
        columns=features,
        dtype=float
    )

    # Apply saved MinMaxScaler
    input_df.loc[:, scaled_features] = scaler.transform(
        input_df.loc[:, scaled_features]
    )

    # Predict
    prediction = model.predict(input_df)

    predicted_count = max(0, round(float(prediction[0])))

    st.success(
        f"Predicted Bike Rentals: {predicted_count}"
    )
