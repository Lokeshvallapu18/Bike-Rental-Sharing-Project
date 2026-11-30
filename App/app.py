
import streamlit as st
import pandas as pd
import joblib
import os
from datetime import date

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Bike Rental Demand Predictor",
    page_icon="🚲",
    layout="wide"
)

# --------------------------------
# CUSTOM CSS - REFERENCE DESIGN
# --------------------------------

st.markdown("""
<style>

/* Main application background */
.stApp {
    background: #07152F;
    color: #FFFFFF;
}

/* Main content width */
.block-container {
    max-width: 1100px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Main headings */
h1, h2, h3 {
    color: #FFFFFF !important;
}

/* General text */
p, label, .stMarkdown {
    color: #DCE5F5;
}

/* Header */
.hero {
    text-align: center;
    padding: 15px 10px 25px 10px;
}

.hero-badge {
    display: inline-block;
    color: #F4C542;
    border: 1px solid #B99A45;
    border-radius: 30px;
    padding: 9px 20px;
    font-size: 12px;
    font-weight: bold;
    letter-spacing: 3px;
    margin-bottom: 15px;
}

.hero-title {
    font-size: 46px;
    font-weight: 800;
    color: #FFFFFF;
    margin: 5px 0 12px 0;
    line-height: 1.2;
}

.hero-title span {
    color: #F4C542;
}

.hero-description {
    color: #B9C7DC;
    font-size: 16px;
    line-height: 1.7;
    max-width: 650px;
    margin: auto;
}

/* Form container */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #101D38;
    border: 1px solid #344766;
    border-radius: 15px;
    padding: 18px;
}

/* Section headings */
.section-heading {
    color: #F4C542;
    font-size: 13px;
    font-weight: 800;
    letter-spacing: 2px;
    text-transform: uppercase;
    border-bottom: 1px solid #344766;
    padding-bottom: 10px;
    margin-top: 8px;
    margin-bottom: 15px;
}

/* Input labels */
div[data-testid="stWidgetLabel"] p {
    color: #DCE5F5 !important;
    font-size: 12px !important;
    font-weight: 700 !important;
}

/* Select boxes */
div[data-baseweb="select"] > div {
    background-color: #19365F !important;
    border: 1px solid #526A91 !important;
    border-radius: 9px !important;
}

/* Select box text */
div[data-baseweb="select"] span {
    color: #FFFFFF !important;
}

/* Date and number input fields */
div[data-baseweb="input"] > div {
    background-color: #19365F !important;
    border: 1px solid #526A91 !important;
    border-radius: 9px !important;
}

div[data-baseweb="input"] input {
    color: #FFFFFF !important;
}

/* Date picker */
div[data-testid="stDateInput"] input {
    background-color: #19365F !important;
    color: #FFFFFF !important;
}

/* Slider labels and values */
div[data-testid="stSlider"] {
    color: #FFFFFF !important;
}

/* Slider track */
div[data-testid="stSlider"] [data-baseweb="slider"] div {
    background-color: #F4C542;
}

/* Slider thumb */
div[data-testid="stSlider"] [role="slider"] {
    background-color: #F4C542 !important;
    border: 2px solid #FFFFFF !important;
}

/* Prediction button */
.stButton > button {
    background-color: #F4C542 !important;
    color: #07152F !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 12px 25px !important;
    font-weight: 800 !important;
    font-size: 15px !important;
    transition: 0.3s;
}

/* Button hover */
.stButton > button:hover {
    background-color: #FFD95C !important;
    color: #07152F !important;
    border: 1px solid #FFFFFF !important;
}

/* Divider */
hr {
    border-color: #344766 !important;
}

/* Success message */
div[data-testid="stAlert"] {
    border-radius: 10px;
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
# HEADER SECTION
# --------------------------------

st.markdown("""
<div class="hero">

    <div class="hero-badge">
        AI-POWERED DEMAND FORECASTING
    </div>

    <div class="hero-title">
        Bike Rental Demand <span>Predictor</span>
    </div>

    <div class="hero-description">
        Select the day and the weather conditions.
        The model forecasts how many bikes will be
        rented in the hour, and shows the demand
        for the whole day.
    </div>

</div>
""", unsafe_allow_html=True)


# --------------------------------
# INPUT FORM
# --------------------------------

with st.container(border=True):

    # DATE AND TIME
    st.markdown(
        '<div class="section-heading">DATE & TIME</div>',
        unsafe_allow_html=True
    )

    date_col, hour_col = st.columns(2)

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

    st.markdown("---")

    # CONDITIONS
    st.markdown(
        '<div class="section-heading">CONDITIONS</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        season = st.selectbox(
            "SEASON",
            ["springer", "summer", "fall", "winter"]
        )

    with col2:
        weather = st.selectbox(
            "WEATHER",
            ["Clear", "Mist", "Light Snow", "Heavy Rain"]
        )

    with col3:
        holiday = st.selectbox(
            "HOLIDAY",
            ["No", "Yes"]
        )

    workingday = st.selectbox(
        "WORKING DAY",
        ["Working Day", "No work"]
    )

    st.markdown("---")

    # CLIMATE
    st.markdown(
        '<div class="section-heading">CLIMATE</div>',
        unsafe_allow_html=True
    )

    climate_col1, climate_col2, climate_col3 = st.columns(3)

    with climate_col1:
        temp = st.slider(
            "TEMPERATURE (°C)",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.01
        )

    with climate_col2:
        hum = st.slider(
            "HUMIDITY (%)",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.01
        )

    with climate_col3:
        windspeed = st.slider(
            "WIND SPEED",
            min_value=0.0,
            max_value=1.0,
            value=0.2,
            step=0.01
        )

    st.markdown("---")

    # --------------------------------
    # PREDICTION
    # --------------------------------

    predict_button = st.button(
        "PREDICT BIKE RENTALS",
        use_container_width=True
    )

    if predict_button:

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

        # Prediction
        prediction = model.predict(input_df)

        predicted_count = max(
            0,
            round(float(prediction[0]))
        )

        st.success(
            f"Predicted Bike Rentals: {predicted_count}"
        )
