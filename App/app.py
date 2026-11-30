
import streamlit as st
import pandas as pd
import joblib
import os

# --------------------------------
# Loading Saved Model and Files
# --------------------------------

# Get the main project directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Models folder path
MODEL_DIR = os.path.join(BASE_DIR, "Models")

# Load saved files
model = joblib.load(
    os.path.join(MODEL_DIR, "Bike_Rental_sharing_project_best_rf_model.pkl")
)

features = joblib.load(
    os.path.join(MODEL_DIR, "bike_sharing_features.pkl")
)

scaled_features = joblib.load(
    os.path.join(MODEL_DIR, "Bike_Sharing_Scaled_Features.pkl")
)

scaler = joblib.load(
    os.path.join(MODEL_DIR, "Bike_Rental_project_scaler.pkl")
)


# --------------------------------
# Streamlit Application
# --------------------------------

st.title("Bike Sharing Demand Prediction")

st.write("Predict the number of bikes rented based on weather and time.")

st.header("Enter Bike Rental Details")


# --------------------------------
# User Inputs
# --------------------------------

hr = st.slider("Select Hour", 0, 23, 12)

weekday = st.selectbox("Select Weekday", list(range(7)))

temp = st.slider("Temperature", 0.0, 1.0, 0.5)

hum = st.slider("Humidity", 0.0, 1.0, 0.5)

windspeed = st.slider("Wind Speed", 0.0, 1.0, 0.2)

season = st.selectbox(
    "Select Season",
    ["springer", "summer", "fall", "winter"]
)

year = st.selectbox("Select Year", [2011, 2012])

month = st.selectbox("Select Month", list(range(1, 13)))

holiday = st.selectbox("Is it a holiday?", ["No", "Yes"])

workingday = st.selectbox(
    "Is it a working day?",
    ["Working Day", "No work"]
)

weather = st.selectbox(
    "Select Weather",
    ["Clear", "Mist", "Light Snow", "Heavy Rain"]
)


# --------------------------------
# Prediction
# --------------------------------

if st.button("Predict Bike Rentals"):

    input_data = {}

    # Numerical Features
    input_data["year"] = year
    input_data["month"] = month
    input_data["hour"] = hr
    input_data["weekday"] = weekday
    input_data["temp"] = temp
    input_data["humidity"] = hum
    input_data["windspeed"] = windspeed

    # Season Encoding
    input_data["season_fall"] = 1 if season == "fall" else 0
    input_data["season_springer"] = 1 if season == "springer" else 0
    input_data["season_summer"] = 1 if season == "summer" else 0
    input_data["season_winter"] = 1 if season == "winter" else 0

    # Holiday Encoding
    input_data["holiday_No"] = 1 if holiday == "No" else 0
    input_data["holiday_Yes"] = 1 if holiday == "Yes" else 0

    # Working Day Encoding
    input_data["workingday_No work"] = 1 if workingday == "No work" else 0
    input_data["workingday_Working Day"] = 1 if workingday == "Working Day" else 0

    # Weather Encoding
    input_data["weathersit_Clear"] = 1 if weather == "Clear" else 0
    input_data["weathersit_Mist"] = 1 if weather == "Mist" else 0
    input_data["weathersit_Light Snow"] = 1 if weather == "Light Snow" else 0
    input_data["weathersit_Heavy Rain"] = 1 if weather == "Heavy Rain" else 0

    # Create DataFrame using the exact training feature columns
    input_df = pd.DataFrame(0.0, index=[0], columns=features, dtype=float)

    # Fill the user input values
    for col, value in input_data.items():
        if col in input_df.columns:
            input_df.loc[0, col] = value

    # Apply Saved MinMaxScaler
    input_df.loc[:, scaled_features] = scaler.transform(
        input_df.loc[:, scaled_features]
    )

    # Model Prediction
    prediction = model.predict(input_df)

    st.success(
        f"Predicted Bike Rentals: {round(prediction[0])}"
    )
