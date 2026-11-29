
import streamlit as st
import pandas as pd
import joblib

# --------------------------------
# Loading Saved Model and Files
# --------------------------------

model = joblib.load("Bike_Rental_sharing_project_best_rf_model.pkl")

features = joblib.load("Bike_Sharing_Features.pkl")

scaled_features = joblib.load("Bike_Sharing_Scaled_Features.pkl")

scaler = joblib.load("Bike_Rental_project_scaler.pkl")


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

    # Convert Input into DataFrame
    input_df = pd.DataFrame([input_data])

    # Arrange Features in Training Order
    input_df = input_df[features]

    # Apply Saved MinMaxScaler
    input_df[scaled_features] = scaler.transform(
        input_df[scaled_features]
    )

    # Model Prediction
    prediction = model.predict(input_df)

    st.success(
        f"Predicted Bike Rentals: {round(prediction[0])}"
    )
