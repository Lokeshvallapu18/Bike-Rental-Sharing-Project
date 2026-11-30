# 🚲 Bike Sharing Rental Demand Prediction

<p align="center">
  <strong>An End-to-End Machine Learning Project for Hourly Bike Rental Demand Forecasting</strong>
</p>

<p align="center">
  <a href="https://bike-rental-sharing-project-lokii.streamlit.app/">
    🚀 <strong>LIVE DEMO – TRY THE APPLICATION</strong>
  </a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-blue?logo=python" />
  <img src="https://img.shields.io/badge/Machine%20Learning-Regression-orange" />
  <img src="https://img.shields.io/badge/Framework-Streamlit-FF4B4B?logo=streamlit" />
  <img src="https://img.shields.io/badge/Deployment-Streamlit%20Cloud-brightgreen" />
  <img src="https://img.shields.io/badge/Docker-Enabled-2496ED?logo=docker" />
</p>

---

## 📌 1. Project Overview

Bike-sharing systems are widely used in urban transportation. However, rental demand changes depending on weather conditions, temperature, season, holidays and time.

This project focuses on analyzing historical bike-sharing data and predicting the number of bikes rented per hour using Machine Learning algorithms.

Multiple regression algorithms are implemented and compared. A **Tuned Random Forest Regressor** is selected as the final prediction model.

An interactive Streamlit application allows users to enter date, time and weather conditions and receive bike rental demand predictions.

## 🎯 2. Project Objectives

- Perform Exploratory Data Analysis (EDA).
- Handle missing values and outliers.
- Perform feature engineering and categorical encoding.
- Analyze the relationship between weather conditions and bike rental demand.
- Implement and compare multiple regression algorithms.
- Perform hyperparameter tuning using GridSearchCV.
- Evaluate model performance using regression metrics.
- Develop and deploy an interactive Streamlit application.

## 📂 3. Dataset Description

The project uses an hourly bike-sharing dataset containing **17,379 records and 16 columns** after removing the record index.

**Dataset source:** [UCI Machine Learning Repository – Bike Sharing Dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset)

### Important Features

| Feature | Description |
|---|---|
| Date | Date of observation |
| Season | Season of the year |
| Year | Year of observation |
| Month | Month |
| Hour | Hour of the day |
| Holiday | Holiday status |
| Weekday | Day of the week |
| Working Day | Working-day status |
| Weather Situation | Weather conditions |
| Temperature | Normalized temperature |
| Humidity | Normalized humidity |
| Windspeed | Normalized wind speed |
| Count | Total number of bike rentals |

**Target Variable:** `count` – Total number of bikes rented per hour.

## ⚙️ 4. Data Preprocessing

The following preprocessing techniques are implemented:

- Missing-value imputation using Mean, Median and Mode.
- Outlier detection and capping using the IQR method.
- Feature selection and removal of highly correlated features.
- Chronological train-test splitting (80:20, without shuffling).
- One-Hot Encoding for categorical variables.
- MinMaxScaler for numerical feature scaling.

**Train-Test Distribution**

| Dataset | Records |
|---|---:|
| Training | 13,903 |
| Testing | 3,476 |
| Total | 17,379 |

## 🤖 5. Machine Learning Algorithms

The following regression algorithms are implemented:

1. Multiple Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor
4. Support Vector Regressor (SVR)
5. Bagging Regressor

### Hyperparameter Tuning

GridSearchCV with `TimeSeriesSplit (5 folds)` is used to optimize the Random Forest Regressor.

**Best Parameters:**

| Parameter | Value |
|---|---|
| n_estimators | 100 |
| max_depth | 20 |
| max_features | 1.0 |
| min_samples_split | 2 |
| min_samples_leaf | 1 |

**Best Cross-Validation R² Score:** 0.7422

## 📈 6. Model Evaluation and Comparison

Models are evaluated using:

- MAE – Mean Absolute Error
- MSE – Mean Squared Error
- RMSE – Root Mean Squared Error
- R² Score – Coefficient of Determination

### Testing Performance Comparison

| Algorithm | Testing R² Score |
|---|---:|
| Multiple Linear Regression | 0.3111 |
| Decision Tree Regressor | 0.8116 |
| Initial Random Forest | 0.5863 |
| Tuned Decision Tree | 0.7214 |
| **Tuned Random Forest** | **0.8899** |
| Support Vector Regressor | -0.2896 |
| Bagging Regressor | -0.2858 |

### Final Tuned Random Forest Results

| Metric | Training | Testing |
|---|---:|---:|
| MAE | 9.2640 | 47.4508 |
| MSE | 234.3114 | 5,353.8520 |
| RMSE | 15.3072 | 73.1700 |
| R² Score | 0.9916 | **0.8899** |

**Final Testing R² Score: 88.99%**

The tuned Random Forest Regressor achieved the best testing R² score among the evaluated models.

## 🖥️ 7. Streamlit Application

The application provides an interactive interface for predicting hourly bike rental demand.

**Application Features:**

- Date selection
- Hour selection
- Season selection
- Weather condition selection
- Holiday and working-day selection
- Temperature, humidity and windspeed inputs
- Instant bike rental demand prediction

### Application Workflow

1. Enter date, time and weather information.
2. The application prepares the input features.
3. Categorical features are encoded.
4. The saved MinMaxScaler transforms the required features.
5. The trained Random Forest model generates the prediction.
6. The predicted bike rental count is displayed.

<p align="center">
  <a href="https://bike-rental-sharing-project-lokii.streamlit.app/">
    🚀 <strong>Click Here to Try the Live Application</strong>
  </a>
</p>

## 📁 8. Project Structure

```text
Bike-Rental-Sharing-Project/
│
├── App/
│   └── app.py
│
├── Bike_Rental_Notebook/
│   └── Bike Sharing Rental Final Project.ipynb
│
├── Dataset/
│   └── Dataset (2) (1).csv
│
├── Models/
│   ├── Bike_Rental_project_scaler.pkl
│   ├── Bike_Rental_sharing_project_best_rf_model.pkl
│   ├── bike_sharing_features.pkl
│   └── Bike_Sharing_Scaled_Features.pkl
│
├── .gitattributes
├── .gitignore
├── Dockerfile
└── requirements.txt
```

### Folder and File Description

| Folder/File | Description |
|---|---|
| `App/` | Contains the Streamlit application. |
| `Bike_Rental_Notebook/` | Contains the Jupyter Notebook for EDA, preprocessing and model development. |
| `Dataset/` | Stores the original bike-sharing dataset. |
| `Models/` | Contains the trained Random Forest model and preprocessing artifacts. |
| `app.py` | Main application file for bike rental predictions. |
| `Dockerfile` | Instructions for building the Docker image. |
| `requirements.txt` | Contains the required Python dependencies. |
| `.gitignore` | Specifies files excluded from Git tracking. |
| `.gitattributes` | Contains Git attributes and Git LFS configuration. |
| `README.md` | Project documentation.

--------
## 🚀 9. Installation and Execution

### Clone the Repository

```bash
git clone https://github.com/Lokeshvallapu18/Bike-Rental-Sharing-Project.git
```

### Navigate to the Project Directory

```bash
cd Bike-Rental-Sharing-Project
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run the Streamlit Application

```bash
streamlit run App/app.py
```

Open the application at:

```text
http://localhost:8501
```

### 🐳 Docker Deployment

**Build Docker Image**

```bash
docker build -t bike-sharing-app .
```

**Run Docker Container**

```bash
docker run -d -p 8201:8201 --name bike-sharing-container bike-sharing-app
```

Open:

```text
http://localhost:8201
```

## ☁️ 10. Live Deployment

The application is deployed using **Streamlit Community Cloud**.

<blockquote>
  🚀 **Live Project:** 

  https://bike-rental-sharing-project-lokii.streamlit.app/
</blockquote>

**Deployment Configuration**

| Configuration | Value |
|---|---|
| Platform | Streamlit Community Cloud |
| Repository | Bike-Rental-Sharing-Project |
| Branch | main |
| Main File | App/app.py |

## 👨‍💻 11. Developed By

**Batch-3**

- GitHub: [Lokeshvallapu18](https://github.com/Lokeshvallapu18/Bike-Rental-Sharing-Project/tree/main)
- Repository: [Bike Rental Sharing Project](https://github.com/Lokeshvallapu18/Bike-Rental-Sharing-Project)
- Live Application: [Streamlit App](https://bike-rental-sharing-project-lokii.streamlit.app/)

---

⭐ If you find this project useful, feel free to explore the repository and give it a star!
