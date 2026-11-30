# 🚲 Bike Sharing Rental Demand Prediction Using Machine Learning

### An End-to-End Machine Learning Project for Predicting Hourly Bike Rental Demand Using Regression Algorithms and an Interactive Streamlit Application.

<p align="center">
  <a href="https://bike-rental-sharing-project-lokii.streamlit.app/">
    🚀 <strong>Live Application – Try It Here</strong>
  </a>
</p>

---

## 1. 📌 Project Overview

Bike-sharing systems have become an important transportation solution in urban cities. However, predicting the demand for rental bikes is challenging because demand changes based on several factors, including weather conditions, temperature, season, holidays, working days and time.

If bike-sharing companies cannot predict demand accurately, customers may experience bike shortages and longer waiting times. On the other hand, maintaining excess bikes can increase operational costs.

This project, **Bike Sharing Rental Demand Prediction Using Machine Learning**, focuses on analyzing historical bike rental data and predicting the number of bikes rented based on different environmental and time-related factors.

The project implements multiple regression algorithms and uses a tuned Random Forest Regressor as the final prediction model.

An interactive web application is developed using Python and Streamlit, allowing users to enter date, time and weather conditions to obtain bike rental demand predictions.

**Live Application:**

https://bike-rental-sharing-project-lokii.streamlit.app/

---

## 2. 🎯 Business Problem

Bike-sharing companies often face difficulties maintaining the right number of rental bikes at different locations and times.

Bike rental demand depends on several factors, such as:

- Temperature
- Feeling temperature
- Humidity
- Windspeed
- Season
- Weather conditions
- Holiday status
- Working days
- Month
- Hour
- Weekday

Without proper demand forecasting, companies may face:

- Bike shortages during peak hours.
- Excess availability during low-demand periods.
- Increased operational and maintenance costs.
- Customer dissatisfaction.
- Inefficient bike distribution.

Therefore, this project uses machine learning techniques to predict hourly bike rental demand and support better operational planning.

---

## 3. 🎯 Project Objectives

The major objectives of this project are:

1. Perform Exploratory Data Analysis (EDA) to understand bike rental patterns.
2. Identify missing values, duplicate records and outliers.
3. Perform data cleaning and preprocessing.
4. Analyze relationships between weather conditions and bike rental demand.
5. Perform feature engineering and categorical encoding.
6. Apply chronological train-test splitting to preserve the time sequence.
7. Develop and compare multiple regression algorithms.
8. Perform hyperparameter tuning to improve model performance.
9. Evaluate models using regression evaluation metrics.
10. Develop an interactive Streamlit application for bike rental demand prediction.
11. Deploy the application using Streamlit Community Cloud.
12. Containerize the application using Docker.

---

## 4. 📂 Dataset Description

The project uses an hourly bike-sharing dataset containing **17,379 records and 16 columns** before preprocessing and feature selection.

The dataset contains information about bike rental demand, weather conditions, time and customer rental categories.

### Dataset Features

| Feature | Description |
|---|---|
| date | Date of bike rental |
| season | Season of the year |
| year | Year of observation |
| month | Month of observation |
| hour | Hour of the day |
| holiday | Indicates whether the day is a holiday |
| weekday | Day of the week |
| workingday | Indicates whether the day is a working day |
| weathersit | Weather situation |
| temp | Normalized temperature |
| atemp | Normalized feeling temperature |
| humidity | Normalized humidity |
| windspeed | Normalized wind speed |
| casual | Number of casual users |
| registered | Number of registered users |
| count | Total number of bike rentals |

### Target Variable

The target variable is:

`count`

It represents the total number of bikes rented during a particular hour.

**Important:** The `casual` and `registered` columns are excluded from the final model input features because the target variable `count` represents their combined rental count.

---

## 5. 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine learning algorithms and preprocessing |
| Statsmodels | Time series decomposition |
| Streamlit | Interactive web application |
| Joblib | Saving and loading trained models |
| Git | Version control |
| GitHub | Source code management |
| Docker | Application containerization |

---

## 6. 🔍 Exploratory Data Analysis (EDA)

Exploratory Data Analysis is performed to understand the dataset, identify patterns and examine relationships between different features.

### EDA Activities

- Understanding dataset dimensions and data types.
- Checking missing values.
- Identifying duplicate records.
- Analyzing numerical and categorical features.
- Detecting outliers using boxplots.
- Studying feature distributions.
- Analyzing correlations using heatmaps.
- Visualizing bike rental patterns.

### Data Visualization Techniques

The following visualizations are performed:

- Temperature vs Total Bike Rentals.
- Windspeed vs Total Bike Rentals.
- Temperature vs Casual and Registered Users.
- Hourly rental trends.
- Working-day and non-working-day comparisons.
- Time series trend and seasonal decomposition.
- Correlation heatmap.

### Important EDA Observation

The correlation analysis showed approximately **99% correlation between temperature and feeling temperature (`atemp`)**.

Therefore, `atemp` was removed to reduce redundant information in the feature set.

---

## 7. ⚙️ Data Preprocessing and Feature Engineering

Data preprocessing is performed to prepare the dataset for machine learning algorithms.

### 7.1 Handling Missing Values

Missing values are identified and handled using suitable imputation techniques.

| Data Type | Imputation Technique |
|---|---|
| Numerical columns without outliers | Mean |
| Numerical columns with outliers | Median |
| Categorical columns | Mode |

For numerical columns with outliers, median imputation is applied to reduce the influence of extreme values.

### 7.2 Outlier Handling

Outliers are identified using the Interquartile Range (IQR) method.

The IQR method uses:

- First Quartile (Q1)
- Third Quartile (Q3)
- Interquartile Range (IQR)

The lower and upper bounds are calculated using:

`Lower Bound = Q1 - 1.5 × IQR`

`Upper Bound = Q3 + 1.5 × IQR`

Values outside the calculated bounds are capped using the corresponding boundary values for the selected numerical features.

### 7.3 Feature Selection

The following columns are removed from the model input:

- `date` – Used for chronological ordering and extracting date-related information.
- `atemp` – Removed because of its high correlation with temperature.
- `casual` – Excluded to avoid target leakage.
- `registered` – Excluded to avoid target leakage.

The target variable is `count`.

### 7.4 Chronological Train-Test Split

Since the dataset contains time-dependent observations, a chronological splitting approach is used instead of random splitting.

| Dataset | Records |
|---|---:|
| Training Data | 13,903 |
| Testing Data | 3,476 |
| Total | 17,379 |

The dataset is split using:

- Training: 80%
- Testing: 20%
- Shuffle: False

This approach preserves the chronological order of observations and helps evaluate the model on future-period data.

### 7.5 One-Hot Encoding

One-Hot Encoding is applied to categorical features because these features do not have an inherent numerical order.

Categorical features:

- Season
- Holiday
- Working Day
- Weather Situation

The encoded features are combined with the numerical features to create the final model input.

### 7.6 Feature Scaling

MinMaxScaler is used to scale numerical features.

The scaling process transforms numerical values into a normalized range.

The scaler is fitted using training data and then applied to testing data to avoid data leakage.

The `year` feature is excluded from scaling.

---

## 8. 🤖 Machine Learning Algorithms

Multiple regression algorithms are implemented and evaluated to identify the most suitable model for bike rental demand prediction.

### 8.1 Multiple Linear Regression

Multiple Linear Regression is a supervised learning algorithm used to model the relationship between multiple independent variables and a continuous target variable.

It is implemented as an initial regression model for comparison.

### 8.2 Decision Tree Regressor

Decision Tree Regressor predicts continuous values using a tree-like structure of decision rules.

It captures nonlinear relationships between input features and bike rental demand.

Hyperparameter tuning is also performed to improve its performance.

### 8.3 Random Forest Regressor

Random Forest is an ensemble learning algorithm that combines multiple decision trees to generate predictions.

It reduces the limitations of an individual decision tree and can capture complex nonlinear relationships.

In this project, Random Forest is selected as the final prediction algorithm after hyperparameter tuning and model evaluation.

### 8.4 Support Vector Regressor (SVR)

Support Vector Regression is used to predict continuous target values by identifying a suitable regression function within an acceptable error margin.

It is implemented as an additional regression model for performance comparison.

### 8.5 Bagging Regressor

Bagging (Bootstrap Aggregating) is an ensemble learning technique that combines predictions from multiple estimators.

In this project, a Bagging Regressor with Support Vector Regression as its base estimator is implemented for comparison.

---

## 9. 🎯 Hyperparameter Tuning

Hyperparameter tuning is performed to identify the best configuration for the Random Forest Regressor.

GridSearchCV is used with TimeSeriesSplit cross-validation.

### Random Forest Hyperparameter Grid

| Parameter | Values Tested |
|---|---|
| n_estimators | 100, 200 |
| max_depth | 10, 20, None |
| min_samples_split | 2, 5 |
| min_samples_leaf | 1, 2 |
| max_features | 1.0, sqrt |

### Time Series Cross-Validation

`TimeSeriesSplit(n_splits=5)` is used to preserve the temporal order during cross-validation.

A total of 48 parameter combinations are evaluated across five validation splits.

### Best Random Forest Parameters

| Parameter | Best Value |
|---|---|
| n_estimators | 100 |
| max_depth | 20 |
| max_features | 1.0 |
| min_samples_split | 2 |
| min_samples_leaf | 1 |
| random_state | 70 |

**Best Cross-Validation R² Score: 0.7422**

---

## 10. 📈 Model Evaluation Metrics

Regression models are evaluated using the following metrics:

| Metric | Description |
|---|---|
| MAE | Mean Absolute Error measures the average absolute prediction error. |
| MSE | Mean Squared Error measures the average squared prediction error. |
| RMSE | Root Mean Squared Error represents the square root of MSE. |
| R² Score | Measures how well the model explains variations in the target variable. |

### Final Tuned Random Forest Performance

The following are the evaluation results recorded in the notebook.

| Metric | Training Score | Testing Score |
|---|---:|---:|
| MAE | 9.2640 | 47.4508 |
| MSE | 234.3114 | 5,353.8520 |
| RMSE | 15.3072 | 73.1700 |
| R² Score | 0.9916 | **0.8899** |

<badge>Testing R²: 88.99%</badge>

### Model Performance Interpretation

- The model achieved an R² score of approximately 88.99% on the testing dataset.
- The testing MAE is approximately 47.45 bikes.
- The testing RMSE is approximately 73.17 bikes.
- The model demonstrates a strong ability to capture bike rental demand patterns in the held-out chronological test data.

**Note:** The R² score is a measure of explained variance, not classification accuracy.

---

## 11. 📁 Project Structure

The repository follows an organized structure to manage the application, trained models, dependencies and documentation.

```text
Bike-Rental-Sharing-Project/
│
├── App/
│   └── app.py
│
├── Models/
│   ├── Bike_Rental_sharing_project_best_rf_model.pkl
│   ├── Bike_Sharing_Scaled_Features.pkl
│   └── Bike_Rental_project_scaler.pkl
│
├── requirements.txt
├── Dockerfile
└── README.md
```

### Folder and File Description

| Folder/File | Description |
|---|---|
| `App/` | Contains the Streamlit application. |
| `App/app.py` | Main application file for bike rental demand prediction. |
| `Models/` | Stores the trained model and preprocessing artifacts. |
| `Bike_Rental_sharing_project_best_rf_model.pkl` | Saved tuned Random Forest Regressor. |
| `Bike_Sharing_Scaled_Features.pkl` | Stores the feature names used for scaling. |
| `Bike_Rental_project_scaler.pkl` | Stores the fitted MinMaxScaler. |
| `requirements.txt` | Contains required Python libraries. |
| `Dockerfile` | Contains instructions to build the Docker image. |
| `README.md` | Project documentation. |

---

## 12. 🖥️ Streamlit Application Features

The project includes an interactive web application developed using Streamlit.

Users can enter different date, time and weather conditions to obtain hourly bike rental demand predictions.

### 12.1 Date and Time Selection

Users can select:

- Date
- Hour of the day

The application automatically extracts year, month and weekday information.

### 12.2 Weather and Working Conditions

Users can select:

- Season
- Weather situation
- Holiday status
- Working-day status

### 12.3 Climate Conditions

Users can enter:

- Temperature
- Humidity
- Windspeed

### 12.4 Bike Rental Prediction

After entering the required details, users can click the **Predict Bike Rentals** button.

The application:

1. Collects the user inputs.
2. Creates the input DataFrame.
3. Applies the required categorical encoding.
4. Applies the saved MinMaxScaler to the relevant features.
5. Passes the processed data to the trained Random Forest model.
6. Displays the predicted number of bike rentals.

### Live Application

🚀 [Click Here to Try the Bike Rental Demand Prediction Application](https://bike-rental-sharing-project-lokii.streamlit.app/)

---

## 13. 🚀 Installation and Execution

Follow these steps to run the project locally.

### Step 1: Clone the Repository

```bash
git clone https://github.com/Lokeshvallapu18/Bike-Rental-Sharing-Project.git
```

### Step 2: Navigate to the Project Directory

```bash
cd Bike-Rental-Sharing-Project
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment on Windows:

```bash
venv\Scripts\activate
```

### Step 4: Install Required Libraries

```bash
pip install -r requirements.txt
```

### Step 5: Run the Streamlit Application

```bash
streamlit run App/app.py
```

### Step 6: Access the Application

Open the following address in your browser:

```text
http://localhost:8501
```

---

## 14. 🐳 Docker Deployment

Docker is used to containerize the Streamlit application along with its required dependencies.

### Step 1: Build the Docker Image

Run the following command from the main project directory:

```bash
docker build -t bike-sharing-app .
```

### Step 2: Run the Docker Container

```bash
docker run -d -p 8201:8201 --name bike-sharing-container bike-sharing-app
```

### Step 3: Access the Application

Open the following address in your browser:

```text
http://localhost:8201
```

---

## 15. ☁️ Streamlit Cloud Deployment

The application is deployed using Streamlit Community Cloud, making it accessible through a web browser.

### Deployment Configuration

| Configuration | Value |
|---|---|
| Platform | Streamlit Community Cloud |
| Repository | Bike-Rental-Sharing-Project |
| Branch | main |
| Main File Path | App/app.py |
| Application Framework | Streamlit |

### Live Application

🚀 [Bike Rental Demand Prediction – Open Live Application](https://bike-rental-sharing-project-lokii.streamlit.app/)

---

## 16. 💡 Project Outcomes

This project demonstrates how machine learning can support bike-sharing businesses through demand forecasting.

### Key Benefits

- **Demand Forecasting:** Predict hourly bike rental demand using historical patterns and weather conditions.
- **Operational Planning:** Help businesses plan bike availability based on expected demand.
- **Resource Optimization:** Support better allocation of rental bikes.
- **Customer Satisfaction:** Help reduce bike shortages during high-demand periods.
- **Data-Driven Decisions:** Use machine learning predictions to support operational decisions.

### Final Outcome

A complete machine learning workflow was developed, starting from data analysis and preprocessing to model comparison, hyperparameter tuning, evaluation and deployment through an interactive Streamlit application.

---

## 17. 🔮 Future Enhancements

Potential future improvements include:

- Adding location-based bike rental demand prediction.
- Incorporating real-time weather information.
- Developing daily and weekly demand forecasting.
- Comparing additional advanced ensemble algorithms.
- Adding interactive historical demand visualizations.
- Implementing automated model retraining.
- Improving prediction monitoring and model performance tracking.

---

## 18. 👨‍💻 Developed By

**Lokesh Vallapu**

- GitHub: [Lokeshvallapu18](https://github.com/Lokeshvallapu18)
- Project: [Bike Rental Sharing Demand Prediction](https://github.com/Lokeshvallapu18/Bike-Rental-Sharing-Project)
- Live Application: [Streamlit App](https://bike-rental-sharing-project-lokii.streamlit.app/)

---

⭐ If you find this project useful, feel free to explore the repository and give it a star!
