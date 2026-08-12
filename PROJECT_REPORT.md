# Energy Saver AI — Project Report

## 1. Title
AI-Based Electricity Consumption Prediction and Energy-Saving Recommendation System

## 2. Abstract
This project develops a machine-learning-based application for analysing electricity consumption and providing practical energy-saving suggestions. The system performs data cleaning, feature engineering, exploratory analysis and supervised learning. A Random Forest regression model predicts electricity consumption from appliance, electrical and time-related features. A Streamlit dashboard presents consumption trends, appliance-level usage, estimated cost and AI-assisted recommendations.

## 3. Objectives
- Clean and prepare electricity consumption data.
- Analyse electricity usage patterns.
- Engineer useful time and electrical features.
- Build a machine learning model to predict energy consumption.
- Evaluate the model using MAE, RMSE and R².
- Generate understandable energy-saving recommendations.
- Develop a simple interactive frontend.

## 4. Technologies
Python, Pandas, NumPy, Scikit-learn, Joblib and Streamlit.

## 5. Data Cleaning
Duplicate rows are removed. Numeric fields are converted safely. Invalid voltage, power-factor, usage-hour and energy values are handled. Missing numeric values are replaced using median imputation. Timestamp values are converted to datetime.

## 6. Feature Engineering
The system derives hour, day of week, month and peak-hour indicators from the timestamp. These features help the model learn time-related consumption patterns.

## 7. Machine Learning
Random Forest Regression is used because it can model nonlinear relationships between appliance, electrical, environmental and time features without requiring a linear relationship.

## 8. Evaluation
The model is evaluated with:
- MAE — Mean Absolute Error
- RMSE — Root Mean Squared Error
- R² — coefficient of determination

Run `python train_model.py` to generate the exact scores for this dataset.

## 9. Energy-Saving Suggestions
The application identifies high-consuming appliances, peak-hour consumption and temperature-related AC usage. It then provides recommendations such as reducing unnecessary appliance runtime, shifting flexible usage away from peak periods and maintaining efficient appliance operation.

## 10. Frontend
The Streamlit dashboard displays KPI cards, consumption trends, appliance-level consumption, recommendations and an interactive prediction form.

## 11. Conclusion
The project demonstrates how data cleaning, feature engineering, machine learning and a simple frontend can be combined into an AI-assisted electricity management application. The system can be extended with smart-meter data, real tariff data, weather data and more advanced forecasting models.

## 12. Dataset Disclosure
Because no dataset was supplied for this build, the included dataset is synthetic and intended for demonstration. Replace it with the internship dataset if one is provided.
