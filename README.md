# Energy Saver AI

## Project
AI-Based Electricity Consumption Prediction and Energy-Saving Recommendation System.

## Important note
The included `electricity_raw.csv` is a **synthetic dataset created for demonstration/training** because no internship dataset was provided. If EDUEXPOSE requires a specific official dataset, replace it with the provided dataset before final submission.

## Run
```bash
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

## Workflow
1. Data cleaning
2. Feature engineering
3. Exploratory analysis
4. Random Forest regression
5. Model evaluation using MAE, RMSE and R²
6. Energy-saving recommendation engine
7. Streamlit frontend
