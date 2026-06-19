from fastapi import FastAPI
import joblib
import pandas as pd
from src.preprocess import preprocess_uber_data

# Create the app
app = FastAPI()

# Load the model once when the app starts
model = joblib.load("model.pkl")

@app.post("/predict")
def predict_cancellation(data: dict):
    # 1. Convert the incoming JSON (dictionary) into a DataFrame
    df = pd.DataFrame([data])
    
    # 2. Use your cleaning logic from src/preprocess.py
    df_cleaned = preprocess_uber_data(df)
    
    # 3. Get the prediction probability
    # model.predict_proba returns [prob_0, prob_1]. We want prob_1.
    prediction = model.predict_proba(df_cleaned)[0][1]
    
    # 4. Return the result
    return {"cancellation_risk": float(prediction)}