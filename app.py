from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

# Load ML Model
model = joblib.load("IAQ_Random_Forest_Full_Model.pkl")

app = FastAPI()

# Input Data Model
class SensorData(BaseModel):
    temperature: float
    humidity: float
    dust: float
    mq135: float
    motion: int

@app.get("/")
def home():
    return {
        "message": "Indoor Air Quality Prediction API is Running"
    }

@app.post("/predict")
def predict(data: SensorData):

    features = np.array([[
        data.temperature,
        data.humidity,
        data.dust,
        data.mq135,
        data.motion
    ]])

    prediction = model.predict(features)

    return {
        "prediction": int(prediction[0])
    }