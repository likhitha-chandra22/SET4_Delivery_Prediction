
from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import pickle

app = FastAPI(title="E-Commerce Delivery Prediction API")

# Load trained model
with open("models/models/best_model.pkl", "rb") as file:
    model = pickle.load(file)

class DeliveryInput(BaseModel):
    delivery_distance_km: float
    items_in_order: int
    warehouse_region: str
    weather_condition: str
    shipping_priority: str
    dispatch_hour: int

@app.get("/")
def home():
    return {"message": "Delivery Prediction API is running!"}

@app.post("/predict")
def predict(data: DeliveryInput):
    input_data = pd.DataFrame([data.model_dump()])
    prediction = model.predict(input_data)[0]

    return {
        "predicted_delivery_status": str(prediction)
    }
