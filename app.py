from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
import pickle

# Load model
with open("diabetes_model.pkl", "rb") as f:
    model, scaler = pickle.load(f)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent

# Input format
class DiabetesInput(BaseModel):
    pregnancies: float
    glucose: float
    blood_pressure: float
    skin_thickness: float
    insulin: float
    bmi: float
    diabetes_pedigree: float
    age: float


@app.get("/")
def read_index():
    return FileResponse(BASE_DIR / "index.html")

@app.post("/predict")
def predict(data: DiabetesInput):
    features = [[
        data.pregnancies,
        data.glucose,
        data.blood_pressure,
        data.skin_thickness,
        data.insulin,
        data.bmi,
        data.diabetes_pedigree,
        data.age
    ]]

    scaled = scaler.transform(features)
    prediction = model.predict(scaled)[0]

    return {
        "prediction": "Diabetic" if prediction == 1 else "Not Diabetic"
    }