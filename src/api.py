from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
from pathlib import Path
from datetime import datetime
import csv


# ==========================================
# 1. CREATE FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="E-Commerce Purchase Prediction API",
    description="API for predicting online shopping purchase likelihood",
    version="1.0.0"
)
# ==========================================
# CORS CONFIGURATION
# ==========================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==========================================
# 2. LOAD PACKAGED ML MODEL
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "ecommerce_purchase_model.joblib"
LOG_PATH = BASE_DIR / "data" / "prediction_logs.csv"

model = joblib.load(MODEL_PATH)


# ==========================================
# 3. CREATE LOG DIRECTORY
# ==========================================

LOG_PATH.parent.mkdir(parents=True, exist_ok=True)


# ==========================================
# 4. DEFINE INPUT DATA
# ==========================================

class PredictionInput(BaseModel):

    Administrative: int
    Administrative_Duration: float

    Informational: int
    Informational_Duration: float

    ProductRelated: int
    ProductRelated_Duration: float

    BounceRates: float
    ExitRates: float
    PageValues: float
    SpecialDay: float

    Month: str

    OperatingSystems: int
    Browser: int
    Region: int
    TrafficType: int

    VisitorType: str
    Weekend: bool

    # Actual outcome of the session
    actual_revenue: bool


# ==========================================
# 5. HOME ENDPOINT
# ==========================================

@app.get("/")
def home():

    return {
        "message": "E-Commerce Purchase Prediction API",
        "status": "running",
        "model": "Tuned Random Forest",
        "version": "1.0"
    }


# ==========================================
# 6. PREDICTION ENDPOINT
# ==========================================

@app.post("/predict")
def predict(data: PredictionInput):

    # Convert input into DataFrame
    input_data = pd.DataFrame([
        {
            "Administrative": data.Administrative,
            "Administrative_Duration": data.Administrative_Duration,
            "Informational": data.Informational,
            "Informational_Duration": data.Informational_Duration,
            "ProductRelated": data.ProductRelated,
            "ProductRelated_Duration": data.ProductRelated_Duration,
            "BounceRates": data.BounceRates,
            "ExitRates": data.ExitRates,
            "PageValues": data.PageValues,
            "SpecialDay": data.SpecialDay,
            "Month": data.Month,
            "OperatingSystems": data.OperatingSystems,
            "Browser": data.Browser,
            "Region": data.Region,
            "TrafficType": data.TrafficType,
            "VisitorType": data.VisitorType,
            "Weekend": data.Weekend
        }
    ])

    # ======================================
    # MAKE PREDICTION
    # ======================================

    prediction = model.predict(input_data)[0]

    # Get purchase probability
    purchase_probability = model.predict_proba(
        input_data
    )[0, 1]

    # Convert values
    prediction = bool(prediction)
    purchase_probability = float(purchase_probability)


    # ======================================
    # SAVE PREDICTION LOG
    # ======================================

    log_exists = LOG_PATH.exists()

    with open(LOG_PATH, "a", newline="") as file:

        writer = csv.writer(file)

        # Create header if file doesn't exist
        if not log_exists:

            writer.writerow([
                "timestamp",
                "model_version",
                "prediction",
                "purchase_probability",
                "actual_revenue"
            ])

        # Save prediction record
        writer.writerow([
            datetime.now().isoformat(),
            "1.0",
            prediction,
            round(purchase_probability, 4),
            data.actual_revenue
        ])


    # ======================================
    # RETURN RESULT
    # ======================================

    return {
        "prediction": prediction,
        "purchase_probability": round(
            purchase_probability,
            4
        )
    }