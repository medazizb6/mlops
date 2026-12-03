from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd

MODEL_PATH = "models/model.joblib"

app = FastAPI(title="API Prédiction Churn")

try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    raise RuntimeError(f"Impossible de charger le modèle ({MODEL_PATH}) : {e}")


class ClientFeatures(BaseModel):
    CreditScore: int
    Geography: str
    Gender: str
    Age: int
    Tenure: int
    Balance: float
    NumOfProducts: int
    HasCrCard: int
    IsActiveMember: int
    EstimatedSalary: float


@app.post("/predict")
def predict(features: ClientFeatures):
    try:
        X = pd.DataFrame([features.model_dump()])
        prediction = model.predict(X)
        valeur = int(prediction[0])
        message = "quitte la banque" if valeur == 1 else "reste chez la banque"
        return {"prediction": valeur, "message": message}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur de prédiction : {e}")