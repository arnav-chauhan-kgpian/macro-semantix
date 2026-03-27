from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import mlflow.pytorch
import torch
import numpy as np
from src.features.feature_engineering import ...  # Might need adjustments
from transformers import AutoTokenizer

app = FastAPI(title="Financial NLP Model API", description="Serves models trained with MLflow")

class PredictionRequest(BaseModel):
    aggregated_text: str
    target_return: float
    regime: str
    model_type: str

@app.post("/predict")
def predict(request: PredictionRequest):
    try:
        # 1. Load best model from MLflow via regime / model_type
        # mlflow model registry or local filesystem fallback depending on setup
        model_uri = f"models:/{request.regime}_{request.model_type}/latest"
        model = mlflow.pytorch.load_model(model_uri)
        model.eval()

        # 2. Extract features
        # Note: in real deployment, vectorizers/tokenizers are also loaded via MLflow or artifacts
        # Here we mock retrieving the tokenizer for illustration
        
        # 3. Model prediction
        # prediction = model(features)
        
        return {"prediction": 0.0, "status": "success"} # Placeholder logic
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
