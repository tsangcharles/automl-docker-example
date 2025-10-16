from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pickle
import pandas as pd
import os
import h2o

app = FastAPI(
    title="Titanic Survival Prediction API",
    description="API for predicting Titanic passenger survival",
    version="1.0.0"
)

# Global variables to hold model and sex mapping
model = None
sex_mapping = None
h2o_initialized = False

class PassengerData(BaseModel):
    """Input data schema for prediction"""
    pclass: int = Field(..., ge=1, le=3, description="Passenger class (1, 2, or 3)")
    sex: str = Field(..., description="Sex (male or female)")
    age: float = Field(..., ge=0, le=100, description="Age in years")
    sibsp: int = Field(..., ge=0, description="Number of siblings/spouses aboard")
    parch: int = Field(..., ge=0, description="Number of parents/children aboard")
    fare: float = Field(..., ge=0, description="Passenger fare")
    
    class Config:
        json_schema_extra = {
            "example": {
                "pclass": 3,
                "sex": "male",
                "age": 22.0,
                "sibsp": 1,
                "parch": 0,
                "fare": 7.25
            }
        }

class PredictionResponse(BaseModel):
    """Response schema for prediction"""
    survived: int = Field(..., description="0 = Did not survive, 1 = Survived")
    probability: float = Field(..., description="Probability of survival")
    prediction_text: str = Field(..., description="Human-readable prediction")

@app.on_event("startup")
async def load_model():
    """Load the H2O model on startup"""
    global model, sex_mapping, h2o_initialized
    
    # Initialize H2O
    print("Initializing H2O...")
    h2o.init()
    h2o_initialized = True
    
    # Load model metadata
    metadata_path = '/app/models/model_metadata.pkl'
    if not os.path.exists(metadata_path):
        raise RuntimeError(f"Model metadata not found at {metadata_path}. Please train the model first.")
    
    with open(metadata_path, 'rb') as f:
        metadata = pickle.load(f)
    
    model_path = metadata['model_path']
    
    if not os.path.exists(model_path):
        raise RuntimeError(f"Model file not found at {model_path}. Please train the model first.")
    
    # Load H2O model
    print(f"Loading H2O model from {model_path}...")
    model = h2o.load_model(model_path)
    
    # Load sex mapping
    mapping_path = '/app/models/sex_mapping.pkl'
    if os.path.exists(mapping_path):
        with open(mapping_path, 'rb') as f:
            sex_mapping = pickle.load(f)
    
    print(f"Model loaded successfully! Algorithm: {metadata['algorithm']}")

@app.on_event("shutdown")
async def shutdown_h2o():
    """Shutdown H2O cluster on app shutdown"""
    global h2o_initialized
    if h2o_initialized:
        print("Shutting down H2O cluster...")
        h2o.cluster().shutdown()

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Titanic Survival Prediction API",
        "endpoints": {
            "POST /predict": "Make a prediction",
            "GET /health": "Check API health"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "h2o_initialized": h2o_initialized
    }

@app.post("/predict", response_model=PredictionResponse)
async def predict(passenger: PassengerData):
    """Predict survival for a passenger using H2O AutoML model"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Create a pandas dataframe with the input data
        input_data = pd.DataFrame([{
            'Pclass': passenger.pclass,
            'Sex': passenger.sex.lower(),
            'Age': passenger.age,
            'SibSp': passenger.sibsp,
            'Parch': passenger.parch,
            'Fare': passenger.fare
        }])
        
        # Convert to H2O frame
        h2o_input = h2o.H2OFrame(input_data)
        
        # Ensure Sex is treated as categorical
        h2o_input['Sex'] = h2o_input['Sex'].asfactor()
        
        # Make prediction
        predictions = model.predict(h2o_input)
        
        # Convert to pandas for easier handling
        pred_df = predictions.as_data_frame()
        
        # Extract prediction and probability
        prediction = int(pred_df['predict'][0])
        probability = float(pred_df['p1'][0])  # Probability of class 1 (survived)
        
        # Create human-readable response
        prediction_text = "Survived" if prediction == 1 else "Did not survive"
        
        return PredictionResponse(
            survived=prediction,
            probability=probability,
            prediction_text=prediction_text
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@app.post("/predict/batch")
async def predict_batch(passengers: list[PassengerData]):
    """Predict survival for multiple passengers"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    predictions = []
    for passenger in passengers:
        try:
            # Create a pandas dataframe with the input data
            input_data = pd.DataFrame([{
                'Pclass': passenger.pclass,
                'Sex': passenger.sex.lower(),
                'Age': passenger.age,
                'SibSp': passenger.sibsp,
                'Parch': passenger.parch,
                'Fare': passenger.fare
            }])
            
            # Convert to H2O frame
            h2o_input = h2o.H2OFrame(input_data)
            h2o_input['Sex'] = h2o_input['Sex'].asfactor()
            
            # Make prediction
            pred_results = model.predict(h2o_input)
            pred_df = pred_results.as_data_frame()
            
            prediction = int(pred_df['predict'][0])
            probability = float(pred_df['p1'][0])
            prediction_text = "Survived" if prediction == 1 else "Did not survive"
            
            predictions.append({
                "survived": prediction,
                "probability": probability,
                "prediction_text": prediction_text
            })
        except Exception as e:
            predictions.append({
                "error": str(e)
            })
    
    return {"predictions": predictions}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

