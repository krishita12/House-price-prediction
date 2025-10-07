# predict.py
# Example of loading a saved pipeline and making predictions
import joblib
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / 'outputs' / 'random_forest_pipeline.joblib'
model = joblib.load(MODEL_PATH)
sample = pd.DataFrame([{'size_sqft': 1200, 'num_rooms':3, 'location':'B', 'age_years':10}])
pred = model.predict(sample)[0]
print(f"Predicted price for sample: {pred:.2f}")