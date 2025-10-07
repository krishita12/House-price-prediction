# train.py
# Train regression models for house price prediction.
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import matplotlib.pyplot as plt
import os

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / 'data' / 'house_prices.csv'
OUTPUTS = ROOT / 'outputs'
OUTPUTS.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH)
X = df.drop(columns=['price'])
y = df['price']

numeric_features = ['size_sqft','num_rooms','age_years']
categorical_features = ['location']

numeric_transformer = Pipeline([('scaler', StandardScaler())])
categorical_transformer = Pipeline([('ohe', OneHotEncoder(handle_unknown='ignore'))])

preprocessor = ColumnTransformer([
    ('num', numeric_transformer, numeric_features),
    ('cat', categorical_transformer, categorical_features)
])

# Linear Regression pipeline
lr_pipeline = Pipeline([
    ('pre', preprocessor),
    ('lr', LinearRegression())
])

# Random Forest pipeline
rf_pipeline = Pipeline([
    ('pre', preprocessor),
    ('rf', RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))
])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Training Linear Regression...")
lr_pipeline.fit(X_train, y_train)
print("Training Random Forest...")
rf_pipeline.fit(X_train, y_train)

# Save models
joblib.dump(lr_pipeline, OUTPUTS / 'linear_regression_pipeline.joblib')
joblib.dump(rf_pipeline, OUTPUTS / 'random_forest_pipeline.joblib')

# Evaluate
def evaluate(model, X_test, y_test, name):
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = mean_squared_error(y_test, preds, squared=False)
    r2 = r2_score(y_test, preds)
    print(f"--- {name} ---")
    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R2: {r2:.4f}")
    # residual plot
    plt.figure(figsize=(6,4))
    plt.scatter(y_test, preds, alpha=0.5)
    plt.xlabel('Actual Price')
    plt.ylabel('Predicted Price')
    plt.title(f'Actual vs Predicted - {name}')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(OUTPUTS / f'actual_vs_pred_{name}.png')
    plt.close()

evaluate(lr_pipeline, X_test, y_test, 'LinearRegression')
evaluate(rf_pipeline, X_test, y_test, 'RandomForest')

# Feature importance (from RF) - approximate because of preprocessing
# We will compute importances by training RF on preprocessed numeric + one-hot features
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline

# Refit small pipeline to extract feature names
pre = preprocessor.fit(X_train)
# get feature names
num_names = numeric_features
cat_names = pre.named_transformers_['cat'].named_steps['ohe'].get_feature_names_out(categorical_features).tolist()
feature_names = num_names + cat_names

rf = rf_pipeline.named_steps['rf']
# Get importances
importances = rf.feature_importances_
# plot
plt.figure(figsize=(8,4))
indices = np.argsort(importances)[::-1][:20]
plt.bar(range(len(indices)), importances[indices])
plt.xticks(range(len(indices)), [feature_names[i] for i in indices], rotation=45, ha='right')
plt.title('Feature Importances (Random Forest)')
plt.tight_layout()
plt.savefig(OUTPUTS / 'feature_importances_rf.png')
plt.close()