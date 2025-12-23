import shap
import joblib
import pandas as pd

model = joblib.load("models/risk_model.pkl")
data = pd.read_csv("data/processed/vitals_processed.csv")

X = data.drop(["patient_id", "label", "risk_score"], axis=1, errors="ignore")

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X)

print("SHAP analysis completed")
