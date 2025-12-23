import pandas as pd

df = pd.read_csv("data/raw/patient_vitals.csv")

df["risk_score"] = (
    0.3 * df["heart_rate"] +
    0.3 * df["resp_rate"] +
    0.2 * (100 - df["spo2"]) +
    0.2 * df["bp_sys"]
)

df["label"] = (df["risk_score"] > df["risk_score"].median()).astype(int)

df.to_csv("data/processed/vitals_processed.csv", index=False)
