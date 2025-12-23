import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score
import joblib

vitals = pd.read_csv("data/processed/vitals_processed.csv")
text = pd.read_csv("data/processed/text_embeddings.csv")

data = vitals.merge(text, on="patient_id")

X = data.drop(["patient_id", "label", "risk_score"], axis=1)
y = data["label"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25)

rf = RandomForestClassifier(n_estimators=100)
lr = LogisticRegression(max_iter=500)

rf.fit(X_train, y_train)
lr.fit(X_train, y_train)

preds = rf.predict(X_test)
precision = precision_score(y_test, preds)

print(f"Precision: {precision:.2f}")

joblib.dump(rf, "models/risk_model.pkl")
