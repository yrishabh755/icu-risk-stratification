# Multi-Modal Patient Risk Stratification in ICU Settings

This project builds a machine learning system to identify high-risk ICU patients by combining structured vitals data with unstructured clinical notes.

## Features
- Vitals preprocessing and risk labeling
- Text embedding using BERT
- Ensemble classification model
- Explainability with SHAP

## Tech Stack
- Python, Pandas, NumPy
- Scikit-learn
- HuggingFace Transformers
- SHAP

## How to Run
```bash
pip install -r requirements.txt
python src/vitals/preprocess_vitals.py
python src/text/bert_embeddings.py
python src/train.py
python explainability/shap_analysis.py
```

## Output
Predicts patient deterioration risk and explains feature importance.
