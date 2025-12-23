from transformers import AutoTokenizer, AutoModel
import torch
import pandas as pd

tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
model = AutoModel.from_pretrained("distilbert-base-uncased")

df = pd.read_csv("data/raw/clinical_notes.csv")

embeddings = []

for note in df["notes"]:
    inputs = tokenizer(note, return_tensors="pt", truncation=True)
    with torch.no_grad():
        outputs = model(**inputs)
    emb = outputs.last_hidden_state.mean(dim=1).numpy()[0]
    embeddings.append(emb)

emb_df = pd.DataFrame(embeddings)
emb_df["patient_id"] = df["patient_id"]

emb_df.to_csv("data/processed/text_embeddings.csv", index=False)
