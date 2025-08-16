import os, torch
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSequenceClassification

class ScoreReq(BaseModel):
    session_id: str
    turn_id: int
    text: str

app = FastAPI(title="Knockle Guardian Text API")

MODEL_PATH = os.environ.get('KG_MODEL_PATH', 'models/checkpoints/distilbert_dummy')
tok = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
model.eval()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

@app.post('/v1/score_text')
def score_text(req: ScoreReq):
    x = tok(req.text, return_tensors='pt', truncation=True, padding=True, max_length=256)
    x = {k: v.to(device) for k, v in x.items()}
    with torch.no_grad():
        logits = model(**x).logits.squeeze().cpu().numpy().item()
    import math
    risk = float(1/(1+math.exp(-logits)))
    return {'risk': risk, 'stage': 0, 'explain': None}
