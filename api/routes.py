from fastapi import APIRouter
from src.text.infer_service import score_text, ScoreReq

router = APIRouter()

@router.post('/v1/score_text')
def route_score(req: ScoreReq):
    return score_text(req)
