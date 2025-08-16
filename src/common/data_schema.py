from pydantic import BaseModel
from typing import Optional

class ScoreRequest(BaseModel):
    session_id: str
    turn_id: int
    text: str
    meta: Optional[dict] = None

class ScoreResponse(BaseModel):
    risk: float
    stage: int
    explain: Optional[dict] = None
