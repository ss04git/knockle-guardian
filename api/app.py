from fastapi import FastAPI
from .routes import router
app = FastAPI(title="Knockle Guardian API (Restart)")
app.include_router(router)
