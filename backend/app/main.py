from fastapi import FastAPI
from sqlalchemy import text

from app.core.db import engine

app = FastAPI(title="Doc RAG Workbench API", version="0.1.0")


@app.get("/health")
async def health_check():
    async with engine.connect() as conn:
        await conn.execute(text("SELECT 1"))
    return {"status": "ok", "database": "connected"}
