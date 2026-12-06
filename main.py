
import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

app = FastAPI(
    title="MaksAI 3.0",
    version="3.0.0"
)

BASE_DIR = Path(__file__).resolve().parent
INDEX_FILE = BASE_DIR / "index.html"


@app.get("/", response_class=HTMLResponse)
async def home():
    if not INDEX_FILE.exists():
        return HTMLResponse(
            "<h1>MaksAI 3.0</h1><p>index.html not found</p>",
            status_code=500
        )

    return INDEX_FILE.read_text(encoding="utf-8")


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "name": "MaksAI",
        "version": "3.0.0"
    }


@app.get("/api/status")
async def api_status():
    return {
        "server": "online",
        "ai": "not_connected_yet",
        "version": "3.0.0"
    }
