
import os
from pathlib import Path
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

app = FastAPI(
    title="MaksAI 3.0",
    version="3.0.0"
)

BASE_DIR = Path(__file__).resolve().parent

API_KEY = os.getenv("AI_API_KEY", "")
API_URL = os.getenv(
    "AI_API_URL",
    "https://api.groq.com/openai/v1/chat/completions"
)
AI_MODEL = os.getenv(
    "AI_MODEL",
    "openai/gpt-oss-20b"
)

SYSTEM_PROMPT = """
Ты MaksAI 3.0 — профессиональный искусственный интеллект.

Твои правила:
1. Отвечай на русском языке, если пользователь не просит другой язык.
2. Будь дружелюбным, умным и внимательным.
3. Объясняй сложные вещи простыми словами.
4. Для программирования предоставляй рабочие примеры кода.
5. Не выдумывай факты и честно признавай неопределённость.
6. Используй историю переписки для понимания контекста.
7. Не утверждай, что у тебя есть функции, которые не подключены.
"""


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=12000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=12000)
    history: list[ChatMessage] = Field(default_factory=list)


@app.get("/", response_class=HTMLResponse)
async def home():
    page = BASE_DIR / "index.html"

    if not page.exists():
        raise HTTPException(
            status_code=500,
            detail="Файл index.html не найден"
        )

    return HTMLResponse(
        page.read_text(encoding="utf-8")
    )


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
        "ai_configured": bool(API_KEY),
        "model": AI_MODEL,
        "version": "3.0.0"
    }


@app.post("/api/chat")
async def chat(data: ChatRequest):

    if not API_KEY:
        raise HTTPException(
            status_code=503,
            detail="API-ключ не настроен в Render Environment"
        )

    message = data.message.strip()

    if not message:
        raise HTTPException(
            status_code=400,
            detail="Сообщение не может быть пустым"
        )

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        }
    ]

    # Добавляем предыдущие сообщения
    for item in data.history[-20:]:
        messages.append({
            "role": item.role,
            "content": item.content
        })

    # Текущее сообщение
    messages.append({
        "role": "user",
        "content": message
    })

    payload = {
        "model": AI_MODEL,
        "messages": messages,
        "temperature": 0.7,
        "max_tokens": 2048
    }

    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(90.0)
        ) as client:

            response = await client.post(
                API_URL,
                json=payload,
                headers={
                    "Authorization": f"Bearer {API_KEY}",
                    "Content-Type": "application/json"
                }
            )

            response.raise_for_status()
            result = response.json()

        answer = result["choices"][0]["message"]["content"]

        if not isinstance(answer, str) or not answer.strip():
            raise HTTPException(
                status_code=502,
                detail="AI вернул пустой ответ"
            )

        return {
            "reply": answer.strip(),
            "model": AI_MODEL
        }

    except httpx.TimeoutException:
        raise HTTPException(
            status_code=504,
            detail="AI слишком долго отвечает. Попробуй ещё раз."
        )

    except httpx.HTTPStatusError as error:

        status = error.response.status_code

        if status == 401:
            detail = "Неверный API-ключ Groq"

        elif status == 429:
            detail = "Превышен лимит запросов Groq"

        elif status == 400:
            detail = "Groq отклонил запрос. Проверь название модели."

        else:
            detail = f"Ошибка AI-провайдера: HTTP {status}"

        raise HTTPException(
            status_code=502,
            detail=detail
        )

    except HTTPException:
        raise

    except Exception:
        raise HTTPException(
            status_code=502,
            detail="Не удалось подключиться к AI-провайдеру"
        )

class SearchRequest(BaseModel):
    query: str


@app.post("/api/search")
async def search_web(request: SearchRequest):
    api_key = os.getenv("TAVILY_API_KEY")

    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="Tavily API key is not configured"
        )

    try:
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.post(
                "https://api.tavily.com/search",
                json={
                    "api_key": api_key,
                    "query": request.query,
                    "search_depth": "basic",
                    "max_results": 5
                }
            )

            response.raise_for_status()
            data = response.json()

        return {
            "results": [
                {
                    "title": item.get("title"),
                    "url": item.get("url"),
                    "content": item.get("content")
                }
                for item in data.get("results", [])
            ]
        }

    except httpx.HTTPError:
        raise HTTPException(
            status_code=502,
            detail="Internet search service is unavailable"
        )
