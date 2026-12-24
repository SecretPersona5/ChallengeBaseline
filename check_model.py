"""Two model calls and one synthetic tool. No challenge server connection."""
import os
import secrets
from urllib.parse import urlsplit
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from openai import OpenAIError

from agent import solve


def make_model():
    if os.getenv("LLM_PROVIDER") == "google":
        from google_model import Gemini
        key = os.getenv("GEMINI_API_KEY")
        if not key:
            raise ValueError("Укажи GEMINI_API_KEY")
        return Gemini(key, os.getenv("LLM_MODEL", "gemini-3.1-flash-lite"))
    url = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    host = urlsplit(url).hostname
    official = url == "https://api.openai.com/v1"
    name = os.getenv("LLM_MODEL") or ("gpt-6-luna" if official else "")
    key = os.getenv("LLM_API_KEY") or (os.getenv("OPENAI_API_KEY") if official else "")
    local = host in ("localhost", "127.0.0.1", "::1")
    if not name or (not key and not local):
        raise ValueError("Укажи LLM_MODEL, LLM_BASE_URL и LLM_API_KEY в .env.")
    if not local and not url.startswith("https://"):
        raise ValueError("Для удалённой модели нужен HTTPS.")
    if key and ((key.startswith("sk-or-") and host != "openrouter.ai")
                or (key.startswith("nvapi-") and host != "integrate.api.nvidia.com")
                or (key.startswith("sk-proj-") and not official)):
        raise ValueError("Ключ и LLM_BASE_URL относятся к разным провайдерам. Проверь .env.")
    return ChatOpenAI(model=name, base_url=url, api_key=key or "local", timeout=120,
                      max_retries=2, max_completion_tokens=512 if official and name == "gpt-6-luna" else None)


def check(model):
    code = secrets.token_hex(3)

    @tool
    def ticket_lookup(ticket: str) -> str:
        """Get the verification code for the given ticket name."""
        return code if ticket == "Ferry" else "unknown ticket"

    _, answer, _ = solve(model, [ticket_lookup], "Use ticket_lookup to find the verification code for ticket Ferry. Return only the exact code.")
    if answer != code:
        raise ValueError("Проверка не пройдена. Модель не вызвала инструмент или исказила его ответ.")


if __name__ == "__main__":
    load_dotenv(".env")
    try:
        check(make_model())
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    except OpenAIError as exc:
        raise SystemExit(f"Ошибка модели {type(exc).__name__}, HTTP {getattr(exc, 'status_code', '—')}. Проверь провайдера, квоту и ключ.") from None
    print("Модель вызвала инструмент и вернула проверочный код. Задачи с сервера не брались.")
