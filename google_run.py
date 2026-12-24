"""Use the local baseline configuration without copying secrets."""
import os
from pathlib import Path
import sys
from dotenv import dotenv_values

if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    settings = dotenv_values(Path.home() / "ChallengeBaseline" / ".env")
    key = settings.get("GEMINI_API_KEY") or settings.get("OPENAI_API_KEY") or ""
    if not key.startswith(("AIza", "AQ.")):
        sys.exit("Проверь ключ Google в ChallengeBaseline/.env")
    os.environ.update(LLM_PROVIDER="google", GEMINI_API_KEY=key, LLM_MODEL="gemini-3.1-flash-lite")
    if len(sys.argv) == 1:
        from check_model import check, make_model
        check(make_model())
        print("Gemini успешно вызвала тестовый инструмент. Сервер соревнования не использовался.")
    elif sys.argv[1] == "run":
        import submit
        for name in ("CHALLENGE_URL", "CHALLENGE_KEY"):
            os.environ[name] = settings.get(name) or ""
        sys.argv.pop(1)
        submit.main()
    else:
        sys.exit("Для проверки запусти без аргументов. Для соревнования добавь run --limit 3.")
