"""Готовый клиент челленджа. Агент настраивается в agent.py."""

import argparse
import json
import os
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv
from langchain_core.tools import StructuredTool
from langchain_openai import ChatOpenAI
from openai import OpenAIError

from agent import solve

RUN_FILE = Path(".run.json")


def make_tools(client, task):
    def make_tool(spec):
        def call(**arguments):
            response = client.post(
                f"/sessions/{task['session_id']}/call",
                json={"app": spec["app"], "api": spec["api"], "arguments": arguments},
            )
            if response.status_code == 409 and response.json().get("detail") == (
                "Tool budget exhausted; finish the task"
            ):
                return "Лимит инструментов исчерпан. Дай итоговый ответ."
            return response.raise_for_status().json()["result"]

        return StructuredTool.from_function(
            func=call,
            name=spec["name"],
            description=spec["description"],
            args_schema=spec["parameters"],
        )

    return [make_tool(spec) for spec in task["tools"]]


def next_task(client, run_id):
    for attempt in range(13):
        response = client.post(f"/runs/{run_id}/next")
        if response.status_code != 429 or attempt == 12:
            return response.raise_for_status().json()
        time.sleep(5)


def submit(client, run_id):
    client.post(f"/runs/{run_id}/submit").raise_for_status()
    print("Прогон сдан. Рейтинг:", client.base_url)


def run(client, run_id, model, limit=None):
    if client.get(f"/runs/{run_id}").raise_for_status().json()["submitted_at"]:
        print("Прогон уже сдан. Для новой попытки добавьте --new.")
        return
    completed = 0
    while limit is None or completed < limit:
        task = next_task(client, run_id)
        if task["done"]:
            submit(client, run_id)
            return
        _, answer, _ = solve(model, make_tools(client, task), task["instruction"])
        if not answer:
            raise SystemExit("Нет ответа после лимита модели. Активная задача не сдана.")
        score = (
            client.post(f"/sessions/{task['session_id']}/finish", json={"answer": answer})
            .raise_for_status()
            .json()
        )
        completed += 1
        print(f"{task['task_id']}: {'решена' if score['success'] else 'не решена'}", flush=True)
    print("Прогон сохранён. Запустите скрипт без --limit, чтобы продолжить.")


def main():
    parser = argparse.ArgumentParser(description="Запуск и сдача агента")
    parser.add_argument("--limit", type=int, help="Сколько задач выполнить за этот запуск")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--new", action="store_true", help="Начать новый прогон")
    actions.add_argument("--submit", action="store_true", help="Сдать текущий прогон")
    args = parser.parse_args()
    if args.limit is not None and (args.limit < 1 or args.submit):
        parser.error("--limit должен быть положительным и используется только при запуске")

    load_dotenv()
    url = os.getenv("CHALLENGE_URL", "http://localhost:8000").rstrip("/")
    key = os.getenv("CHALLENGE_KEY")
    openai_url = "https://api.openai.com/v1"
    model_url = os.getenv("LLM_BASE_URL", openai_url).rstrip("/")
    official_openai = model_url == openai_url
    model_name = os.getenv("LLM_MODEL") or ("gpt-6-luna" if official_openai else None)
    model_key = os.getenv("LLM_API_KEY") or (
        os.getenv("OPENAI_API_KEY") if official_openai else "local"
    )
    if not key:
        parser.error("Укажите CHALLENGE_KEY в .env")
    if not args.submit and (not model_name or not model_key):
        parser.error("Укажите OPENAI_API_KEY или настройки своей модели в .env")

    try:
        with httpx.Client(
            base_url=url, headers={"Authorization": f"Bearer {key}"}, timeout=150
        ) as client:
            saved = json.loads(RUN_FILE.read_text()) if RUN_FILE.exists() and not args.new else {}
            if saved and saved["url"] != url:
                parser.error("Адрес сервера изменился. Для нового прогона добавьте --new.")
            run_id = saved.get("id")
            if args.submit:
                if not run_id:
                    parser.error("Сначала запустите прогон")
                submit(client, run_id)
                return
            model = ChatOpenAI(
                model=model_name,
                base_url=model_url,
                api_key=model_key,
                timeout=120,
                max_retries=0,
                max_completion_tokens=512 if official_openai and model_name == "gpt-6-luna" else None,
            )
            if not run_id:
                student = {"full_name": input("ФИО: "), "group": input("Группа: ")}
                run_id = client.post("/runs", json=student).raise_for_status().json()["id"]
                temporary = RUN_FILE.with_suffix(".tmp")
                temporary.write_text(json.dumps({"url": url, "id": run_id}))
                temporary.replace(RUN_FILE)
            print("Прогон:", run_id, flush=True)
            run(client, run_id, model, args.limit)
    except httpx.HTTPStatusError as error:
        response = error.response
        try:
            detail = response.json().get("detail", "")
        except ValueError:
            detail = ""
        parser.exit(1, f"Ошибка сервера челленджа HTTP {response.status_code}. {detail}\n")
    except (httpx.RequestError, OpenAIError) as error:
        parser.exit(1, f"Ошибка соединения или модели ({type(error).__name__}). Проверьте .env.\n")


if __name__ == "__main__":
    main()
