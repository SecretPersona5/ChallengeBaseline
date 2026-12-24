"""Готовый клиент челленджа. Агент настраивается в agent.py."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langchain_openai import ChatOpenAI
from openai import OpenAIError

from agent import solve

RUN_FILE = Path(".run.json")


def trace_steps(messages):
    steps = []
    by_id = {}
    for message in messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                step = {"tool": call["name"], "arguments": call["args"]}
                steps.append(step)
                by_id[call["id"]] = step
        elif isinstance(message, ToolMessage):
            # Параллельные вызовы могут завершиться в другом порядке.
            step = by_id.get(message.tool_call_id)
            if step is None:
                step = {"tool": message.name}
                steps.append(step)
            result = message.content
            # LangChain превращает ответы-объекты в строки JSON.
            if isinstance(result, str) and result.lstrip().startswith(("{", "[")):
                try:
                    result = json.loads(result)
                except json.JSONDecodeError:
                    pass
            step["result"] = result
            if message.status == "error":
                step["error"] = True
    return steps


def save_trace(run_id, task, messages, answer, success, operation, elapsed):
    # Имя папки стабильно при продолжении прогона и не раскрывает его ID.
    folder = hashlib.sha256(str(run_id).encode()).hexdigest()[:12]
    path = Path("traces") / folder / f"{Path(str(task['task_id'])).name}.json"
    try:
        trace = {
            "task_id": task["task_id"],
            "instruction": task["instruction"],
            "steps": trace_steps(messages),
            "operation": operation,
            "model_calls": sum(isinstance(m, AIMessage) for m in messages),
            "elapsed_seconds": round(elapsed, 2),
            "raw_final": messages[-1].text if messages and isinstance(messages[-1], AIMessage) else None,
            "answer": answer,
            "success": success,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(trace, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)
    except (OSError, TypeError, ValueError) as error:
        print(f"Не удалось сохранить трейс {path} ({type(error).__name__}).", flush=True)
    else:
        print(f"Трейс: {path}", flush=True)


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


def solved_count(run_id):
    folder = hashlib.sha256(str(run_id).encode()).hexdigest()[:12]
    return sum(json.loads(p.read_text(encoding="utf-8")).get("success") is True
               for p in (Path("traces") / folder).glob("*.json"))


def run(client, run_id, model, limit=None, target=None):
    if client.get(f"/runs/{run_id}").raise_for_status().json()["submitted_at"]:
        print("Прогон уже сдан. Для новой попытки добавьте --new.")
        return
    completed = 0
    if target and solved_count(run_id) >= target:
        submit(client, run_id)
        return
    while limit is None or completed < limit:
        task = next_task(client, run_id)
        if task["done"]:
            submit(client, run_id)
            return
        started = time.monotonic()
        messages, answer, operation = solve(model, make_tools(client, task), task["instruction"])
        if not answer:
            save_trace(run_id, task, messages, None, None, operation, time.monotonic() - started)
            raise SystemExit("Нет ответа после лимита модели. Активная задача не сдана, проверь трейс и таймер.")
        success = None
        try:
            score = (
                client.post(f"/sessions/{task['session_id']}/finish", json={"answer": answer})
                .raise_for_status()
                .json()
            )
            success = score["success"]
        finally:
            save_trace(run_id, task, messages, answer, success, operation, time.monotonic() - started)
        completed += 1
        print(f"{task['task_id']}: {'решена' if success else 'не решена'}", flush=True)
        if target:
            solved = solved_count(run_id)
            print(f"Верных ответов {solved} из {target} необходимых", flush=True)
            if solved >= target:
                submit(client, run_id)
                return
    print("Прогон сохранён. Запустите скрипт без --limit, чтобы продолжить.")


def main():
    parser = argparse.ArgumentParser(description="Запуск и сдача агента")
    parser.add_argument("--limit", type=int, help="Сколько задач выполнить за этот запуск")
    parser.add_argument("--target", type=int, choices=range(27, 101), metavar="27..100", help="Сдать после указанного числа верных ответов")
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
            print("Прогон сохранён в .run.json", flush=True)
            run(client, run_id, model, args.limit, args.target)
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
