"""Gemini REST adapter. Preserve model parts including thought signatures."""
import time
from copy import copy

import httpx
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_function


class Gemini:
    def __init__(self, key, model):
        self.url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        self.client = httpx.Client(headers={"x-goog-api-key": key}, timeout=httpx.Timeout(40, connect=10))
        self.declarations = []
        self.next_request = 0.0

    def bind_tools(self, tools):
        bound = copy(self)
        bound.parent = self
        for_tool = [convert_to_openai_function(t) for t in tools]
        bound.declarations = [
            dict(name=f["name"], description=f.get("description", ""),
                 parametersJsonSchema=f["parameters"]) for f in for_tool
        ]
        return bound

    def invoke(self, messages):
        contents = []
        payload = {"contents": contents}
        if self.declarations:
            payload["tools"] = [{"functionDeclarations": self.declarations}]
        for msg in messages:
            if isinstance(msg, SystemMessage):
                payload["systemInstruction"] = {"parts": [{"text": msg.content}]}
            elif isinstance(msg, AIMessage):
                contents.append(msg.additional_kwargs["gemini_content"])
            else:
                if isinstance(msg, ToolMessage):
                    part = {"functionResponse": {"name": msg.name,
                            "response": {"result": msg.content}}}
                else:
                    part = {"text": msg.content}
                if not contents or contents[-1]["role"] != "user":
                    contents.append({"role": "user", "parts": []})
                contents[-1]["parts"].append(part)

        limiter = getattr(self, "parent", self)
        for attempt in range(3):
            time.sleep(max(0, limiter.next_request - time.monotonic()))
            limiter.next_request = time.monotonic() + 4.2
            try:
                response = self.client.post(self.url, json=payload)
            except httpx.TransportError:
                if attempt == 2:
                    raise SystemExit("Google API недоступен после трёх попыток.") from None
                continue
            if response.status_code not in (429, 503) or attempt == 2:
                break
            time.sleep(6 * (attempt + 1))
        if response.is_error:
            raise SystemExit(f"Google API HTTP {response.status_code}. Проверь квоту и доступность модели.")
        candidates = response.json().get("candidates", [])
        if not candidates or not candidates[0].get("content", {}).get("parts"):
            raise SystemExit("Gemini не вернула ответ. Проверь таймер активной задачи.")
        content = candidates[0]["content"]
        calls, text = [], []
        for part in content["parts"]:
            if "functionCall" in part:
                call = part["functionCall"]
                calls.append(dict(name=call["name"], args=call.get("args", {}),
                                  id=call.get("id") or f"call_{len(messages)}_{len(calls)}"))
            elif not part.get("thought"):
                text.append(part.get("text", ""))
        return AIMessage(content="".join(text), tool_calls=calls,
                         additional_kwargs={"gemini_content": content})
