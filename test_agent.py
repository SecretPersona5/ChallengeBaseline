"""Offline tests. No real API key, server, student or competition data."""
import io
import json
import os
import tempfile
import unittest
from contextlib import chdir, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import httpx
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool

from agent import MAX_MODEL, solve
from calculations import operation_for
from check_model import check, make_model
from submit import run


class Script:
    def __init__(self, *messages):
        self.messages = iter(messages)
        self.count = 0

    def bind_tools(self, tools):
        self.tools = tools
        return self

    def invoke(self, history):
        self.count += 1
        item = next(self.messages)
        return item(history) if callable(item) else item


def call(tool_name, **args):
    return AIMessage(content="", tool_calls=[dict(name=tool_name, args=args, id=tool_name + "_call")])


def text(value):
    return AIMessage(content=value)


@tool
def lookup(person: str):
    """Return a name from a fictional directory."""
    return {"name": "Alina"}


class Calculations(unittest.TestCase):
    def test_examples(self):
        rows = [
            ("What is the lowercase initial of the first name?", "Pavel", "p"),
            ("What is the first letter of the last name in lowercase?", "Novak", "n"),
            ("What is the last letter of the surname?", "Novak", "k"),
            ("What is the eight-bit ASCII binary code of the first letter of the first name?", "Anna", "01100001"),
            ("What is the ASCII code of the last letter of the last name?", "Star", "114"),
            ("What are the last letter of the first name and the first letter of the surname?", "Noah Bell", "hb"),
            ("What are the first letter of the first name and the last letter of the last name?", "Noah Bell", "nl"),
            ("What are the lowercase initials?", "Noah Bell", "nb"),
            ("How many different letters are in the first name?", "AnNa", 2),
            ("How many distinct letters occur more than once in the last name?", "Bananaa", 2),
            ("How many times does the letter “a” appear in the first name?", "Anna", 2),
            ("How many times does the letter i occur in the first name?", "Iris", 2),
            ("How many consonants are in the first name?", "Anne", 2),
            ("By how many do vowels outnumber consonants in the first name?", "Aida", 2),
            ("What is the combined length of the first name and last name?", "John Smith", 9),
            ("How many fewer letters are in X than in Y?", "Ava|Jacob", 2),
            ("How many additional letters are in X?", "Jacob|Ava", 2),
            ("How many distinct two-letter combinations occur in the first name? Keep the letters in their original order.", "Ada", 3),
            ("What is the length of the longest substring of letters that follow each other directly?", "Abcx", 3),
            ("What is the longest run in nondecreasing alphabetical order?", "Bcab", "Bc"),
            ("What is the sum of the distinct prime factors?", "1998", 42),
            ("What is the sum of all the digits in the day, month and year?", "2020-02-29", 17),
            ("What is the product of the digits of the year?", "1990", 0),
            ("What is the year following the release?", "1999", 2000),
            ("Which year immediately preceded the event?", "2000", 1999),
            ("What is the result of multiplying 8 by the reverse of the year?", "2010", 816),
            ("What is the year written backwards?", "1980", "0891"),
            ("First and last digits?", "1908", "18"),
            ("What day of the week was it?", "2000-01-01", "Saturday"),
            ("What is the longest word in the name?", "Some College", "College"),
            ("How many letters are in the longest word?", "Some College", 7),
            ("How many letters are in the first name?", "Joel", 4),
            ("Give the first ten letters ignoring spaces.", "West Light School", "WestLightS"),
            ("What is the reverse order of the letters?", "Rita", "atiR"),
        ]
        for question, source, expected in rows:
            with self.subTest(question=question):
                self.assertEqual(operation_for(question).compute(source), expected)
        self.assertIsNone(operation_for("Who built this hall?"))


class Agent(unittest.TestCase):
    def test_probe(self):
        check(Script(call("ticket_lookup", ticket="Ferry"), lambda h: text(h[-1].content)))

    def test_no_unverified_answer(self):
        model = Script(text("invented"), call("lookup", person="Val"), text("ANSWER: Alina"))
        self.assertEqual(solve(model, [lookup], "What is the name?")[1], "Alina")
        self.assertEqual(model.count, 3)

    def test_no_infinite_loop(self):
        model = Script(*[text("unverified") for i in range(MAX_MODEL)])
        self.assertIsNone(solve(model, [lookup], "Find a name")[1])
        self.assertEqual(model.count, MAX_MODEL)

    def test_duplicate_and_wrong_tool(self):
        model = Script(call("invalid"), call("lookup", person="Val"), call("lookup", person="Val"),
                       text("SOURCE: Alina"))
        history, answer, _ = solve(model, [lookup], "What is the first letter of the first name in lowercase?")
        self.assertEqual(answer, "a")
        self.assertEqual([m.status for m in history if isinstance(m, ToolMessage)], ["error", "success", "error"])

    def test_invalid_year(self):
        model = Script(call("lookup", person="Val"), text("SOURCE: unknown"), text("ANSWER: 0"))
        self.assertEqual(solve(model, [lookup], "Product of the digits of year?")[1], "0")

    def test_batch_limit(self):
        batch = AIMessage(content="", tool_calls=[
            dict(name="lookup", args={"person": str(i)}, id=str(i)) for i in range(13)])
        history, answer, _ = solve(Script(batch, text("Alina")), [lookup], "Name?")
        self.assertEqual(answer, "Alina")
        successful = [m for m in history if isinstance(m, ToolMessage) and m.status == "success"]
        self.assertEqual(len(successful), 10)

    def test_wrong_provider(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-or-example"}, clear=True):
            with self.assertRaises(ValueError):
                make_model()

    def test_client(self):
        # A two-hop question. Both inputs and outputs are synthetic.
        def spec(name, arg):
            return dict(name=name, app="mock", api=name, description="Local test",
                        parameters={"type": "object", "properties": {arg: {"type":"string"}}, "required":[arg]})
        task = dict(session_id="demo-session", task_id="example", done=False,
                    instruction="What is the lowercase initial of the first name of the father of the composer of Blue Moon Harbor?",
                    tools=[spec("composer", "title"), spec("father", "name")])
        events = []
        def respond(req):
            events.append(req.url.path)
            if req.method == "GET":
                data = {"submitted_at":None}
            elif req.url.path.endswith("/next"):
                data = task if events.count("/runs/test/next") == 1 else {"done":True}
            elif req.url.path.endswith("/call"):
                body = json.loads(req.content)
                if body["api"] == "composer":
                    self.assertEqual(body["arguments"]["title"], "Blue Moon Harbor")
                    data = {"result":{"composer":"Ava Snow"}}
                else:
                    self.assertEqual(body["arguments"]["name"], "Ava Snow")
                    data = {"result":{"father":"Peter Snow"}}
            elif req.url.path.endswith("/finish"):
                self.assertEqual(json.loads(req.content)["answer"], "p")
                data = {"success":True}
            else:
                self.assertEqual(req.url.path, "/runs/test/submit")
                data = {}
            return httpx.Response(200, json=data)

        model = Script(call("composer", title="Blue Moon Harbor"),
                       lambda h: call("father", name=json.loads(h[-1].content)["composer"]),
                       lambda h: text("SOURCE: " + json.loads(h[-1].content)["father"].split()[0]))
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp), redirect_stdout(io.StringIO()):
            with httpx.Client(transport=httpx.MockTransport(respond), base_url="https://mock.invalid") as client:
                run(client, "test", model, limit=1)
                self.assertNotIn("/runs/test/submit", events)
                trace = json.loads(next(Path("traces").glob("*/example.json")).read_text())
                self.assertEqual(len(trace["steps"]), 2)
                self.assertEqual(trace["answer"], "p")
                self.assertEqual(trace["operation"], "first_letter")
                self.assertTrue(trace["success"])
                run(client, "test", model)
                self.assertEqual(events[-1], "/runs/test/submit")


if __name__ == "__main__":
    unittest.main()
