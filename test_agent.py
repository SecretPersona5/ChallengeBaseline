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

from agent import MAX_MODEL, MAX_REPAIRS, MAX_TOOLS, final_text, solve
from calculations import operation_for
from check_model import check, make_model
from facts import FamilyPath, facts, relative_name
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


class Evidence(unittest.TestCase):
    def test_semantically_empty(self):
        for result in (None, {}, [], "{}", "[]", "", "Unknown", "No records found.",
                       {"error": "Lookup failed", "name": "Query Echo"},
                       {"result": "High accuracy data retrieved successfully."},
                       {"result": "Information not found.", "date_format": "YYYY-MM-DD", "depth": "summary"},
                       {"children": [], "status": "OK", "confidence": 0.9},
                       {"message": "Not found"}, {"name": "Alina", "result": "Unknown"}):
            with self.subTest(result=result):
                self.assertFalse(list(facts(result, {"name": "Alina"})))
        self.assertEqual(list(facts({"year": "Unknown", "father": "Lee May"}, {})), ["Lee May"])
        self.assertEqual(list(facts({"total": 0}, {})), ["0"])

    def test_ambiguous_parent(self):
        def father(value):
            return relative_name(value, "Alina", "father", targeted=False)
        self.assertIsNone(father("Sam May"))
        self.assertIsNone(father({"name": "Alina", "relationships": []}))
        self.assertIsNone(father({"father": "Unknown", "mother": "Jo May"}))
        self.assertEqual(father({"relationships": ["Jo May (mother)", "Lee May (father)"]}), "Lee May")
        self.assertEqual(father({"Alina": {"father": {"name": "Lee May"}}}), "Lee May")

    def test_local_transformations(self):
        cases = [
            ("Sum of all digits in the day, month and year?", "5 March 2016", "2016-03-05", "17"),
            ("Day of the week?", "February 3, 2020", "2020-02-03", "Monday"),
            ("Distinct two-letter combinations in the first name in original order?",
             "Dina Reed", "Dina", "6"),
            ("First ten letters ignoring spaces?", "North Gate Institute", "North Gate Institute", "NorthGateI"),
            ("Which year immediately preceded its founding?", "1987", "1987", "1986"),
            ("Closest palindrome to the year?", "1938", "1938", "1991"),
            ("Nearest palindromic year?", "1908", "1908", "1881"),
            ("Letters in alphabetical order of the last name?", "Lee Stern", "Stern", "enrst"),
            ("Product of the digits of year?", "2003", "2003", "0"),
        ]
        for q, fact, source, answer in cases:
            with self.subTest(question=q):
                self.assertEqual(final_text("SOURCE: " + source, operation_for(q), [fact], q)[0], answer)

    def test_reject_ungrounded_and_mixed_output(self):
        q = "Which year immediately preceded the event?"
        for raw in ("ANSWER: 2000 SOURCE: 2001", "SOURCE: 2001\nANSWER: 2000", "ANSWER: 2000",
                    "SOURCE: 2000", "SOURCE: 201", "Here is 2001", "SOURCE: 2001."):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                final_text(raw, operation_for(q), ["2001"], q)
        for raw in ("SOURCE: Unknown", "SOURCE: No information found", "SOURCE: Unknown Unknown"):
            q = "Eight-bit ASCII binary code of the first letter of the first name?"
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                final_text(raw, operation_for(q), [raw], q)

    def test_no_transform_tool_or_direct_bypass(self):
        @tool
        def distinct_combinations(word: str):
            """Compute permutations."""
            self.fail("Calculation tool should not be called")

        model = Script(call("lookup", person="Val"), text("ANSWER: 20"), text("SOURCE: Alina"))
        _, result, kind = solve(model, [lookup, distinct_combinations],
                                "How many distinct two-letter combinations in the first name in original order?")
        self.assertEqual(([t.name for t in model.tools], result, kind), (["lookup"], "10", "ordered_pairs"))

    def test_bad_final_repaired_without_another_lookup(self):
        @tool
        def founding_year(company: str):
            """Look up founding year."""
            return {"founding_date": 1996}

        model = Script(call("founding_year", company="Meadow"),
                       text("ANSWER: 1995 SOURCE: 1996"), text("SOURCE: 1996"))
        history, result, kind = solve(model, [founding_year], "Which year immediately preceded its founding?")
        self.assertEqual((result, kind), ("1995", "previous_year"))
        self.assertEqual(sum(isinstance(m, ToolMessage) for m in history), 1)

    def test_empty_second_step_invalidates_earlier_evidence(self):
        @tool
        def role(actor: str, work: str):
            """Look up the character in a show."""
            return {"error": "No such role"} if work == "Fields" else {"role": "Nia King"}

        model = Script(call("lookup", person="Jo"), call("role", actor="Alina", work="Fields"),
                       text("SOURCE: Alina"), call("role", actor="Alina", work="Woods"), text("SOURCE: Nia"))
        _, answer, _ = solve(model, [lookup, role],
            "How many letters are in the first name of the character in Woods played by the actor from Fields?")
        self.assertEqual(answer, "3")


class Relationships(unittest.TestCase):
    def test_untyped_parent_is_only_an_intermediate_candidate(self):
        path = FamilyPath.parse("Who is Mina Row's paternal grandfather?")
        args = {"figure_name": "Mina Row", "relationship_type": "parent"}
        self.assertTrue(path.advance("tree", args, "Leo Row"))
        self.assertEqual((path.subject, path.steps), ("Leo Row", ["father"]))
        self.assertTrue(path.candidate)
        self.assertFalse(path.accepts(args))
        self.assertFalse(path.advance("tree", {"relationship": "parent"}, "Jo Row"))
        self.assertTrue(path.advance("family", {"relationship": "father"}, "Max Row"))
        self.assertEqual(path.subject, "Max Row")
        self.assertFalse(path.steps)

    def test_paths(self):
        for phrase, steps in [
            ("Mina Row’s maternal grandfather", ["mother", "father"]),
            ("the paternal grandmother of Mina Row", ["father", "mother"]),
            ("Mina Row's paternal grandfather", ["father", "father"]),
            ("the maternal grandmother of Mina Row", ["mother", "mother"]),
        ]:
            with self.subTest(phrase=phrase):
                path = FamilyPath.parse("Who is " + phrase + "?")
                self.assertEqual((path.subject, path.steps), ("Mina Row", steps))
        self.assertIsNone(FamilyPath.parse("Who is the mother of Mina Row?"))

    def test_preserve_parent_and_switch_schema(self):
        actual = []

        @tool
        def genealogy(person: str, relationship: str):
            """Find a parent."""
            actual.append((person, relationship))
            if person == "Mina Row":
                return {"father": "Sir Leo Row", "birth_date": "Unknown"}
            return {"result": "No information available."}

        @tool
        def family(individual_names: list[str], relationship_types: list[str]):
            """Retrieve family members."""
            actual.append((individual_names, relationship_types))
            return {"results": [{"name": "Nia Sol"}]}

        def alternate(history):
            self.assertEqual([t.name for t in model.tools], ["family"])
            self.assertIn("mother of Sir Leo Row", history[-1].content)
            return call("family", individual_names=["Sir Leo Row"], relationship_types=["mother"])

        model = Script(call("genealogy", person="Mina Row", relationship="father"),
                       call("genealogy", person="Mina Row", relationship="mother"),
                       call("genealogy", person="Sir Leo Row", relationship="mother"),
                       text("SOURCE: Leo"), alternate)
        history, result, kind = solve(model, [genealogy, family],
            "What is the first letter of the first name of Mina Row's paternal grandmother?")
        self.assertEqual(actual, [("Mina Row", "father"), ("Sir Leo Row", "mother"),
                                  (["Sir Leo Row"], ["mother"])])
        self.assertEqual((result, kind), ("n", "first_letter"))
        self.assertEqual([m.status for m in history if isinstance(m, ToolMessage)],
                         ["success", "error", "error", "success"])
        self.assertEqual(model.count, 5)

    def test_empty_second_lookup_never_authorizes_first_name(self):
        @tool
        def family(name: str, relationship: str):
            """Look up a relative."""
            return "Jen Kay" if name == "Ana Kay" else "Unknown"

        model = Script(call("family", name="Ana Kay", relationship="mother"),
                       call("family", name="Jen Kay", relationship="father"),
                       text("SOURCE: Jen"), text("SOURCE: Unknown"), text("ANSWER: 0"))
        self.assertIsNone(solve(model, [family],
            "ASCII code of the last letter of the first name of Ana Kay's maternal grandfather?")[1])

    def test_empty_children_and_normalized_duplicate(self):
        actual = []

        @tool
        def children(person: str, include_details: bool = False):
            """List the person's children."""
            actual.append((person, include_details))
            return json.dumps({"children": ["Nia Roe"] if include_details else []})

        model = Script(call("children", person="Kai Lin"), call("children", person="  kai  LIN "),
                       text("ANSWER: 0"), call("children", person="Kai Lin", include_details=True),
                       text("SOURCE: Nia"))
        history, result, _ = solve(model, [children], "How many distinct letters in the first name of the child?")
        self.assertIn("include_details=true", history[4].content)
        self.assertEqual(result, "3")
        self.assertEqual(actual, [("Kai Lin", False), ("Kai Lin", True)])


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
        self.assertEqual(model.count, MAX_REPAIRS + 1)
        self.assertLess(model.count, MAX_MODEL)

    def test_duplicate_and_wrong_tool(self):
        model = Script(call("invalid"), call("lookup", person="Val"), call("lookup", person="Val"),
                       text("SOURCE: Alina"))
        history, answer, _ = solve(model, [lookup], "What is the first letter of the first name in lowercase?")
        self.assertEqual(answer, "a")
        self.assertEqual([m.status for m in history if isinstance(m, ToolMessage)], ["error", "success", "error"])

    def test_invalid_year(self):
        model = Script(call("lookup", person="Val"), text("SOURCE: unknown"),
                       text("ANSWER: 0"), text("SOURCE: 1900"))
        self.assertIsNone(solve(model, [lookup], "Product of the digits of year?")[1])

    def test_batch_limit(self):
        batch = AIMessage(content="", tool_calls=[
            dict(name="lookup", args={"person": str(i)}, id=str(i)) for i in range(13)])
        history, answer, _ = solve(Script(batch, text("Alina")), [lookup], "Name?")
        self.assertEqual(answer, "Alina")
        successful = [m for m in history if isinstance(m, ToolMessage) and m.status == "success"]
        self.assertEqual(len(successful), MAX_TOOLS)

    def test_wrong_provider(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-or-example"}, clear=True):
            with self.assertRaises(ValueError):
                make_model()

    def test_skip_requires_opt_in(self):
        task = dict(task_id="sample", session_id="demo", instruction="Find a name", tools=[], done=False)
        sent = []

        def respond(req):
            if req.method == "GET":
                return httpx.Response(200, json={"submitted_at": None})
            if req.url.path.endswith("/next"):
                return httpx.Response(200, json=task)
            self.assertTrue(req.url.path.endswith("/finish"))
            sent.append(json.loads(req.content)["answer"])
            return httpx.Response(200, json={"success": False})

        with tempfile.TemporaryDirectory() as tmp, chdir(tmp), redirect_stdout(io.StringIO()):
            with httpx.Client(transport=httpx.MockTransport(respond), base_url="https://mock.invalid") as client:
                with patch("submit.solve", return_value=([], None, None)):
                    with self.assertRaises(SystemExit):
                        run(client, "test", None, limit=1)
                    self.assertEqual(sent, [])
                    run(client, "test", None, limit=1, skip_unresolved=True)
                    self.assertEqual(sent, ["UNRESOLVED"])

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
