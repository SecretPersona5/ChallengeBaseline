"""Extract usable evidence and track the current subject of a family lookup."""

import re
from dataclasses import dataclass, field

MISSING = re.compile(
    r"\b(?:unknown|not (?:available|found|recorded)|no (?:matching |specific )?"
    r"(?:data|results?|records?|information|relationship|match|entries|details)\b|"
    r"no\b[^.]*\bfound|data retrieved (?:successfully|with)|tool call failed|"
    r"unavailable|unable to find|does not exist|not enough information)\b"
    r"|^(?:error\b|invalid\b|лимит инструментов|n/?a$|none$|null$|success$)",
    re.I,
)
META = {"error", "status", "message", "confidence", "confidence_level", "query",
        "source", "sources", "language", "output_format", "relationship_type",
        "data_source", "metadata", "request", "parameters", "date_format",
        "depth", "source_reliability", "detail_level", "query_complexity"}


def facts(value, args):
    """Keep useful siblings of missing fields. Ignore query echoes and metadata."""
    if isinstance(value, dict):
        if value.get("error") or value.get("success") is False:
            return
        for key, child in value.items():
            if key not in META and args.get(key) != child:
                yield from facts(child, args)
    elif isinstance(value, list):
        for item in value:
            yield from facts(item, args)
    elif isinstance(value, (str, int, float)) and not isinstance(value, bool):
        text = str(value).strip()
        if text and text not in ("{}", "[]") and not MISSING.search(text):
            yield text


def single(value):
    return value[0] if isinstance(value, list) and len(value) == 1 else value


def relative_name(value, subject, relation, *, targeted):
    """Accept an explicit relationship or a unique name from a directed query."""
    value = single(value)
    if isinstance(value, dict):
        if value.get("error") or value.get("success") is False:
            return None
        label = value.get("relationship_type", value.get("relationship"))
        if label in ("father", "mother") and label != relation:
            return None
        targeted = targeted or label == relation
        if relation in value:
            return relative_name(value[relation], subject, relation, targeted=True)
        for key in (subject, "relationships", "parents", "result", "results", "data",
                    "relationship_info", "family_member", "parent"):
            if key in value:
                return relative_name(value[key], subject, relation, targeted=targeted)
        value = value.get("full_name") or value.get("name") or value.get("relative_name") or label
    if isinstance(value, list):
        matches = {relative_name(v, subject, relation, targeted=targeted) for v in value}
        matches.discard(None)
        return matches.pop() if len(matches) == 1 else None
    if not isinstance(value, str) or MISSING.search(value):
        return None
    value = value.strip().strip('"')
    explicit = re.fullmatch(
        rf"(?:the )?{relation}(?: of {re.escape(subject)})?(?: is |:\s*)(.+?)\.?"
        rf"|(.+?)\s*\({relation}\)", value, re.I)
    if explicit:
        value = explicit[1] or explicit[2]
    elif not targeted:
        return None
    if value.casefold() == subject.casefold() or value.lower() in ("father", "mother", "parent"):
        return None
    if re.fullmatch(r"[^\W\d_][\w.'’\-]*(?: [^\W\d_][\w.'’\-]*){0,6}", value) and all(
        word[0].isupper() or word in {"of", "de", "la", "van", "von", "al"} for word in value.split()
    ):
        return value
    return None


@dataclass
class FamilyPath:
    subject: str
    steps: list[str]
    tried: set[str] = field(default_factory=set)
    candidate: bool = False

    @classmethod
    def parse(cls, question):
        # Both "X's maternal grandfather" and "maternal grandfather of X".
        person = r"[A-Z][\w.'’\-]*(?: (?:of |de |van )?[A-Z][\w.'’\-]*)*"
        relation = r"(?i:(maternal|paternal) grand(mother|father))\b"
        match = re.search(rf"({person})['’]s {relation}", question)
        if match:
            name, side, last = match.groups()
        else:
            match = re.search(rf"{relation} of ({person})", question)
            if not match:
                return None
            side, last, name = match.groups()
        first = "mother" if side.lower() == "maternal" else "father"
        return cls(name.rstrip("."), [first, last.lower()])

    def hint(self):
        if not self.steps:
            return f"Confirmed target: {self.subject}. Use this person only."
        note = "Parent is a candidate only. Verify the lineage if possible. " if self.candidate else ""
        return (note + f"Find the {self.steps[0]} of {self.subject} now. Copy this exact name. "
                f"Remaining path: {' -> '.join(self.steps)}. Use only required filters.")

    def accepts(self, args):
        subjects = [single(v) for k, v in args.items()
                    if k in ("person", "individual", "name", "names") or k.endswith(("_name", "_names"))]
        relation = self.relation_arg(args)
        return (self.subject in subjects and relation in (None, self.steps[0], "parent", "parents")
                and not re.search(r"\b(?:paternal|maternal)\b", str(args), re.I))

    @staticmethod
    def relation_arg(args):
        return next((single(args[k]) for k in ("relationship_type", "relationship_types",
                     "relationship", "relation", "relationship_filter") if k in args), None)

    def advance(self, tool, args, result):
        self.tried.add(tool)
        relation = self.steps[0]
        name = relative_name(result, self.subject, relation,
                             targeted=self.relation_arg(args) == relation)
        # A unique, untyped parent is a search lead, never the final answer.
        candidate = False
        if not name and len(self.steps) > 1 and self.relation_arg(args) == "parent":
            name = relative_name(result, self.subject, relation, targeted=True)
            candidate = bool(name)
        if not name:
            return False
        self.candidate = candidate
        self.subject = name
        self.steps.pop(0)
        self.tried.clear()
        if candidate:
            self.tried.add(tool)
        return True
