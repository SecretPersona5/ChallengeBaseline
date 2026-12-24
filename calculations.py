"""Pure final transformations. No task IDs, datasets or cached answers."""

import re
from collections import Counter
from collections.abc import Callable
from datetime import datetime
from math import prod
from typing import NamedTuple

FIRST_NAME = "only the relevant person's first name"
SURNAME = "only the relevant person's surname"
DATE = "the date YYYY-MM-DD or the original full date"
DATE_FORMATS = ("%Y-%m-%d", "%d %B %Y", "%B %d, %Y", "%d %b %Y")


class Operation(NamedTuple):
    kind: str
    source: str
    compute: Callable[[str], str | int]


def letters(text):
    return "".join(c for c in text.casefold() if c.isalpha())


def year(text):
    if not re.fullmatch(r"[0-9]{4}", text):
        raise ValueError("Expected a four-digit year")
    return int(text)


def parse_date(value):
    for pattern in DATE_FORMATS:
        try:
            return datetime.strptime(value, pattern).date()
        except ValueError:
            continue
    raise ValueError("Expected a complete calendar date")


def nearest_palindrome(value):
    target = year(value)
    candidates = (int(f"{i}{str(i)[::-1]}") for i in range(10, 100))
    # In a tie prefer the earlier year.
    return min(candidates, key=lambda n: abs(n - target))


def sum_prime_divisors(text):
    n = year(text)
    result = 0
    factor = 2
    while factor * factor <= n:
        if n % factor == 0:
            result += factor
            while n % factor == 0:
                n //= factor
        factor += 1
    return result + (n if n > 1 else 0)


def operation_for(question: str) -> Operation | None:
    q = question.lower()
    name = "only the requested name part, not a full name"
    if "first name" in q and not re.search(r"last name|surname", q):
        name = FIRST_NAME
    elif "first name" not in q and re.search(r"last name|surname", q):
        name = SURNAME
    elif "first name" not in q:
        name = "the full requested name of the place, institution or entity"

    if "ascii" in q:
        index = -1 if "last letter" in q else 0
        binary = "binary" in q or "eight-bit" in q

        def encode(value):
            char = value[index].lower()
            if not char.isascii() or not char.isalpha():
                raise ValueError("Expected an ASCII letter")
            return format(ord(char), "08b" if binary else "d")

        return Operation("binary_ascii" if binary else "ascii", name, encode)

    if "day of the week" in q:
        weekdays = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
        return Operation("weekday", DATE,
                         lambda v: weekdays[parse_date(v).weekday()])
    if "palindrom" in q and "year" in q:
        return Operation("palindrome", "the original four-digit year", nearest_palindrome)
    if "alphabetical order" in q and "nondecreasing" not in q:
        return Operation("sort", name, lambda v: "".join(sorted(letters(v))))
    if "additional letters" in q or "fewer letters" in q:
        def difference(value):
            first, second = value.split("|")
            diff = len(letters(first)) - len(letters(second))
            return -diff if "fewer letters" in q else diff
        return Operation("length_difference", "both requested name parts in question order, separated by |", difference)
    if "reverse order of the letters" in q:
        return Operation("reverse", name, lambda v: v[::-1])
    if "how many letters are in the first name" in q:
        return Operation("length", name, lambda v: len(letters(v)))
    if "nondecreasing alphabetical order" in q or "follow each other directly" in q:
        def run(value):
            word = value.lower()
            direct = "follow each other directly" in q
            start = 0
            best = value[:1]
            for i in range(1, len(word)):
                delta = ord(word[i]) - ord(word[i - 1])
                if (direct and delta != 1) or delta < 0:
                    start = i
                if i + 1 - start > len(best):
                    best = value[start:i+1]
            return len(best) if direct else best
        return Operation("alphabet_run", name, run)
    if "combined length" in q or "names combined" in q:
        return Operation("name_length", "first and last names together, no middle name",
                         lambda v: len(letters(v)))
    if "last letter of the first name and the first letter" in q:
        return Operation("inner_letters", "first name and surname separated by a space",
                         lambda v: (v.split()[0][-1] + v.split()[-1][0]).lower())
    if "first letter of the first name and the last letter" in q:
        return Operation("outer_letters", "first name and surname separated by a space",
                         lambda v: (v[0] + v[-1]).lower())
    if "lowercase initials" in q:
        return Operation("initials", "the person's full name without titles",
                         lambda v: "".join(part[0].lower() for part in v.split()))
    if "lowercase initial" in q or "first letter of" in q:
        return Operation("first_letter", name, lambda v: v[0].lower())
    if "last letter of" in q:
        return Operation("last_letter", name, lambda v: v[-1].lower())
    match = re.search(r"how many times does the letter\s+[^a-z]?([a-z])\b", q)
    if match:
        target = match.group(1)
        return Operation("occurrences", name, lambda v: letters(v).count(target))
    if "occur more than once" in q:
        return Operation("repeated", name,
                         lambda v: sum(n > 1 for n in Counter(letters(v)).values()))
    if re.search(r"(distinct|different|unique) letters", q):
        return Operation("distinct", name, lambda v: len(set(letters(v))))
    if "two-letter combinations" in q and "original order" in q:
        def pairs(value):
            word = letters(value)
            return len({(x, y) for i, x in enumerate(word) for y in word[i+1:]})
        return Operation("ordered_pairs", name, pairs)
    if "consonants" in q:
        def count(value):
            word = letters(value)
            vowels = sum(c in "aeiou" for c in word)
            consonants = len(word) - vowels
            return vowels - consonants if "outnumber" in q else consonants
        return Operation("vowels_consonants", name, count)
    if "longest word" in q:
        def longest(value):
            word = max(value.split(), key=len)
            return len(word) if "how many letters" in q else word
        return Operation("longest_word", name, longest)
    if "first ten letters" in q and "ignoring spaces" in q:
        return Operation("prefix", name, lambda v: "".join(v.split())[:10])
    if "sum of the distinct prime factors" in q:
        return Operation("prime_sum", "the four-digit year", sum_prime_divisors)
    if "product of the digits" in q:
        return Operation("digit_product", "the four-digit year",
                         lambda v: prod(map(int, str(year(v)))))
    if "sum of" in q and "digits" in q:
        date = "month" in q

        def digit_sum(value):
            if date:
                value = parse_date(value).isoformat()
            else:
                year(value)
            return sum(int(c) for c in value if c.isdigit())

        return Operation("digit_sum", DATE if date else "the four-digit year", digit_sum)
    if "immediately preceded" in q or "one year before" in q:
        return Operation("previous_year", "the original four-digit year before subtraction",
                         lambda v: year(v) - 1)
    if "year following" in q or "year immediately followed" in q:
        return Operation("next_year", "the original four-digit year before addition",
                         lambda v: year(v) + 1)
    multiplier = re.search(r"multiplying (\d+) by the reverse of the year", q)
    if multiplier:
        return Operation("multiply_reversed_year", "the original four-digit year",
                         lambda v: int(multiplier[1]) * int(str(year(v))[::-1]))
    if "year" in q and "written backwards" in q:
        return Operation("reverse_year", "the original four-digit year", lambda v: str(year(v))[::-1])
    if "first and last digits" in q:
        return Operation("outer_digits", "the four-digit year", lambda v: str(year(v))[0] + v[-1])
    return None
