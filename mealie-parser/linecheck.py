"""Rules that say if a parsed ingredient fits its line, without a label and without a model.

check() returns (wrong, review). `wrong`: the quantity or the unit does not fit the line, or the food
is missing. `review`: a word or a number of the line is in no field, or a field has one that the line
does not have. A review item is often correct (an abbreviation that was written out); read it.
"""
from __future__ import annotations

import re
import unicodedata

FRACTIONS = {"½": 1 / 2, "¼": 1 / 4, "¾": 3 / 4, "⅓": 1 / 3, "⅔": 2 / 3, "⅛": 1 / 8, "⅜": 3 / 8, "⅝": 5 / 8,
             "⅞": 7 / 8, "⅕": 1 / 5, "⅖": 2 / 5, "⅗": 3 / 5, "⅘": 4 / 5, "⅙": 1 / 6, "⅚": 5 / 6}
GLYPHS = "".join(FRACTIONS)
ASCII_FRACTIONS = {"1/2": "½", "1/4": "¼", "3/4": "¾", "1/3": "⅓", "2/3": "⅔", "1/8": "⅛", "3/8": "⅜", "5/8": "⅝", "7/8": "⅞"}
SUPERSCRIPT = str.maketrans("¹²³⁴⁵⁶⁷⁸⁹₁₂₃₄₅₆₇₈₉", "123456789" * 2)
NUMBER_WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "half": 0.5}
UNITS = {word: words[0] for words in (
    ("teaspoon", "teaspoons", "tsp", "tsps"), ("tablespoon", "tablespoons", "tbsp", "tbsps", "tb"),
    ("cup", "cups"), ("ounce", "ounces", "oz"), ("pound", "pounds", "lb", "lbs"), ("gram", "grams", "g"),
    ("kilogram", "kilograms", "kg"), ("milliliter", "milliliters", "ml"), ("liter", "liters", "l"),
    ("can", "cans", "tin", "tins"), ("pack", "packs", "package", "packages", "packet", "packets"),
    ("clove", "cloves"), ("pinch", "pinches"), ("sprig", "sprigs"), ("bunch", "bunches"), ("bag", "bags"),
    ("block", "blocks"), ("slice", "slices"), ("head", "heads"), ("piece", "pieces")) for word in words}
SIZES = {"small", "medium", "large", "null", "none"}
SAME = {"leaves": "leaf", "halves": "half", "loaves": "loaf", "cookies": "cookie", "chilies": "chili", "chillies": "chili",
        "chilli": "chili", "lg": "large", "sm": "small", "med": "medium", "floz": "fl"}
STOPWORDS = set("a an of the or and to about plus each into in with for x if is as up from".split())
LEADING = re.compile(r"^(?:optional|heaping|scant|generous|large|small|good|big):?\s+")


def normal(text: str | None) -> str:
    s = unicodedata.normalize("NFC", text or "").translate(SUPERSCRIPT).replace("⁄", "/")
    for a, glyph in ASCII_FRACTIONS.items():
        s = re.sub(rf"(?<![\d/]){a}(?![\d/])", glyph, s)
    for letter, unit in (("T", "tablespoon"), ("t", "teaspoon"), ("[cC]", "cup")):
        s = re.sub(rf"(?<=[\d{GLYPHS}])\s?{letter}\b", f" {unit}", s)
    return s


def word(w: str) -> str:
    if w in UNITS or w in SAME:
        return UNITS.get(w) or SAME[w]
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith(("oes", "ches", "shes", "sses", "xes")):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def words(text: str | None) -> list[str]:
    return [word(w) for w in re.findall(r"[a-zß-öø-ÿ]+", normal(text).lower())]


def numbers(text: str | None) -> list[float]:
    out = []
    for whole, glyph, plain, alone in re.findall(rf"(\d+(?:\.\d+)?)\s*([{GLYPHS}])|(\d+(?:\.\d+)?)|([{GLYPHS}])", normal(text)):
        out.append(float(whole) + FRACTIONS[glyph] if whole else float(plain) if plain else FRACTIONS[alone])
    return out


def leading_quantity(line: str) -> float | None:
    """The amount at the start of the line; None if it does not start with one."""
    s = normal(line).strip().lower()
    if re.match(r"\d+\s*%", s):
        return 0
    m = re.match(rf"(\d+(?:\.\d+)?)?\s*([{GLYPHS}])?", s)
    if m and (m[1] or m[2]):
        return float(m[1] or 0) + FRACTIONS.get(m[2], 0)
    return NUMBER_WORDS.get(s.split()[0]) if s else None


def leading_unit(line: str) -> str | None:
    """The known unit right after the amount, past one (size) in brackets or a bare one ("2 15 ounce cans")."""
    sized = re.match(r"^\d+\s+\d+(?:\.\d+)?[\s-]?(?:ounces?|oz|grams?|g|ml|pounds?|lb)\s+([a-z]+)", normal(line).lower())
    if sized:
        return UNITS.get(sized[1])
    m = re.match(rf"^(?:[\d\s{GLYPHS}./–-]|to\b)*(?:\([^)]*\)\s*)?([a-z]+)", normal(line).lower())
    return UNITS.get(m[1]) if m else None


def check(line: str, quantity: float | None, unit: str | None, food: str | None, note: str | None,
          substitutes: list[str]) -> tuple[list[str], list[str]]:
    wrong, review = [], []
    got = quantity or 0
    want = leading_quantity(line)
    low = normal(line).strip().lower()
    if want is None:
        first = (LEADING.sub("", low).split() or [""])[0]
        has_number = bool(numbers(line)) or any(w in NUMBER_WORDS for w in low.split())
        if UNITS.get(first) and got != 1:
            wrong.append(f"quantity {got:g}, a unit without a number is 1")
        elif not UNITS.get(first) and not has_number and got != 0:
            wrong.append(f"quantity {got:g}, the line has none")
    elif abs(want - got) > 0.011:
        wrong.append(f"quantity {got:g}, the line has {want:.4g}")

    u = word((unit or "").strip().lower())
    lead = leading_unit(line)
    if u in SIZES:
        wrong.append(f"unit {unit!r} is not a unit")
    elif u and food and u == (words(food) or [""])[-1]:
        wrong.append(f"unit {unit!r} is the food")
    elif lead and u != lead:
        wrong.append(f"unit {unit!r}, the line has {lead!r}")
    if not food:
        wrong.append("no food")

    fields = " ".join(filter(None, [unit, food, note, *substitutes]))
    have, source = set(words(fields)), set(words(line))
    lost = [w for w in words(line) if w not in have and w not in STOPWORDS and w not in NUMBER_WORDS]
    added = [w for w in words(fields) if w not in source and w not in STOPWORDS]
    near = lambda n, pool: any(abs(n - m) < 0.02 for m in pool)  # noqa: E731
    lost += [f"{n:g}" for n in numbers(line) if not near(n, numbers(fields) + [got])]
    added += [f"{n:g}" for n in numbers(fields) if not near(n, numbers(line))]
    if lost:
        review.append("not in a field: " + ", ".join(dict.fromkeys(lost)))
    if added:
        review.append("not in the line: " + ", ".join(dict.fromkeys(added)))
    return wrong, review
