"""
Text processing: turn raw text into searchable "terms".

    "The Cats were RUNNING!"  ->  tokens ["the", "cats", "were", "running"]
                              ->  terms  ["the", "cat", "were", "run"]       (Porter stemming)

Stemming lets a search for "running" also find "run", "runs" and "runner"-style forms,
because they all reduce to the same stem. The SAME function is used when indexing documents
and when reading the user's query, so both sides always match.
"""
import re
from functools import lru_cache

TOKEN_RE = re.compile(r"[a-z0-9]+")

STOPWORDS = frozenset("""
a about above after again against all am an and any are as at be because been before being below
between both but by can did do does doing down during each few for from further had has have having
he her here hers herself him himself his how i if in into is it its itself just me more most my
myself no nor not now of off on once only or other our ours ourselves out over own same she should
so some such than that the their theirs them themselves then there these they this those through to
too under until up very was we were what when where which while who whom why will with you your
yours yourself yourselves also its may one would could
""".split())


def tokenize(text: str) -> list[str]:
    """Lowercase words and numbers. Very long tokens and long numbers are noise, so they are dropped."""
    return [t for t in TOKEN_RE.findall(text.lower()) if len(t) <= 25 and not (t.isdigit() and len(t) > 4)]


@lru_cache(maxsize=500_000)
def stem(word: str) -> str:
    return porter_stem(word)


def analyze(text: str) -> list[str]:
    """tokenize + stem: what gets stored in the index (stop words are KEPT, so phrases like "united states of america" still work)."""
    return [stem(t) for t in tokenize(text)]


# ---------------------------------------------------------------- Porter stemmer (1980)
# The classic algorithm by Martin Porter, written out step by step.
# A word is seen as [C](VC)^m[V]; "m" (the measure) counts vowel-consonant sequences.

def _is_cons(w: str, i: int) -> bool:
    ch = w[i]
    if ch in "aeiou":
        return False
    if ch == "y":
        return i == 0 or not _is_cons(w, i - 1)
    return True


def _measure(stem_: str) -> int:
    m, i, n = 0, 0, len(stem_)
    while i < n and _is_cons(stem_, i):
        i += 1
    while i < n:
        while i < n and not _is_cons(stem_, i):
            i += 1
        if i >= n:
            break
        while i < n and _is_cons(stem_, i):
            i += 1
        m += 1
    return m


def _has_vowel(stem_: str) -> bool:
    return any(not _is_cons(stem_, i) for i in range(len(stem_)))


def _ends_double_cons(w: str) -> bool:
    return len(w) >= 2 and w[-1] == w[-2] and _is_cons(w, len(w) - 1)


def _cvc(w: str) -> bool:
    """consonant-vowel-consonant ending, where the last consonant is not w, x or y (e.g. -hop, -fil)."""
    return (len(w) >= 3 and _is_cons(w, len(w) - 1) and not _is_cons(w, len(w) - 2)
            and _is_cons(w, len(w) - 3) and w[-1] not in "wxy")


def _replace(w: str, suffix: str, repl: str, min_m: int) -> str | None:
    if w.endswith(suffix):
        base = w[: len(w) - len(suffix)]
        return base + repl if _measure(base) > min_m else w
    return None


_STEP2 = [("ational", "ate"), ("tional", "tion"), ("enci", "ence"), ("anci", "ance"), ("izer", "ize"),
          ("bli", "ble"), ("alli", "al"), ("entli", "ent"), ("eli", "e"), ("ousli", "ous"), ("ization", "ize"),
          ("ation", "ate"), ("ator", "ate"), ("alism", "al"), ("iveness", "ive"), ("fulness", "ful"),
          ("ousness", "ous"), ("aliti", "al"), ("iviti", "ive"), ("biliti", "ble"), ("logi", "log")]
_STEP3 = [("icate", "ic"), ("ative", ""), ("alize", "al"), ("iciti", "ic"), ("ical", "ic"), ("ful", ""), ("ness", "")]
_STEP4 = ["al", "ance", "ence", "er", "ic", "able", "ible", "ant", "ement", "ment", "ent", "ion", "ou",
          "ism", "ate", "iti", "ous", "ive", "ize"]


def porter_stem(w: str) -> str:
    if len(w) <= 2 or w.isdigit():
        return w
    # Step 1a: plurals
    if w.endswith("sses"):
        w = w[:-2]
    elif w.endswith("ies"):
        w = w[:-2]
    elif w.endswith("ss"):
        pass
    elif w.endswith("s"):
        w = w[:-1]
    # Step 1b: -ed / -ing
    if w.endswith("eed"):
        if _measure(w[:-3]) > 0:
            w = w[:-1]
    else:
        for suf in ("ed", "ing"):
            if w.endswith(suf) and _has_vowel(w[: -len(suf)]):
                w = w[: -len(suf)]
                if w.endswith(("at", "bl", "iz")):
                    w += "e"
                elif _ends_double_cons(w) and w[-1] not in "lsz":
                    w = w[:-1]
                elif _measure(w) == 1 and _cvc(w):
                    w += "e"
                break
    # Step 1c: y -> i
    if w.endswith("y") and _has_vowel(w[:-1]):
        w = w[:-1] + "i"
    # Step 2 and 3: map double suffixes to single ones
    for table in (_STEP2, _STEP3):
        for suf, repl in table:
            r = _replace(w, suf, repl, 0)
            if r is not None:
                w = r
                break
    # Step 4: remove suffixes when the measure is > 1
    for suf in _STEP4:
        if w.endswith(suf):
            base = w[: -len(suf)]
            if _measure(base) > 1 and (suf != "ion" or base.endswith(("s", "t"))):
                w = base
            break
    # Step 5: tidy up a final -e and -ll
    if w.endswith("e"):
        base = w[:-1]
        m = _measure(base)
        if m > 1 or (m == 1 and not _cvc(base)):
            w = base
    if _measure(w) > 1 and _ends_double_cons(w) and w.endswith("l"):
        w = w[:-1]
    return w
