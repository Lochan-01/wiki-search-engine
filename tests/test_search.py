import numpy as np

from searchengine import varbyte
from searchengine.text import analyze, porter_stem, tokenize


def titles(result):
    return [h.title for h in result["results"]]


# ---------------------------------------------------------------- text processing
def test_porter_stemmer_reference_examples():
    cases = {"caresses": "caress", "ponies": "poni", "hopping": "hop", "relational": "relat",
             "generalization": "gener", "running": "run", "happy": "happi", "filing": "file"}
    for word, expected in cases.items():
        assert porter_stem(word) == expected, word


def test_tokenize_and_analyze():
    assert tokenize("Hello, WORLD! 2024 1234567") == ["hello", "world", "2024"]   # long numbers dropped
    assert analyze("Running cats") == ["run", "cat"]


# ---------------------------------------------------------------- compression
def test_varbyte_round_trip_and_size():
    rng = np.random.default_rng(0)
    values = np.cumsum(rng.integers(1, 50, size=100_000))
    encoded = varbyte.encode_gaps(values)
    assert np.array_equal(varbyte.decode_gaps(encoded), values)
    assert len(encoded) < values.size * 1.1          # ~1 byte per number instead of 8
    big = np.array([0, 127, 128, 16383, 16384, 2**35])
    assert np.array_equal(varbyte.decode(varbyte.encode(big)), big)


# ---------------------------------------------------------------- index structure
def test_postings_and_positions(index):
    docs, tfs, pos = index.postings_for("python", with_positions=True)
    assert docs.tolist() == [0, 1]
    assert tfs.tolist() == [2, 2]                     # doc 0: "Python ... Python"; doc 1: "python ... Pythons" (stemmed)
    assert pos.tolist() == [0, 5, 1, 6]               # word positions inside each document
    assert index.df("snake") == 1 and index.df("nonexistent") == 0


# ---------------------------------------------------------------- ranking & query language
def test_bm25_ranks_the_most_relevant_first(index):
    r = index.search("python snake")
    assert titles(r)[0] == "Python (snake)"
    r = index.search("programming language")
    assert set(titles(r)[:2]) == {"Python (programming language)", "Java (programming language)"}


def test_title_boost_changes_ranking(index):
    with_title = index.search("jaguar", use_title=True)
    assert titles(with_title)[0] in {"Jaguar", "Jaguar Cars"}
    assert with_title["total"] == 2


def test_exclusion(index):
    r = index.search("jaguar -company")
    assert titles(r) == []                            # both jaguar docs mention "company"
    r = index.search("jaguar -maker")
    assert titles(r) == ["Jaguar"]


def test_phrase_search_requires_exact_order(index):
    r = index.search('"united states"')
    assert titles(r) == ["United States"]            # "States of Germany" has both words, not the phrase
    r = index.search('"to be or not to be"')         # a phrase made only of stop words still works
    assert titles(r) == ["Hamlet"]


def test_pagination_and_snippets(index):
    r1 = index.search("is", k=3, page=1)
    r2 = index.search("is", k=3, page=2)
    assert len(r1["results"]) == 3 and not set(titles(r1)) & set(titles(r2))
    snip = index.search("snake")["results"][0].snippet
    assert "<mark>snake</mark>" in snip


def test_spelling_and_autocomplete(index):
    assert index.correct_word("progamming") == "programming"
    assert index.search("pythn")["did_you_mean"] == "python"    # words need >= 3 occurrences to be suggested
    assert index.suggest("jag") == ["Jaguar", "Jaguar Cars"]      # longer article first
    assert index.suggest("zzz") == []
