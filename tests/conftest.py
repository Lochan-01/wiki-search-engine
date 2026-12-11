"""Build a tiny index from 8 hand-written articles, once for the whole test session."""
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from searchengine.indexer import build_index  # noqa: E402
from searchengine.searcher import SearchIndex  # noqa: E402

DOCS = [
    ("Python (programming language)", "Python is a programming language. Python is popular for data science and web programming."),
    ("Python (snake)", "A python is a large snake. Pythons live in Africa and Asia. The snake is not venomous."),
    ("Java (programming language)", "Java is a programming language used for Android apps and large business systems."),
    ("Jaguar", "The jaguar is a big cat that lives in South America. Jaguar is also the name of a car company."),
    ("Jaguar Cars", "Jaguar Cars is a British car maker. The car company makes luxury cars."),
    ("United States", "The United States of America is a country in North America. Its president lives in Washington."),
    ("States of Germany", "Germany has sixteen states. The states are united in a federal republic."),
    ("Hamlet", "Hamlet is a play by Shakespeare. Its most famous line is to be or not to be, that is the question."),
]


@pytest.fixture(scope="session")
def index(tmp_path_factory):
    d = tmp_path_factory.mktemp("wiki")
    table = pa.table({"id": [str(i) for i in range(len(DOCS))], "url": [f"https://example.org/{i}" for i in range(len(DOCS))],
                      "title": [t for t, _ in DOCS], "text": [x for _, x in DOCS]})
    pq.write_table(table, d / "mini.parquet", row_group_size=3)       # several row groups on purpose
    build_index(d / "mini.parquet", d / "index", workers=2, log=lambda *a: None)
    ix = SearchIndex(d / "index")
    yield ix
    ix.close()
