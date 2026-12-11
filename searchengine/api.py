"""
Web API + UI.    uvicorn searchengine.api:app      ->  http://127.0.0.1:8000

GET /api/search?q=...&page=1     ranked results with highlighted snippets
GET /api/suggest?q=...           autocomplete (article titles)
GET /api/doc/{id}                full article text
GET /api/stats                   index statistics
"""
import os
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

from .searcher import SearchIndex

ROOT = Path(__file__).resolve().parent.parent
app = FastAPI(title="WikiSearch", version="1.0")
_index: SearchIndex | None = None


def index() -> SearchIndex:
    global _index
    if _index is None:                       # load once, on first use
        _index = SearchIndex(os.getenv("INDEX_DIR", ROOT / "index"))
    return _index


@app.get("/api/search")
def search(q: str = Query(min_length=1, max_length=200), page: int = Query(default=1, ge=1, le=50)):
    r = index().search(q, k=10, page=page)
    r["results"] = [asdict(h) for h in r["results"]]
    return r


@app.get("/api/suggest")
def suggest(q: str = Query(min_length=1, max_length=100)):
    return index().suggest(q)


@app.get("/api/doc/{doc_id}")
def document(doc_id: int):
    ix = index()
    if not 0 <= doc_id < ix.n_docs:
        raise HTTPException(404, "document not found")
    return {"id": doc_id, "title": ix.titles[doc_id], "url": ix.urls[doc_id], "text": ix.document_text(doc_id)}


@app.get("/api/stats")
def stats():
    return index().meta


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(ROOT / "static" / "index.html")
