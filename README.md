# Project 3: Full-Text Search Engine over Wikipedia (Python + NumPy)

A search engine built from scratch, like a mini Google or Elasticsearch, that searches all
**241,787 articles of Simple English Wikipedia**. You type a query and get ranked results with highlighted
snippets in milliseconds, plus phrase search, "did you mean" spelling fixes and autocomplete.

No search library (no Lucene, Elasticsearch or Whoosh) and no NLP library. The inverted index, the
compression, the stemmer, the ranking and the evaluation are all written by hand. NumPy is used only
for fast array math.

---

## 1. The problem, in easy words

The articles add up to **267 MB of text**. Reading all of it for every search would take seconds.
Google-scale systems answer in milliseconds because they **do the hard work once, in advance**:
they build an **inverted index**, like the index at the back of a book:

```
  "volcano"  ->  [doc 512 (3 times, at words 4, 90, 201), doc 9031 (1 time, at word 17), ...]
  "erupt"    ->  [doc 512 (...), doc 77 (...), ...]
```

To answer `volcano erupt`, we read just those two lists instead of 241,787 articles.

---

## 2. How it works, step by step

### 2.1 Text processing: `searchengine/text.py`
```
"The Volcanoes ERUPTED!"  ->  tokens: the, volcanoes, erupted  ->  stems: the, volcano, erupt
```
- **Tokenize**: lowercase, keep letters and digits.
- **Stem** with the **Porter stemmer** (written from the 1980 paper): `running → run`,
  `connection → connect`, `volcanoes → volcano`. So a search for "erupted" also finds "eruption"-style
  forms. The same function runs on documents and on queries, so both sides always match.
- Stop words ("the", "of") are **kept in the index** so that phrases like `"united states of america"`
  work, but they are **ignored when scoring**.

### 2.2 Building the index: `searchengine/indexer.py`
The corpus is too big to index in RAM at once on a laptop, so we use **SPIMI** (Single-Pass
In-Memory Indexing), the textbook method for indexing more data than fits in memory:

1. **Split** the articles into blocks of 20,000.
2. **4 worker processes** (one per CPU core) each index a block in parallel and write a
   **sorted** block file to disk. Each worker reads only its own rows from the Parquet file.
3. A **k-way merge** (a heap) streams through all block files at once in term order and
   writes one final postings file. Memory stays small no matter how many blocks there are.
   This is the same idea as external merge sort and as LSM compaction.

### 2.3 Compression: `searchengine/varbyte.py`
Postings are long lists of numbers. Two tricks shrink them:
- **Delta (gap) encoding**: store `3, 7, 8, 20` as `3, 4, 1, 12`. The gaps are small.
- **Variable-byte encoding**: small numbers take **1 byte** instead of 8. Each byte holds
  7 bits of the number, and the top bit marks the last byte.

Both are **vectorised with NumPy** (no Python loop per number), so decoding millions of numbers takes milliseconds.

### 2.4 Ranking with BM25: `searchengine/searcher.py`
BM25 is the standard ranking formula in Elasticsearch, Lucene and Solr. For each query word:
- **IDF**: rare words count more. "photosynthesis" is more telling than "water".
- **Term frequency, with saturation**: 5 mentions beat 1, but 50 mentions aren't 10 times better than 5 (k1 = 1.2).
- **Length normalisation**: a match in a short article means more than in a huge one (b = 0.75).

**Title boosting with BM25F**: for each query word, title matches (weight 5) and body matches are
blended into one score, because a query like `mount everest` should rank *the article titled "Mount Everest"* first.

Scoring is **vectorised**: one NumPy array holds a score for every document, and each query term
adds to it in one step. The top 10 are picked with `argpartition` (O(n)), not a full sort.

### 2.5 Query language
| Query | Meaning | How |
|---|---|---|
| `solar system planets` | ranked search | BM25 + title boost |
| `"united states" president` | exact phrase required | **positional index**: each term's (doc, position) pairs are shifted by the term's place in the phrase and intersected |
| `jaguar -car` | exclude a word | remove those documents from the candidates |
| `"to be or not to be"` | a phrase made only of stop words | still works, because stop words are kept in the index |

### 2.6 Extras
- **Snippets**: the 30-word window with the most query-word matches, with matches **highlighted**.
  The original text is stored zlib-compressed and read through a memory-mapped file.
- **"Did you mean"**: Norvig-style spelling correction. Generate every word 1–2 edits away
  and pick the most frequent real word: `photosinthesis → photosynthesis`.
- **Autocomplete**: binary search over the sorted titles, with the most substantial articles first.
- **Memory-mapped postings**: the OS loads only the parts of the index files that queries actually touch.

---

## 3. Code map

| File | What it does |
|---|---|
| `searchengine/text.py` | Tokenizer, stop words, Porter stemmer |
| `searchengine/varbyte.py` | Delta + variable-byte compression (NumPy-vectorised) |
| `searchengine/indexer.py` | Parallel SPIMI indexing, k-way merge, title index, document store |
| `searchengine/searcher.py` | Query parsing, BM25 / TF-IDF, phrases, exclusions, top-k, snippets, spelling, autocomplete |
| `searchengine/api.py` | FastAPI web API |
| `static/index.html` | The search page (autocomplete with keyboard navigation, pagination) |
| `scripts/build_index.py` | Builds the index |
| `scripts/evaluate.py` | Measures search quality (MRR@10, Recall@10) and speed (p50/p95/p99) |
| `tests/` | 10 pytest tests on a tiny hand-written corpus |

---

## 4. Results (measured on my laptop: 4-core Windows 11)

**Index** (full Simple English Wikipedia):

| Measurement | Result |
|---|---|
| Articles / tokens / unique terms | **241,787** / **43.1 million** / 497,983 |
| Index build time (4 processes, 13 blocks + merge) | **532 s** (~9 minutes) |
| Positional postings: plain 4-byte integers vs compressed | 335 MB → **100 MB (3.3× smaller)** with delta + varbyte |
| Original text 269 MB → document store (zlib) | 127 MB |

**Speed** (2,000 queries, including snippet generation):

| | p50 | p95 | p99 |
|---|---|---|---|
| Ranked queries | **10.5 ms** | 33 ms | 57 ms |
| Phrase queries (239 multi-word titles in quotes) | 11 ms | 184 ms | |

**Quality**: known-item evaluation. 1,000 random articles, each searched two ways:
- **Title queries**: the article's title, e.g. `Mount Everest` (what people usually type)
- **Description queries**: 3–6 words from the article's first sentence, *with the title words removed*
  (much harder: the engine has to recognise the article from its description)

| Ranker | Title MRR@10 | Title Recall@10 | Description MRR@10 | Description Recall@10 |
|---|---|---|---|---|
| TF-IDF (body only) | 0.537 | 78.1% | 0.213 | 37.4% |
| BM25 (body only) | 0.723 | 89.5% | **0.678** | 80.7% |
| **BM25F (body + title, final)** | **0.917** | **97.8%** | 0.657 | 80.2% |

*MRR@10 = average of 1/rank of the correct article (1.0 = always first). Recall@10 = correct article in the top 10.*

What the evaluation taught me (and how it changed the code):
1. **BM25 beats TF-IDF by a wide margin**, most of all on descriptive queries (0.21 → 0.68), because of its
   term-frequency saturation and length normalisation.
2. My first title boost added a **separate** BM25 score for title matches. It lifted title queries but
   **broke descriptive queries (0.68 → 0.07)**: any article whose *title* contained one query word
   (e.g. "Mountain") jumped to the top. I replaced it with **BM25F**, which blends title and body
   frequency into one score per term. Descriptive queries now lose only 0.02, while title queries gain +0.19.
3. The title weight (5.0) was **tuned on a separate query set** (`--tune --seed 7`), not on the test queries.
4. Phrase queries originally had a slow tail (**p95 1.5 s**) on phrases with common words. Intersecting the
   document lists first, before comparing positions, cut it to **184 ms**.

Run `python scripts/evaluate.py` to reproduce (results are saved to `evaluation_results.json`).

---

## 5. How to run it

```bash
pip install -r requirements.txt

# 1. download Simple English Wikipedia (~157 MB, CC BY-SA licence)
mkdir data
curl -L -o data/simplewiki.parquet https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.simple/train-00000-of-00001.parquet

# 2. build the index (~10-15 min on 4 cores; use --limit 20000 for a quick 1.5-minute version)
python scripts/build_index.py

# 3. search in the browser
uvicorn searchengine.api:app        # open http://127.0.0.1:8000

# tests and evaluation
python -m pytest
python scripts/evaluate.py
```

API: `GET /api/search?q=...&page=1`, `GET /api/suggest?q=...`, `GET /api/doc/{id}`, `GET /api/stats`

---

## 6. What to say in an interview

- **"How would you index 1 billion documents?"** The same design, distributed: shard documents across
  machines (document partitioning), have each shard build its index with SPIMI like here, and have a
  coordinator send the query to every shard and merge their top-k lists. Use MapReduce or Spark for the build.
- **"Why BM25 over TF-IDF?"** TF-IDF lets term frequency grow without limit and ignores document
  length. BM25 saturates term frequency and normalises for length. The evaluation table shows the difference.
- **"How do you know your ranking is good?"** Offline evaluation with MRR@10 and Recall@10 on
  known-item queries, comparing rankers on the same queries. Next steps would be human relevance labels,
  NDCG, and A/B tests on clicks.
- **Honest limits:** single machine; the index is static (no live updates; an LSM-style approach
  like Project 2 would add them); no semantic or vector search yet (adding embeddings for hybrid
  search would be the next step).

---

*Data: Simple English Wikipedia (20231101 dump), © Wikipedia contributors, licensed CC BY-SA 4.0.*
