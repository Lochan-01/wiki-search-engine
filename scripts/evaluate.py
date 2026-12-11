"""
Measure search QUALITY and SPEED on the full index.

Quality, with a "known-item" evaluation (a standard method when there are no human relevance labels):
we pick 1,000 random articles, make a query that should find each one, and check where the
article ranks.
  * Title queries        : the article title        ("Mount Everest")         navigational search
  * Description queries  : up to 6 content words from the article's first sentence, with the title
                           words removed            ("highest mountain earth sea level")  much harder
Metrics:
  MRR@10    : average of 1/rank of the right article (1.0 = always first, 0 if not in top 10)
  Recall@10 : how often the right article is somewhere in the top 10
Rankers compared: TF-IDF (body), BM25 (body), BM25 + title boosting.

Speed: latency of 2,000 queries (p50 / p95 / p99).
Run:  python scripts/evaluate.py
"""
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from searchengine.searcher import SearchIndex  # noqa: E402
from searchengine.text import STOPWORDS, stem, tokenize  # noqa: E402

N = 1000
SEED = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 2026   # 2026 = test set
rng = random.Random(SEED)
ix = SearchIndex(ROOT / "index")

# ---------------------------------------------------------------- build the query sets
title_q, desc_q = [], []
candidates = [d for d in range(ix.n_docs) if ix.doclen[d] >= 80]
for d in rng.sample(candidates, 4000):
    title = ix.titles[d]
    if len(title_q) < N and len([t for t in tokenize(title) if t not in STOPWORDS]) >= 1:
        title_q.append((re.sub(r"\s*\(.*?\)", "", title), d))       # drop "(disambiguation)" parts
    if len(desc_q) < N:
        first_sentence = ix.document_text(d).split(". ")[0]
        title_stems = {stem(t) for t in tokenize(title)}
        words = [t for t in tokenize(first_sentence) if t not in STOPWORDS and stem(t) not in title_stems and not t.isdigit()]
        words = list(dict.fromkeys(words))[:6]
        if len(words) >= 3:
            desc_q.append((" ".join(words), d))
    if len(title_q) >= N and len(desc_q) >= N:
        break


def evaluate(queries, **kw):
    rr, hit = [], 0
    for q, target in queries:
        docs = [h.doc for h in ix.search(q, k=10, **kw)["results"]]
        if target in docs:
            rr.append(1 / (docs.index(target) + 1))
            hit += 1
        else:
            rr.append(0)
    return round(float(np.mean(rr)), 3), round(hit / len(queries), 3)


rankers = {"TF-IDF (body only)": dict(ranking="tfidf", use_title=False),
           "BM25 (body only)": dict(ranking="bm25", use_title=False),
           "BM25 + title boost": dict(ranking="bm25", use_title=True)}
if "--tune" in sys.argv:          # pick TITLE_WEIGHT on a SEPARATE query set (python scripts/evaluate.py --tune --seed 7)
    for w in [0.5, 1.0, 2.0, 3.0, 5.0, 8.0]:
        ix.TITLE_WEIGHT = w
        t, d = evaluate(title_q), evaluate(desc_q)
        print(f"title weight {w}: title MRR {t[0]}  desc MRR {d[0]}  mean {(t[0] + d[0]) / 2:.3f}")
    sys.exit()

results = {}
print(f"Known-item evaluation on {ix.n_docs:,} articles ({len(title_q)} title queries, {len(desc_q)} description queries)\n")
print(f"{'ranker':<22} {'title MRR@10':>13} {'title R@10':>11} {'desc MRR@10':>12} {'desc R@10':>10}")
for name, kw in rankers.items():
    t_mrr, t_rec = evaluate(title_q, **kw)
    d_mrr, d_rec = evaluate(desc_q, **kw)
    results[name] = {"title_mrr": t_mrr, "title_recall": t_rec, "desc_mrr": d_mrr, "desc_recall": d_rec}
    print(f"{name:<22} {t_mrr:>13} {t_rec:>11} {d_mrr:>12} {d_rec:>10}")

# ---------------------------------------------------------------- latency
queries = [q for q, _ in title_q] + [q for q, _ in desc_q]
for q in queries[:100]:
    ix.search(q)                                           # warm up the OS file cache
lat = []
for q in queries:
    t = time.perf_counter()
    ix.search(q, k=10)
    lat.append((time.perf_counter() - t) * 1000)
phrase_lat = []
for q, _ in title_q[:300]:
    if len(q.split()) >= 2:
        t = time.perf_counter()
        ix.search(f'"{q}"')
        phrase_lat.append((time.perf_counter() - t) * 1000)
p = lambda a, x: round(float(np.percentile(a, x)), 1)
print(f"\nLatency over {len(lat):,} ranked queries (incl. snippets): p50 {p(lat, 50)} ms | p95 {p(lat, 95)} ms | p99 {p(lat, 99)} ms")
print(f"Latency over {len(phrase_lat)} phrase queries: p50 {p(phrase_lat, 50)} ms | p95 {p(phrase_lat, 95)} ms")
results["latency_ms"] = {"p50": p(lat, 50), "p95": p(lat, 95), "p99": p(lat, 99),
                         "phrase_p50": p(phrase_lat, 50), "phrase_p95": p(phrase_lat, 95)}
results["index"] = ix.meta
(ROOT / "evaluation_results.json").write_text(json.dumps(results, indent=2))
print("\nSaved evaluation_results.json")
