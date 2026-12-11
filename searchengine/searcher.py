"""
Answering queries.

QUERY LANGUAGE
    solar system planets          ranked search (BM25), every word helps
    "united states" president     quoted text must appear as an exact PHRASE
    jaguar -car                   a minus sign EXCLUDES documents containing the word

RANKING: BM25 (the standard formula used by Elasticsearch and Lucene)
    score(doc) = sum over query terms of   IDF(term) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * doclen / avgdoclen))
      IDF       rare words matter more than common ones ("photosynthesis" > "water")
      tf        more occurrences help, but with diminishing returns (k1 = 1.2 caps it)
      doclen    a match in a short article counts more than one in a very long one (b = 0.75)
    Matches in the TITLE are scored the same way and added with a weight (field boosting, like BM25F).

All scoring is vectorised with NumPy: one array holds a score for every document, and each query
term adds to it in one step. Top-k is chosen with argpartition (O(n)), not a full sort.
"""
import heapq
import html
import json
import mmap
import pickle
import re
import time
import zlib
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import varbyte
from .text import STOPWORDS, stem, tokenize

QUERY_RE = re.compile(r'(-?)"([^"]+)"|(-?)(\S+)')
LETTERS = "abcdefghijklmnopqrstuvwxyz"


@dataclass
class Hit:
    doc: int
    score: float
    title: str
    url: str
    snippet: str


class SearchIndex:
    K1, B = 1.2, 0.75
    TITLE_WEIGHT = 5.0          # tuned on a separate query set: scripts/evaluate.py --tune --seed 7

    def __init__(self, index_dir):
        d = Path(index_dir)
        self.meta = json.loads((d / "meta.json").read_text())
        self.terms = (d / "terms.txt").read_text(encoding="utf-8").split("\n")
        self.lex = np.load(d / "lexicon.npy")
        self.doclen = np.load(d / "doclen.npy").astype(np.float32)
        self.n_docs = len(self.doclen)
        self.avgdl = float(self.doclen.mean())
        with open(d / "titles.pkl", "rb") as f:
            t = pickle.load(f)
        self.titles, self.urls, self.title_index = t["titles"], t["urls"], t["index"]
        self.title_len = t["title_len"].astype(np.float32)
        self.avg_title_len = float(self.title_len.mean()) or 1.0
        self.words = t["words"]                                   # surface word -> frequency (spelling)
        # autocomplete: titles sorted case-insensitively, plus each article's length as its "importance"
        self.sorted_titles = sorted((title.lower(), i) for i, title in enumerate(self.titles))
        self.sorted_title_keys = [k for k, _ in self.sorted_titles]
        self._post_file = open(d / "postings.bin", "rb")
        self.postings = mmap.mmap(self._post_file.fileno(), 0, access=mmap.ACCESS_READ)   # OS pages it in on demand
        self._docs_file = open(d / "docs.bin", "rb")
        self.docs = mmap.mmap(self._docs_file.fileno(), 0, access=mmap.ACCESS_READ)
        self.doc_offsets = np.load(d / "docs_offsets.npy")

    # ------------------------------------------------------------------ low-level lookups
    def _term_id(self, term):
        i = bisect_left(self.terms, term)                       # binary search in the sorted vocabulary
        return i if i < len(self.terms) and self.terms[i] == term else -1

    def df(self, term):
        i = self._term_id(term)
        return int(self.lex[i, 0]) if i >= 0 else 0

    def postings_for(self, term, with_positions=False):
        """Return (doc_ids, term_freqs[, positions_per_doc]) for a stemmed term."""
        i = self._term_id(term)
        if i < 0:
            empty = np.zeros(0, dtype=np.int64)
            return (empty, empty, []) if with_positions else (empty, empty)
        df, off, ld, lt, lp = (int(x) for x in self.lex[i])
        docs = varbyte.decode_gaps(self.postings[off:off + ld])
        tfs = varbyte.decode(self.postings[off + ld:off + ld + lt])
        if not with_positions:
            return docs, tfs
        gaps = varbyte.decode(self.postings[off + ld + lt:off + ld + lt + lp])
        # positions were gap-encoded separately inside each document: undo per document
        starts = np.cumsum(tfs) - tfs
        absolute = np.cumsum(gaps)
        absolute -= np.repeat(absolute[starts] - gaps[starts], tfs)
        return docs, tfs, absolute

    # ------------------------------------------------------------------ query parsing
    @staticmethod
    def parse(query):
        terms, phrases, excluded = [], [], []
        for m in QUERY_RE.finditer(query):
            neg_phrase, phrase, neg_word, word = m.groups()
            if phrase is not None:
                toks = [stem(t) for t in tokenize(phrase)]
                if toks:
                    (excluded if neg_phrase else phrases).append(toks)
            else:
                toks = [stem(t) for t in tokenize(word)]
                if neg_word and word != "-":
                    excluded.extend([[t] for t in toks])
                else:
                    terms.extend(toks)
        return terms, phrases, excluded

    # ------------------------------------------------------------------ phrase matching
    def _phrase_docs(self, phrase):
        """Docs containing the exact phrase, and how often.
        1. Intersect the doc-id lists first (cheap), so only documents with ALL the words remain.
        2. Inside those documents, pack each term's (doc, position - its place in the phrase) into one
           integer key and intersect the key sets: a key in every set = the words appear consecutively."""
        cache = {t: self.postings_for(t, with_positions=True) for t in set(phrase)}
        cand = None
        for docs, _, _ in sorted(cache.values(), key=lambda x: x[0].size):     # rarest term first
            cand = docs if cand is None else np.intersect1d(cand, docs, assume_unique=True)
            if cand.size == 0:
                return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
        keys = None
        for offset, term in enumerate(phrase):
            docs, tfs, pos = cache[term]
            keep = np.isin(docs, cand, assume_unique=True)
            k = np.repeat(docs[keep], tfs[keep]) * (1 << 24) + (pos[np.repeat(keep, tfs)] - offset)
            keys = k if keys is None else np.intersect1d(keys, k)
            if keys.size == 0:
                return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
        return np.unique(keys >> 24, return_counts=True)

    # ------------------------------------------------------------------ search
    def search(self, query, k=10, page=1, use_title=True, ranking="bm25"):
        t0 = time.perf_counter()
        terms, phrases, excluded = self.parse(query)
        scoring_terms = [t for t in terms if t not in STOPWORDS] or terms
        scoring_terms += [t for p in phrases for t in p if t not in STOPWORDS]
        scores = np.zeros(self.n_docs, dtype=np.float32)
        matched = np.zeros(self.n_docs, dtype=bool)

        for term in dict.fromkeys(scoring_terms):              # unique, keep order
            docs, tfs = self.postings_for(term)
            tdocs = self.title_index.get(term, np.zeros(0, dtype=np.int32)) if use_title else np.zeros(0, dtype=np.int32)
            if docs.size == 0 and tdocs.size == 0:
                continue
            if ranking == "tfidf":                              # baseline for the evaluation (body only)
                if docs.size:
                    scores[docs] += (1 + np.log(tfs)) * np.log(self.n_docs / docs.size)
                    matched[docs] = True
                continue
            # BM25F: blend body and title term frequency (each length-normalised) into ONE pseudo-tf,
            # then apply a single saturation and a single IDF. A title match strengthens a document's
            # evidence for a term instead of being a separate, unbounded score.
            tf_blend = np.zeros(self.n_docs, dtype=np.float32) if tdocs.size else None
            body_part = tfs / (1 - self.B + self.B * self.doclen[docs] / self.avgdl)
            if tf_blend is None:
                tf, idx = body_part, docs
            else:
                tf_blend[docs] += body_part
                tf_blend[tdocs] += self.TITLE_WEIGHT / (1 - self.B + self.B * self.title_len[tdocs] / self.avg_title_len)
                idx = np.union1d(docs, tdocs)
                tf = tf_blend[idx]
            df = max(docs.size, 1)
            idf = np.log(1 + (self.n_docs - df + 0.5) / (df + 0.5))
            scores[idx] += idf * tf * (self.K1 + 1) / (tf + self.K1)
            matched[idx] = True

        for n, phrase in enumerate(phrases):                     # phrases are REQUIRED
            pdocs, counts = self._phrase_docs(phrase)
            mask = np.zeros(self.n_docs, dtype=bool)
            mask[pdocs] = True
            # a phrase of only stop words ("to be or not to be") scored nothing above, so it defines the matches itself
            matched = mask if (not scoring_terms and n == 0) else (matched & mask)
            scores[pdocs] += np.log1p(counts)                    # bonus: the phrase appears (more often = better)
        for ex in excluded:                                      # exclusions remove documents
            if len(ex) == 1:
                matched[self.postings_for(ex[0])[0]] = False
            else:
                matched[self._phrase_docs(ex)[0]] = False

        candidates = np.flatnonzero(matched)
        total = int(candidates.size)
        want = k * page
        if total > want:
            top = candidates[np.argpartition(-scores[candidates], want - 1)[:want]]
        else:
            top = candidates
        top = top[np.argsort(-scores[top], kind="stable")][(page - 1) * k: page * k]
        highlight = set(terms) | {t for p in phrases for t in p}
        hits = [Hit(int(d), float(scores[d]), self.titles[d], self.urls[d], self.snippet(int(d), highlight)) for d in top]
        return {"query": query, "total": total, "page": page, "took_ms": round((time.perf_counter() - t0) * 1000, 1),
                "results": hits, "did_you_mean": self.did_you_mean(query) if total < 5 else None}

    # ------------------------------------------------------------------ snippets
    def document_text(self, doc):
        return zlib.decompress(self.docs[self.doc_offsets[doc]:self.doc_offsets[doc + 1]]).decode("utf-8")

    def snippet(self, doc, stems, width=30):
        """Pick the 30-word window with the most query-word matches and highlight them."""
        words = self.document_text(doc).split()
        if not words:
            return ""
        hits = [1 if (tokenize(w) and stem(tokenize(w)[0]) in stems) else 0 for w in words[:3000]]
        best, best_start, window = -1, 0, sum(hits[:width])
        for s in range(0, max(1, len(hits) - width + 1)):
            if s:
                window += hits[s + width - 1] - hits[s - 1] if s + width - 1 < len(hits) else -hits[s - 1]
            if window > best:
                best, best_start = window, s
        out = []
        for i in range(best_start, min(best_start + width, len(words))):
            w = html.escape(words[i])
            out.append(f"<mark>{w}</mark>" if i < len(hits) and hits[i] else w)
        return ("… " if best_start else "") + " ".join(out) + (" …" if best_start + width < len(words) else "")

    # ------------------------------------------------------------------ spelling: "did you mean"
    def correct_word(self, word):
        """Norvig-style: try all words 1 edit away, then 2 edits away; pick the most frequent real word."""
        if word in self.words or len(word) < 3 or word.isdigit():
            return word
        def edits1(w):
            splits = [(w[:i], w[i:]) for i in range(len(w) + 1)]
            return {a + b[1:] for a, b in splits if b} | {a + b[1] + b[0] + b[2:] for a, b in splits if len(b) > 1} | \
                   {a + c + b[1:] for a, b in splits if b for c in LETTERS} | {a + c + b for a, b in splits for c in LETTERS}
        e1 = edits1(word)
        known = [w for w in e1 if w in self.words]
        if not known and len(word) <= 10:
            known = [w2 for w1 in e1 for w2 in edits1(w1) if w2 in self.words]
        return max(known, key=self.words.get) if known else word

    def did_you_mean(self, query):
        fixed = []
        for part in query.split():
            core = part.strip('"-').lower()
            fixed.append(part.replace(core, self.correct_word(core)) if core.isalpha() else part)
        suggestion = " ".join(fixed)
        return suggestion if suggestion.lower() != query.lower() else None

    # ------------------------------------------------------------------ autocomplete
    def suggest(self, prefix, k=8):
        """Titles starting with the prefix, most substantial (longest) articles first."""
        p = prefix.lower().strip()
        if not p:
            return []
        i = bisect_left(self.sorted_title_keys, p)
        matches = []
        while i < len(self.sorted_title_keys) and self.sorted_title_keys[i].startswith(p) and len(matches) < 500:
            matches.append(self.sorted_titles[i][1])
            i += 1
        best = heapq.nlargest(k, matches, key=lambda d: self.doclen[d])
        return [self.titles[d] for d in best]

    def close(self):
        self.postings.close(); self._post_file.close()
        self.docs.close(); self._docs_file.close()
