"""
Build the search index: parallel, block-based, and memory-bounded.

THE INVERTED INDEX
    A book's index at the back says "photosynthesis: pages 12, 45, 101". An inverted index is the
    same idea for documents:   term -> list of (document id, how often, at which positions)
    To answer a query we only read the lists for the query's terms, never the whole collection.

HOW IT IS BUILT (the SPIMI algorithm, "Single-Pass In-Memory Indexing")
    The corpus is too big to index in RAM at once, so:
    1. Split the documents into BLOCKS of 20,000. Each block is indexed separately by a worker
       PROCESS (4 at a time = all CPU cores). Each worker writes a sorted block file to disk.
    2. A streaming K-WAY MERGE (a heap) walks all block files in term order at the same time and
       writes the final postings file. Memory use stays small no matter how big the corpus is.

FILES WRITTEN (in the index folder)
    postings.bin   for every term: [doc-id gaps][term frequencies][positions], all varbyte-compressed
    terms.txt      the sorted vocabulary, one term per line
    lexicon.npy    per term: document frequency, file offset, and the size of each of the 3 parts
    doclen.npy     number of terms in each document (needed by BM25)
    titles.pkl     a small separate index of article titles (for title boosting and autocomplete)
    docs.bin / docs_offsets.npy   the original text, zlib-compressed, for result snippets
    meta.json      counts, average length, build time
"""
import heapq
import json
import os
import pickle
import time
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from . import varbyte
from .text import analyze, stem, tokenize

BLOCK_DOCS = 20_000


# ------------------------------------------------------------------ reading only the rows we need
def _read_texts(parquet_path, start, stop):
    """Read rows [start, stop) of the text column, touching only the row groups that contain them."""
    f = pq.ParquetFile(parquet_path)
    groups, first_row, row = [], None, 0
    for g in range(f.metadata.num_row_groups):
        n = f.metadata.row_group(g).num_rows
        if row + n > start and row < stop:
            groups.append(g)
            first_row = row if first_row is None else first_row
        row += n
    table = f.read_row_groups(groups, columns=["text"])
    return table.column("text").slice(start - first_row, stop - start).to_pylist()


# ------------------------------------------------------------------ step 1: one block (runs in a worker process)
def _index_block(args):
    parquet_path, start, stop, block_path = args
    texts = _read_texts(parquet_path, start, stop)
    postings: dict[str, list] = defaultdict(list)      # term -> [(doc, [positions])]
    doc_lengths = np.zeros(stop - start, dtype=np.int32)
    words = Counter()                                    # surface words, for spelling suggestions
    for i, text in enumerate(texts):
        doc = start + i
        tokens = tokenize(text)
        words.update(tokens)
        positions: dict[str, list[int]] = defaultdict(list)
        for pos, tok in enumerate(tokens):
            positions[stem(tok)].append(pos)
        doc_lengths[i] = len(tokens)
        for term, pos in positions.items():
            postings[term].append((doc, pos))

    # write the block: terms in sorted order, each with its compressed postings
    with open(block_path, "wb") as f:
        for term in sorted(postings):
            plist = postings[term]
            docs = np.fromiter((d for d, _ in plist), dtype=np.int64, count=len(plist))
            tfs = np.fromiter((len(p) for _, p in plist), dtype=np.int64, count=len(plist))
            pos_gaps = np.concatenate([np.diff(np.asarray(p, dtype=np.int64), prepend=0) for _, p in plist])
            rec = (term, int(docs[0]), int(docs[-1]), len(plist),
                   varbyte.encode(np.diff(docs)),          # gaps AFTER the first doc (first stored separately)
                   varbyte.encode(tfs), varbyte.encode(pos_gaps))
            pickle.dump(rec, f, protocol=pickle.HIGHEST_PROTOCOL)
    return block_path, start, doc_lengths, {w: c for w, c in words.items() if c >= 2}


def _read_block(path):
    with open(path, "rb") as f:
        while True:
            try:
                yield pickle.load(f)
            except EOFError:
                return


# ------------------------------------------------------------------ the whole build
def build_index(parquet_path, out_dir, workers=None, limit=None, log=print):
    t0 = time.perf_counter()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta_table = pq.read_table(parquet_path, columns=["title", "url"])
    n_docs = meta_table.num_rows if limit is None else min(limit, meta_table.num_rows)
    titles = meta_table.column("title").to_pylist()[:n_docs]
    urls = meta_table.column("url").to_pylist()[:n_docs]
    del meta_table
    workers = workers or os.cpu_count() or 2
    log(f"Indexing {n_docs:,} documents with {workers} worker processes...")

    # --- 1. blocks in parallel
    jobs = [(str(parquet_path), s, min(s + BLOCK_DOCS, n_docs), str(out / f"block-{s // BLOCK_DOCS:03d}.tmp"))
            for s in range(0, n_docs, BLOCK_DOCS)]
    doclen = np.zeros(n_docs, dtype=np.int32)
    words = Counter()
    blocks = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for path, start, lengths, block_words in pool.map(_index_block, jobs):
            doclen[start:start + len(lengths)] = lengths
            words.update(block_words)
            blocks.append(path)
            log(f"  block {Path(path).stem} done ({time.perf_counter() - t0:.0f}s)")
    t_blocks = time.perf_counter() - t0

    # --- 2. k-way merge of the sorted block files into one postings file
    terms, lex = [], []                               # lex rows: df, offset, len_docs, len_tfs, len_pos
    offset = 0
    streams = [_read_block(p) for p in sorted(blocks)]
    merged = heapq.merge(*streams, key=lambda r: r[0])   # blocks are in doc order, so ties keep doc order
    with open(out / "postings.bin", "wb") as f:
        current, parts = None, []

        def flush():
            nonlocal offset
            df = sum(p[3] for p in parts)
            # re-join the doc-gap streams: each block segment starts with an ABSOLUTE first doc id,
            # which becomes a gap from the previous segment's last doc id
            doc_bytes, prev_last = [], 0
            for (_t, first, last, _n, gaps, _tf, _pos) in parts:
                doc_bytes.append(varbyte.encode([first - prev_last]))
                doc_bytes.append(gaps)
                prev_last = last
            d = b"".join(doc_bytes)
            tf = b"".join(p[5] for p in parts)
            ps = b"".join(p[6] for p in parts)
            f.write(d); f.write(tf); f.write(ps)
            terms.append(current)
            lex.append((df, offset, len(d), len(tf), len(ps)))
            offset += len(d) + len(tf) + len(ps)

        for rec in merged:
            if rec[0] != current:
                if current is not None:
                    flush()
                current, parts = rec[0], []
            parts.append(rec)
        if current is not None:
            flush()
    for p in blocks:
        os.remove(p)
    t_merge = time.perf_counter() - t0 - t_blocks
    log(f"  merged {len(blocks)} blocks -> {len(terms):,} terms ({t_merge:.0f}s)")

    (out / "terms.txt").write_text("\n".join(terms), encoding="utf-8")
    np.save(out / "lexicon.npy", np.asarray(lex, dtype=np.int64))
    np.save(out / "doclen.npy", doclen)

    # --- 3. title index (small, kept fully in memory at search time)
    title_post: dict[str, list[int]] = defaultdict(list)
    title_len = np.zeros(n_docs, dtype=np.int16)
    for doc, title in enumerate(titles):
        t_terms = analyze(title)
        title_len[doc] = len(t_terms)
        for term in set(t_terms):
            title_post[term].append(doc)
    title_index = {t: np.asarray(d, dtype=np.int32) for t, d in title_post.items()}
    with open(out / "titles.pkl", "wb") as f:
        pickle.dump({"titles": titles, "urls": urls, "title_len": title_len, "index": title_index,
                     "words": {w: c for w, c in words.items() if c >= 3}}, f, protocol=pickle.HIGHEST_PROTOCOL)

    # --- 4. document store (compressed original text for snippets)
    offsets = np.zeros(n_docs + 1, dtype=np.int64)
    raw_bytes = 0
    with open(out / "docs.bin", "wb") as f:
        for s in range(0, n_docs, BLOCK_DOCS):
            for j, text in enumerate(_read_texts(parquet_path, s, min(s + BLOCK_DOCS, n_docs))):
                i = s + j
                raw = text.encode("utf-8")
                raw_bytes += len(raw)
                comp = zlib.compress(raw, 6)
                f.write(comp)
                offsets[i + 1] = offsets[i] + len(comp)
    np.save(out / "docs_offsets.npy", offsets)

    total = time.perf_counter() - t0
    meta = {"documents": n_docs, "terms": len(terms), "avg_doclen": float(doclen.mean()),
            "total_tokens": int(doclen.sum()), "postings_bytes": offset, "raw_text_bytes": raw_bytes,
            "docstore_bytes": int(offsets[-1]), "build_seconds": round(total, 1),
            "block_seconds": round(t_blocks, 1), "workers": workers}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    log(f"Done in {total:.0f}s: {meta['total_tokens']:,} tokens, postings {offset / 1e6:.0f} MB "
        f"(raw text {raw_bytes / 1e6:.0f} MB)")
    return meta
