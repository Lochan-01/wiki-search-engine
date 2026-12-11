"""Build the index.   python scripts/build_index.py [--limit N] [--workers W]"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from searchengine.indexer import build_index  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "simplewiki.parquet"))
    ap.add_argument("--out", default=str(ROOT / "index"))
    ap.add_argument("--limit", type=int, default=None, help="index only the first N articles")
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    build_index(a.data, a.out, workers=a.workers, limit=a.limit)
