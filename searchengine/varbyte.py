"""
Variable-byte (varbyte) compression for lists of integers, vectorised with NumPy.

Postings lists are long lists of increasing numbers: document ids 3, 7, 8, 20, ...
  1. DELTA (gap) encoding: store the differences 3, 4, 1, 12. The gaps are small numbers.
  2. VARBYTE: a small number takes 1 byte instead of 4 or 8. Each byte carries 7 bits of the
     number; the top bit (0x80) marks the LAST byte of a number.
         5      -> [0x85]                    (1 byte)
         300    -> [0x2C, 0x82]              (2 bytes: 300 = 44 + 2*128)
Together these shrink the index several times. All loops run inside NumPy (no Python loop
per number), so decoding millions of numbers takes milliseconds.
"""
import numpy as np


def encode(values) -> bytes:
    v = np.asarray(values, dtype=np.int64)
    if v.size == 0:
        return b""
    if v.min() < 0:
        raise ValueError("varbyte can only encode non-negative integers")
    nbytes = 1 + sum((v >= (1 << (7 * k))).astype(np.int64) for k in range(1, 9))
    starts = np.cumsum(nbytes) - nbytes
    out = np.zeros(int(nbytes.sum()), dtype=np.uint8)
    for k in range(int(nbytes.max())):
        m = nbytes > k
        out[starts[m] + k] = (v[m] >> (7 * k)) & 0x7F
    out[starts + nbytes - 1] |= 0x80               # flag the last byte of every number
    return out.tobytes()


def decode(data) -> np.ndarray:
    b = np.frombuffer(data, dtype=np.uint8)
    if b.size == 0:
        return np.zeros(0, dtype=np.int64)
    ends = np.flatnonzero(b & 0x80)
    starts = np.empty_like(ends)
    starts[0] = 0
    starts[1:] = ends[:-1] + 1
    number_of_byte = np.repeat(np.arange(ends.size), ends - starts + 1)
    shift = 7 * (np.arange(b.size) - starts[number_of_byte])
    parts = (b & 0x7F).astype(np.int64) << shift
    return np.add.reduceat(parts, starts)


def encode_gaps(sorted_values) -> bytes:
    """Delta + varbyte for an increasing list."""
    v = np.asarray(sorted_values, dtype=np.int64)
    if v.size == 0:
        return b""
    return encode(np.diff(v, prepend=0))


def decode_gaps(data) -> np.ndarray:
    return np.cumsum(decode(data))
