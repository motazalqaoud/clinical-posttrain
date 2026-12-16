"""Near-duplicate detection with MinHash and locality-sensitive hashing.

Exact deduplication misses the same abstract with small edits (a corrected erratum, a
reprint in another journal, whitespace or punctuation changes). MinHash estimates the
Jaccard similarity of two documents' word 5-gram sets from short signatures; LSH finds
candidate pairs without comparing every pair.

Signature: 128 values, split into 16 bands of 8. Two documents become candidates when
any band matches, which happens with probability 1 - (1 - J^8)^16: about 0.5 at
Jaccard 0.7 and above 0.99 at 0.85. A candidate is a duplicate only when the signatures
agree on at least ``threshold`` of their values (estimated Jaccard), so chance band
collisions do not remove anything.

The first document seen is kept; later near-copies are dropped and counted.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

from clinical_posttrain.data.contamination import normalise

MASK32 = np.uint64(0xFFFFFFFF)


def shingle_hashes(text: str, k: int = 5) -> np.ndarray:
    """64-bit hashes of the document's word k-grams (normalised words)."""
    words = normalise(text)
    if len(words) < k:
        grams = [" ".join(words)] if words else []
    else:
        grams = [" ".join(words[i : i + k]) for i in range(len(words) - k + 1)]
    hashes = [
        int.from_bytes(hashlib.blake2b(g.encode(), digest_size=8).digest(), "little")
        for g in set(grams)
    ]
    return np.array(hashes, dtype=np.uint64)


@dataclass
class MinHasher:
    num_perm: int = 128
    bands: int = 16
    seed: int = 0

    def __post_init__(self) -> None:
        if self.num_perm % self.bands:
            raise ValueError("num_perm must be a multiple of bands")
        rng = np.random.default_rng(self.seed)
        # Multiply-shift hashing: odd 64-bit multipliers, keep the high 32 bits.
        self.a = rng.integers(1, 2**63, self.num_perm, dtype=np.uint64) | np.uint64(1)
        self.b = rng.integers(0, 2**63, self.num_perm, dtype=np.uint64)

    @property
    def rows(self) -> int:
        return self.num_perm // self.bands

    def signature(self, text: str) -> np.ndarray:
        h = shingle_hashes(text)
        if h.size == 0:
            return np.full(self.num_perm, 0xFFFFFFFF, dtype=np.uint32)
        with np.errstate(over="ignore"):
            mixed = (h[:, None] * self.a[None, :] + self.b[None, :]) >> np.uint64(32)
        return (mixed & MASK32).min(axis=0).astype(np.uint32)


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Estimated Jaccard similarity: share of equal signature values."""
    return float(np.mean(a == b))


@dataclass
class NearDedup:
    """Streaming near-duplicate filter: ``seen(text)`` is True for a near-copy of an
    earlier kept document."""

    threshold: float = 0.8
    hasher: MinHasher = field(default_factory=MinHasher)
    _buckets: list[dict[bytes, int]] = field(default_factory=list)
    _sigs: list[np.ndarray] = field(default_factory=list)
    candidates: int = 0

    def __post_init__(self) -> None:
        self._buckets = [{} for _ in range(self.hasher.bands)]

    def seen(self, text: str) -> bool:
        sig = self.hasher.signature(text)
        r = self.hasher.rows
        keys = [sig[i * r : (i + 1) * r].tobytes() for i in range(self.hasher.bands)]
        checked: set[int] = set()
        for band, key in enumerate(keys):
            j = self._buckets[band].get(key)
            if j is None or j in checked:
                continue
            checked.add(j)
            self.candidates += 1
            if similarity(sig, self._sigs[j]) >= self.threshold:
                return True
        idx = len(self._sigs)
        self._sigs.append(sig)
        for band, key in enumerate(keys):
            self._buckets[band].setdefault(key, idx)
        return False
