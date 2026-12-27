"""Keyword ranking and rank fusion, shared by the app's search and the retrieval benchmark."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Hashable, Sequence
from typing import TypeVar

Item = TypeVar("Item", bound=Hashable)

DEPTH = 50  # candidates taken from each ranking before fusion
RRF_K = 60  # the constant from the original reciprocal rank fusion paper; not tuned

_WORD = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _WORD.findall(text.lower())


class BM25:
    def __init__(self, texts: Sequence[str], k1: float = 1.5, b: float = 0.75):
        self.counts = [Counter(tokenize(text)) for text in texts]
        lengths = [sum(count.values()) for count in self.counts]
        average = sum(lengths) / len(lengths) if any(lengths) else 1.0
        self.norms = [k1 * (1 - b + b * length / average) for length in lengths]
        frequency = Counter(word for count in self.counts for word in count)
        self.idf = {word: math.log(1 + (len(texts) - n + 0.5) / (n + 0.5)) for word, n in frequency.items()}
        self.k1 = k1

    def rank(self, query: str, depth: int = DEPTH) -> list[int]:
        """Positions of the best-matching texts; texts sharing no word with the query are left out."""

        words = [word for word in tokenize(query) if word in self.idf]
        scores = [sum(self.idf[w] * count[w] * (self.k1 + 1) / (count[w] + norm) for w in words if w in count)
                  for count, norm in zip(self.counts, self.norms)]
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        return [i for i in order[:depth] if scores[i] > 0]


def fuse(rankings: Sequence[Sequence[Item]], depth: int = DEPTH) -> list[Item]:
    """Reciprocal rank fusion; ties go to the item that appears first in the earlier ranking."""

    scores: dict[Item, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1 / (RRF_K + rank)
    return sorted(scores, key=lambda item: -scores[item])[:depth]
