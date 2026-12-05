"""BM25 retrieval over the PubMedQA abstract corpus."""
from __future__ import annotations

import re
from functools import lru_cache

from rank_bm25 import BM25Okapi

from .data import corpus

STOP = set("a an the of in on for to and or with by is are was were be been at as from that "
           "this it its do does did can may not no than versus vs".split())


def tok(s: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP]


class BM25:
    def __init__(self):
        self.docs = corpus()
        self.ids = list(self.docs)
        self.bm = BM25Okapi([tok(self.docs[i]) for i in self.ids])

    def search(self, query: str, k: int = 3) -> list[dict]:
        sc = self.bm.get_scores(tok(query))
        top = sorted(range(len(sc)), key=lambda i: -sc[i])[:k]
        return [{"pmid": self.ids[i], "score": float(sc[i]), "abstract": self.docs[self.ids[i]]}
                for i in top]


@lru_cache(maxsize=1)
def get_index() -> BM25:
    return BM25()
