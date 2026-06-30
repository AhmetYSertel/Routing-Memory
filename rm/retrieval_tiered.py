"""Tiered multi-probe retrieval.

Hot tier (RAM):  codebook centroids (K x d) + per-bucket item_id lists (routing).
Cold tier (disk): full item embeddings, fetched on demand.

Query path:
  1. Compare query against K centroids in RAM -> top-n probed buckets.
  2. Collect candidate item_ids from those buckets (RAM, no embeddings).
  3. Batch-fetch ONLY those candidates' embeddings from cold storage.
  4. Rerank by dot product; apply score threshold.

Contrast with L1Retriever, which keeps every embedding resident in RAM.
The recall is identical (same embeddings reranked); only the residency
and therefore the RAM footprint / latency profile differ.
"""

import numpy as np
from dataclasses import dataclass
from typing import List

from .codebook import Codebook
from .retrieval import RetrievalResult, L1Result


class TieredL1Retriever:
    """Multi-probe retrieval with cold-tier embedding fetch."""

    def __init__(self, codebook: Codebook, storage, n_probes: int = 3,
                 top_k: int = 5, score_threshold: float = 0.3):
        self.codebook = codebook
        self.storage = storage          # must expose get_embeddings_for(ids)
        self.n_probes = n_probes
        self.top_k = top_k
        self.score_threshold = score_threshold
        # Optional: lightweight text cache so results carry text without a
        # second cold read. Text is cheap relative to d*4-byte embeddings.
        self._text: dict = {}
        # instrumentation
        self.last_n_candidates = 0
        self.last_fetch_us = 0.0

    def register_text(self, item_id: str, text: str) -> None:
        self._text[item_id] = text

    def query(self, query_embedding: np.ndarray) -> L1Result:
        import time
        if not self.codebook.fitted:
            return L1Result(results=[], confidence=0.0, margin=0.0, top_centroid=-1)

        conf = self.codebook.conf(query_embedding)
        margin = self.codebook.margin(query_embedding)
        top_centroids = self.codebook.top_centroids(query_embedding, self.n_probes)
        if not top_centroids:
            return L1Result(results=[], confidence=conf, margin=margin, top_centroid=-1)

        # 1) gather candidate ids from probed buckets (RAM only)
        cand_ids: List[str] = []
        cand_cid: List[int] = []
        for cid in top_centroids:
            bucket = self.codebook.get_bucket_items(cid)
            for iid in bucket.item_ids:
                cand_ids.append(iid)
                cand_cid.append(cid)
        self.last_n_candidates = len(cand_ids)
        if not cand_ids:
            return L1Result(results=[], confidence=conf, margin=margin,
                            top_centroid=top_centroids[0])

        # 2) COLD FETCH: only these candidates' embeddings
        t0 = time.perf_counter()
        fetched_ids, embs = self.storage.get_embeddings_for(cand_ids)
        self.last_fetch_us = (time.perf_counter() - t0) * 1e6

        if len(fetched_ids) == 0:
            return L1Result(results=[], confidence=conf, margin=margin,
                            top_centroid=top_centroids[0])

        # map id -> centroid for result annotation
        cid_of = {}
        for iid, c in zip(cand_ids, cand_cid):
            cid_of.setdefault(iid, c)

        # 3) rerank
        scores = embs @ query_embedding            # (M,)
        order = np.argsort(scores)[::-1][:self.top_k]

        results = []
        for j in order:
            s = float(scores[j])
            if s >= self.score_threshold:
                iid = fetched_ids[j]
                results.append(RetrievalResult(
                    item_id=iid,
                    text=self._text.get(iid, ""),
                    score=s,
                    centroid_id=cid_of.get(iid, -1),
                ))

        return L1Result(results=results, confidence=conf, margin=margin,
                        top_centroid=top_centroids[0])
