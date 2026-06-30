"""Tiered retrieval over a two-level (hierarchical) codebook.

Same hot/cold split as TieredL1Retriever: centroids + fine-bucket item-id index
in RAM, embeddings cold. The only change is routing — query goes to top coarse
regions, then top fine buckets within them — which bounds the candidate set (and
therefore the cold read) as N grows.

Instrumentation mirrors TieredL1Retriever (last_fetch_us, last_n_candidates) so
the two systems are directly comparable in the benchmark harness.
"""
import time
import numpy as np
from typing import List

from .retrieval import RetrievalResult, L1Result
from .codebook_hier import HierCodebook


class TieredHierRetriever:
    def __init__(self, codebook: HierCodebook, storage, p_coarse: int = 4,
                 p_fine: int = 32, top_k: int = 10, score_threshold: float = 0.0):
        self.codebook = codebook
        self.storage = storage
        self.p_coarse = p_coarse
        self.p_fine = p_fine
        self.top_k = top_k
        self.score_threshold = score_threshold
        self.last_n_candidates = 0
        self.last_fetch_us = 0.0

    def query(self, query_embedding: np.ndarray) -> L1Result:
        if not self.codebook.fitted:
            return L1Result(results=[], confidence=0.0, margin=0.0, top_centroid=-1)

        fine_ids = self.codebook.top_fine_buckets(
            query_embedding, self.p_coarse, self.p_fine)
        if not fine_ids:
            return L1Result(results=[], confidence=0.0, margin=0.0, top_centroid=-1)

        cand_ids: List[str] = []
        cid_of = {}
        for fid in fine_ids:
            for iid in self.codebook.get_bucket_items(fid):
                cand_ids.append(iid)
                cid_of.setdefault(iid, fid)
        self.last_n_candidates = len(cand_ids)
        if not cand_ids:
            return L1Result(results=[], confidence=0.0, margin=0.0, top_centroid=fine_ids[0])

        t0 = time.perf_counter()
        fetched_ids, embs = self.storage.get_embeddings_for(cand_ids)
        self.last_fetch_us = (time.perf_counter() - t0) * 1e6
        if len(fetched_ids) == 0:
            return L1Result(results=[], confidence=0.0, margin=0.0, top_centroid=fine_ids[0])

        scores = embs @ query_embedding
        order = np.argsort(scores)[::-1][:self.top_k]
        results = []
        for j in order:
            s = float(scores[j])
            if s >= self.score_threshold:
                iid = fetched_ids[j]
                results.append(RetrievalResult(
                    item_id=iid, text="", score=s, centroid_id=cid_of.get(iid, -1)))
        return L1Result(results=results, confidence=0.0, margin=0.0,
                        top_centroid=fine_ids[0])
