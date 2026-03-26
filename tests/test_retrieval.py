"""Tests for multi-probe retrieval."""

import numpy as np
import pytest

from rm.codebook import Codebook
from rm.retrieval import L1Retriever, L1Result, RetrievalResult
from rm.filtering import filter_by_score, filter_top_n


def _random_embeddings(n: int, dim: int = 384, seed: int = 42) -> np.ndarray:
    rng = np.random.RandomState(seed)
    embs = rng.randn(n, dim).astype(np.float32)
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    return embs / norms


class TestRetrieval:
    def setup_method(self):
        self.cb = Codebook(dim=384)
        self.embs = _random_embeddings(50)
        self.ids = [f"item_{i}" for i in range(50)]
        self.texts = [f"Text for item {i}" for i in range(50)]
        self.cb.fit(self.embs, self.ids)

        self.retriever = L1Retriever(self.cb, n_probes=3, top_k=5)
        for i in range(50):
            self.retriever.register_item(self.ids[i], self.texts[i], self.embs[i])

    def test_basic_retrieval(self):
        result = self.retriever.query(self.embs[0])
        assert isinstance(result, L1Result)
        assert result.confidence > 0
        assert len(result.results) > 0
        assert result.results[0].item_id in self.ids

    def test_returns_retrieval_results(self):
        result = self.retriever.query(self.embs[5])
        for r in result.results:
            assert isinstance(r, RetrievalResult)
            assert r.score > 0
            assert r.text != ""

    def test_top_k_limit(self):
        retriever = L1Retriever(self.cb, n_probes=5, top_k=3)
        for i in range(50):
            retriever.register_item(self.ids[i], self.texts[i], self.embs[i])
        result = retriever.query(self.embs[0])
        assert len(result.results) <= 3

    def test_confidence_and_margin(self):
        result = self.retriever.query(self.embs[0])
        assert 0 < result.confidence <= 1.0
        assert result.margin >= 0
        assert result.top_centroid >= 0

    def test_unfitted_returns_empty(self):
        cb2 = Codebook(dim=384)
        r = L1Retriever(cb2, n_probes=3)
        result = r.query(_random_embeddings(1)[0])
        assert len(result.results) == 0
        assert result.confidence == 0.0

    def test_score_ordering(self):
        result = self.retriever.query(self.embs[0])
        scores = [r.score for r in result.results]
        assert scores == sorted(scores, reverse=True)


class TestFiltering:
    def test_filter_by_score(self):
        results = [
            RetrievalResult("a", "text a", 0.9, 0),
            RetrievalResult("b", "text b", 0.5, 1),
            RetrievalResult("c", "text c", 0.3, 2),
        ]
        filtered = filter_by_score(results, tau=0.5)
        assert len(filtered) == 2
        assert all(r.score >= 0.5 for r in filtered)

    def test_filter_top_n(self):
        results = [
            RetrievalResult("a", "text a", 0.5, 0),
            RetrievalResult("b", "text b", 0.9, 1),
            RetrievalResult("c", "text c", 0.7, 2),
        ]
        top2 = filter_top_n(results, n=2)
        assert len(top2) == 2
        assert top2[0].score >= top2[1].score

    def test_filter_empty_list(self):
        assert filter_by_score([], tau=0.5) == []
        assert filter_top_n([], n=3) == []
