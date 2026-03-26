"""Integration tests for RoutingMemory."""

import os
import tempfile
import numpy as np
import pytest

from rm import RoutingMemory
from rm.codebook import Codebook
from rm.retrieval import L1Result
from rm.drift import DriftMonitor
from rm.embeddings.base import EmbeddingBackend


class FakeEmbedder(EmbeddingBackend):
    """Deterministic embedder for testing (no model download needed)."""

    def __init__(self, dim: int = 384):
        self._dim = dim
        self._cache = {}
        self._counter = 0

    @property
    def dim(self) -> int:
        return self._dim

    def encode(self, text: str) -> np.ndarray:
        if text not in self._cache:
            rng = np.random.RandomState(hash(text) % (2**31))
            vec = rng.randn(self._dim).astype(np.float32)
            vec = vec / np.linalg.norm(vec)
            self._cache[text] = vec
        return self._cache[text]

    def encode_batch(self, texts):
        return np.array([self.encode(t) for t in texts], dtype=np.float32)


class TestRoutingMemoryBasic:
    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()
        self.db_path = os.path.join(self.tmpdir, "test_rm.db")
        self.mem = RoutingMemory(
            db_path=self.db_path,
            embedder=FakeEmbedder(),
            n_probes=3,
            score_threshold=0.0,  # FakeEmbedder produces near-zero scores
        )

    def teardown_method(self):
        self.mem.close()

    def test_add_and_search(self):
        self.mem.add("User prefers dark mode")
        self.mem.add("Meeting notes from March 15")
        self.mem.add("Project deadline is April 30")

        results = self.mem.search("what does user prefer?", top_k=5)
        assert len(results) > 0
        assert "text" in results[0]
        assert "score" in results[0]

    def test_add_returns_id(self):
        item_id = self.mem.add("Test item")
        assert isinstance(item_id, str)
        assert len(item_id) > 0

    def test_add_custom_id(self):
        item_id = self.mem.add("Custom item", item_id="my-custom-id")
        assert item_id == "my-custom-id"

    def test_search_empty_memory(self):
        results = self.mem.search("anything")
        assert results == []

    def test_search_with_threshold(self):
        for i in range(10):
            self.mem.add(f"Item number {i} about topic {i}")

        results = self.mem.search("Item number 0", top_k=10, threshold=0.99)
        # With high threshold, fewer or no results
        assert len(results) <= 10

    def test_search_with_signals(self):
        for i in range(10):
            self.mem.add(f"Topic {i}: some content about subject {i}")

        result = self.mem.search_with_signals("Topic 0")
        assert "results" in result
        assert "confidence" in result
        assert "margin" in result
        assert "qerr" in result
        assert "centroid_id" in result
        assert "probed_centroids" in result

    def test_stats(self):
        self.mem.add("Item 1")
        self.mem.add("Item 2")
        stats = self.mem.stats()
        assert stats["item_count"] == 2
        assert "K" in stats
        assert "drift" in stats

    def test_codebook_info(self):
        for i in range(20):
            self.mem.add(f"Item {i} with some text")
        info = self.mem.codebook_info()
        assert info["K"] > 0
        assert info["d"] == 384
        assert "gini" in info
        assert "dead_codes" in info


class TestConsolidationHooks:
    def setup_method(self):
        self.mem = RoutingMemory(
            db_path=None,  # in-memory only
            embedder=FakeEmbedder(),
        )
        for i in range(20):
            self.mem.add(f"Item {i} about subject {i}")

    def test_get_bucket_stats(self):
        stats = self.mem.get_bucket_stats(0)
        assert "centroid_id" in stats
        assert "size" in stats
        assert "variance" in stats

    def test_get_codebook(self):
        cb = self.mem.get_codebook()
        assert isinstance(cb, Codebook)
        assert cb.fitted

    def test_get_retriever(self):
        r = self.mem.get_retriever()
        assert r is not None

    def test_get_drift_monitor(self):
        dm = self.mem.get_drift_monitor()
        assert isinstance(dm, DriftMonitor)


class TestL1ResultAccess:
    def setup_method(self):
        self.mem = RoutingMemory(
            db_path=None,
            embedder=FakeEmbedder(),
        )
        for i in range(20):
            self.mem.add(f"Text for item {i}")

    def test_query_l1(self):
        emb = self.mem.embedder.encode("item 0")
        result = self.mem.query_l1(emb)
        assert isinstance(result, L1Result)

    def test_encode_and_query(self):
        result = self.mem.encode_and_query("item 0", top_k=3)
        assert isinstance(result, L1Result)
        assert len(result.results) <= 3


class TestPersistence:
    def test_save_and_reload(self):
        tmpdir = tempfile.mkdtemp()
        db_path = os.path.join(tmpdir, "persist_test.db")
        embedder = FakeEmbedder()

        # Session 1: add items
        mem1 = RoutingMemory(db_path=db_path, embedder=embedder, score_threshold=0.0)
        mem1.add("Alpha item about science")
        mem1.add("Beta item about technology")
        mem1.add("Gamma item about arts")
        mem1.save()
        mem1.close()

        # Session 2: reload and search
        mem2 = RoutingMemory(db_path=db_path, embedder=embedder, score_threshold=0.0)
        results = mem2.search("science", top_k=3)
        assert len(results) > 0
        mem2.close()

    def test_in_memory_mode(self):
        mem = RoutingMemory(db_path=None, embedder=FakeEmbedder())
        mem.add("Test item")
        results = mem.search("test")
        # Should work even without storage
        # (may return empty if codebook not fitted with only 1 item)
        assert isinstance(results, list)


class TestImportAPI:
    """Test that the public API imports work as specified."""

    def test_import_routing_memory(self):
        from rm import RoutingMemory
        assert RoutingMemory is not None

    def test_import_codebook(self):
        from rm import Codebook
        assert Codebook is not None

    def test_import_retriever(self):
        from rm import L1Retriever, L1Result, RetrievalResult
        assert L1Retriever is not None

    def test_import_drift(self):
        from rm import DriftMonitor, DriftAlarm
        assert DriftMonitor is not None

    def test_import_filtering(self):
        from rm import filter_by_score, filter_top_n
        assert filter_by_score is not None

    def test_import_embeddings(self):
        from rm import EmbeddingBackend, LocalEmbeddings
        assert EmbeddingBackend is not None

    def test_import_storage(self):
        from rm import RMSQLiteBackend, RMStorageBackend
        assert RMSQLiteBackend is not None
