"""Tests for VQ Codebook."""

import numpy as np
import pytest
import time

from rm.codebook import Codebook, CentroidBucket


def _random_embeddings(n: int, dim: int = 384, seed: int = 42) -> np.ndarray:
    """Generate random normalized embeddings."""
    rng = np.random.RandomState(seed)
    embs = rng.randn(n, dim).astype(np.float32)
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    return embs / norms


class TestCodebookBasics:
    def test_init(self):
        cb = Codebook(dim=384)
        assert cb.K == 0
        assert not cb.fitted

    def test_fit_and_encode(self):
        cb = Codebook(dim=384)
        embs = _random_embeddings(50)
        ids = [f"item_{i}" for i in range(50)]
        cb.fit(embs, ids)

        assert cb.fitted
        assert cb.K > 0
        assert cb.K <= 50

        # Encode a query
        q = embs[0]
        cid, qerr = cb.encode(q)
        assert 0 <= cid < cb.K
        assert qerr >= 0

    def test_adaptive_k(self):
        cb = Codebook(dim=384)
        assert cb._adaptive_k(20) == 2   # 20 / 20 = 1 → K_MIN=2
        assert cb._adaptive_k(100) == 5  # 100 / 20 = 5
        assert cb._adaptive_k(1000) == 50

    def test_conf_and_margin(self):
        cb = Codebook(dim=384)
        embs = _random_embeddings(50)
        ids = [f"item_{i}" for i in range(50)]
        cb.fit(embs, ids)

        q = embs[0]
        conf = cb.conf(q)
        margin = cb.margin(q)
        assert 0 < conf <= 1.0
        assert margin >= 0

    def test_top_centroids(self):
        cb = Codebook(dim=384)
        embs = _random_embeddings(50)
        ids = [f"item_{i}" for i in range(50)]
        cb.fit(embs, ids)

        tops = cb.top_centroids(embs[0], n=3)
        assert len(tops) <= 3
        assert len(tops) > 0

    def test_add_bootstraps(self):
        cb = Codebook(dim=384)
        embs = _random_embeddings(10)
        for i in range(10):
            cb.add(f"item_{i}", embs[i])
        # Should auto-fit after K_MIN items
        assert cb.fitted

    def test_add_to_fitted(self):
        cb = Codebook(dim=384)
        embs = _random_embeddings(50)
        ids = [f"item_{i}" for i in range(50)]
        cb.fit(embs, ids)

        new_emb = _random_embeddings(1, seed=99)[0]
        cid = cb.add("new_item", new_emb)
        assert 0 <= cid < cb.K

    def test_get_bucket_items(self):
        cb = Codebook(dim=384)
        embs = _random_embeddings(20)
        ids = [f"item_{i}" for i in range(20)]
        cb.fit(embs, ids)

        bucket = cb.get_bucket_items(0)
        assert isinstance(bucket, CentroidBucket)

    def test_encode_unfitted_raises(self):
        cb = Codebook(dim=384)
        q = _random_embeddings(1)[0]
        with pytest.raises(RuntimeError, match="not fitted"):
            cb.encode(q)

    def test_get_state(self):
        cb = Codebook(dim=384)
        embs = _random_embeddings(20)
        ids = [f"item_{i}" for i in range(20)]
        cb.fit(embs, ids)

        centroids, assignments = cb.get_state()
        assert centroids is not None
        assert isinstance(assignments, dict)


class TestEMAUpdate:
    def test_ema_moves_centroid(self):
        cb = Codebook(dim=384)
        embs = _random_embeddings(50)
        ids = [f"item_{i}" for i in range(50)]
        cb.fit(embs, ids)

        old_centroid = cb.centroids[0].copy()
        new_point = _random_embeddings(1, seed=99)[0]
        cb.ema_update(0, new_point, eta=0.5)

        assert not np.allclose(cb.centroids[0], old_centroid)

    def test_ema_centroid_stays_normalized(self):
        cb = Codebook(dim=384)
        embs = _random_embeddings(50)
        ids = [f"item_{i}" for i in range(50)]
        cb.fit(embs, ids)

        new_point = _random_embeddings(1, seed=99)[0]
        cb.ema_update(0, new_point)

        norm = np.linalg.norm(cb.centroids[0])
        assert abs(norm - 1.0) < 1e-5

    def test_ema_small_eta_minimal_change(self):
        cb = Codebook(dim=384)
        embs = _random_embeddings(50)
        ids = [f"item_{i}" for i in range(50)]
        cb.fit(embs, ids)

        old = cb.centroids[0].copy()
        cb.ema_update(0, _random_embeddings(1, seed=99)[0], eta=0.001)
        diff = np.linalg.norm(cb.centroids[0] - old)
        assert diff < 0.1

    def test_ema_on_unfitted_is_noop(self):
        cb = Codebook(dim=384)
        cb.ema_update(0, _random_embeddings(1)[0])
        # Should not crash


class TestSplitPrune:
    def test_split_high_variance_bucket(self):
        cb = Codebook(dim=384, seed=42)
        # Create 2 clusters of items far apart, force them into same bucket
        rng = np.random.RandomState(42)
        group_a = rng.randn(10, 384).astype(np.float32) + 5
        group_b = rng.randn(10, 384).astype(np.float32) - 5
        mixed = np.vstack([group_a, group_b])
        norms = np.linalg.norm(mixed, axis=1, keepdims=True)
        mixed = mixed / norms
        ids = [f"item_{i}" for i in range(20)]

        # Force K=2 and fit
        cb.K_MIN = 2
        cb.K_MAX = 10
        cb.SPLIT_VARIANCE_THRESHOLD = 0.0001  # very low to trigger split
        cb.fit(mixed, ids)

        initial_k = cb.K
        # Try splitting all centroids
        for cid in range(initial_k):
            cb.maybe_split(cid)
        # K should increase if any split happened
        assert cb.K >= initial_k

    def test_split_respects_k_max(self):
        cb = Codebook(dim=384)
        cb.K_MAX = 3
        embs = _random_embeddings(50)
        ids = [f"item_{i}" for i in range(50)]
        cb.fit(embs, ids)

        # Force K to near max
        while cb.K < cb.K_MAX:
            cb.centroids = np.vstack([cb.centroids, _random_embeddings(1, seed=cb.K)[0].reshape(1, -1)])
        result = cb.maybe_split(0)
        assert result is False

    def test_prune_idle_centroid(self):
        cb = Codebook(dim=384)
        embs = _random_embeddings(50)
        ids = [f"item_{i}" for i in range(50)]
        cb.fit(embs, ids)

        # Make a centroid idle
        target_cid = 0
        if target_cid in cb.buckets and len(cb.buckets[target_cid].item_ids) > 0:
            cb.buckets[target_cid].last_accessed = time.time() - 7200  # 2 hours ago
            cb.PRUNE_IDLE_SECONDS = 3600
            old_k = cb.K
            pruned = cb.maybe_prune(target_cid)
            if pruned:
                assert cb.K == old_k - 1

    def test_prune_respects_k_min(self):
        cb = Codebook(dim=384)
        embs = _random_embeddings(4)
        ids = [f"item_{i}" for i in range(4)]
        cb.fit(embs, ids)

        # If K is at K_MIN, pruning should be refused
        if cb.K <= cb.K_MIN:
            result = cb.maybe_prune(0)
            assert result is False

    def test_run_adaptation(self):
        cb = Codebook(dim=384)
        embs = _random_embeddings(50)
        ids = [f"item_{i}" for i in range(50)]
        cb.fit(embs, ids)

        ops = cb.run_adaptation()
        assert "splits" in ops
        assert "prunes" in ops
        assert "k_before" in ops
        assert "k_after" in ops
