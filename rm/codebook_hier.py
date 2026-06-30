"""Two-level (hierarchical) VQ codebook for million-scale routing.

Motivation
----------
The flat codebook (codebook.py) routes a query to ``n_probes`` buckets out of
``K`` and reranks every item in them. As ``N`` grows the heuristic K scales as
~2*sqrt(N) while ``n_probes`` is held near 5% of K, so the number of reranked
candidates grows roughly linearly with N. Under tiered residency every candidate
is a cold read, so latency degrades with scale (measured: ~6.6k candidates at
100K -> ~50k at 1M).

A two-level codebook bounds the reranked set instead. Level-0 is a coarse
quantizer (``Kc`` regions); within each region a level-1 quantizer splits items
into fine buckets. A query routes to the top ``p_coarse`` regions, then to the
top ``p_fine`` fine buckets *among those regions*, and reranks only those.
Candidate count is ~``p_fine`` * mean_fine_bucket and stays flat as N grows
(adding items deepens regions, not the probe set). This is the IVF analogue of
replacing a flat coarse quantizer with a multi-level one (inverted multi-index),
adapted to the tiered hot/cold split: only centroids + the fine-bucket item-id
index live in RAM; embeddings stay cold.

State that lives in RAM (hot tier):
  coarse_centroids  (Kc, d)
  fine_centroids    (Kf, d)            global fine ids 0..Kf-1
  fine_region       (Kf,)             coarse id owning each fine centroid
  region_fine       {coarse: [fine ids]}
  buckets           {fine id: [item_id, ...]}
"""
import math
import numpy as np
from typing import Dict, List, Optional, Tuple


class HierCodebook:
    TARGET_OCCUPANCY = 128   # items per fine bucket, held constant so the reranked count is flat in N
    FINE_PROBES = 32         # constant fine-probe budget; reranked candidates ~ FINE_PROBES * TARGET_OCCUPANCY

    def __init__(self, dim: int = 384, seed: int = 42):
        self.dim = dim
        self.seed = seed
        self.coarse_centroids: Optional[np.ndarray] = None   # (Kc, d)
        self.fine_centroids: Optional[np.ndarray] = None      # (Kf, d)
        self.fine_region: Optional[np.ndarray] = None         # (Kf,) int
        self.region_fine: Dict[int, List[int]] = {}
        self.buckets: Dict[int, List[str]] = {}
        self._fitted = False

    # ── geometry helpers ────────────────────────────────────────────────
    @property
    def Kc(self) -> int:
        return 0 if self.coarse_centroids is None else self.coarse_centroids.shape[0]

    @property
    def Kf(self) -> int:
        return 0 if self.fine_centroids is None else self.fine_centroids.shape[0]

    @property
    def fitted(self) -> bool:
        return self._fitted and self.fine_centroids is not None

    @staticmethod
    def default_geometry(n: int) -> Tuple[int, int]:
        """Pick (Kc, total Kf) for N items.

        Fine buckets grow ~linearly with N (Kf = ceil(N / TARGET_OCCUPANCY)) so
        mean bucket occupancy stays constant; the coarse layer is ~sqrt(Kf)
        regions. Constant occupancy is what keeps the reranked candidate count
        flat as N grows -- adding items deepens the region tree, not the probe
        set. (An earlier 2*sqrt(N) rule made Kf grow as sqrt(N); combined with a
        p_fine set to a fraction of Kf, the reranked count collapsed to ~5% of N
        -- the flat pathology this codebook exists to remove. See default_probes.)
        """
        kf = max(4, int(math.ceil(n / HierCodebook.TARGET_OCCUPANCY)))
        kc = max(2, int(round(math.sqrt(kf))))
        return kc, kf

    @staticmethod
    def default_probes(kc: int, kf: int) -> Tuple[int, int]:
        """Coarse/fine probe counts.

        p_fine is a CONSTANT, not a fraction of Kf: the reranked set is
        p_fine * mean_occupancy, so constant p_fine with constant occupancy
        gives a candidate count that does not grow with N. p_coarse is generous
        -- it only widens the fine-bucket selection pool (better recall) and does
        NOT add to the reranked count, so raising it is cheap.
        """
        p_coarse = max(8, int(math.ceil(kc * 0.25)))
        p_fine = max(8, min(HierCodebook.FINE_PROBES, kf))
        return p_coarse, p_fine

    @staticmethod
    def _normalize(mat: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        return (mat / np.maximum(norms, 1e-10)).astype(np.float32)

    # ── fit ──────────────────────────────────────────────────────────────
    def fit(self, embeddings: np.ndarray, item_ids: List[str],
            k_coarse: Optional[int] = None, k_fine: Optional[int] = None) -> None:
        """Fit a two-level codebook. ``k_fine`` is the TOTAL fine bucket budget,
        distributed across coarse regions in proportion to region population."""
        from sklearn.cluster import MiniBatchKMeans
        n = embeddings.shape[0]
        if n == 0:
            return
        kc, kf = self.default_geometry(n)
        if k_coarse:
            kc = min(k_coarse, n)
        if k_fine:
            kf = min(k_fine, n)
        kc = max(2, min(kc, n))

        # level 0: coarse regions
        km0 = MiniBatchKMeans(n_clusters=kc, random_state=self.seed,
                              batch_size=min(1024, n), n_init=3)
        coarse_labels = km0.fit_predict(embeddings)
        self.coarse_centroids = self._normalize(km0.cluster_centers_)

        # distribute the fine budget across regions by population (>=1 each)
        region_pop = np.bincount(coarse_labels, minlength=kc)
        fine_alloc = np.maximum(1, np.round(kf * region_pop / max(n, 1)).astype(int))
        # cap each region's fine count by its population
        fine_alloc = np.minimum(fine_alloc, np.maximum(region_pop, 1))

        fine_centroids: List[np.ndarray] = []
        self.fine_region = None
        fine_region: List[int] = []
        self.region_fine = {}
        self.buckets = {}
        gid = 0
        for c in range(kc):
            idx = np.flatnonzero(coarse_labels == c)
            if len(idx) == 0:
                self.region_fine[c] = []
                continue
            kfc = int(min(fine_alloc[c], len(idx)))
            sub = embeddings[idx]
            if kfc <= 1:
                centers = sub.mean(axis=0, keepdims=True)
                sub_labels = np.zeros(len(idx), dtype=int)
            else:
                km1 = MiniBatchKMeans(n_clusters=kfc, random_state=self.seed,
                                      batch_size=min(1024, len(idx)), n_init=3)
                sub_labels = km1.fit_predict(sub)
                centers = km1.cluster_centers_
            centers = self._normalize(centers)
            local_to_global = {}
            for local in range(centers.shape[0]):
                fine_centroids.append(centers[local])
                fine_region.append(c)
                local_to_global[local] = gid
                self.buckets[gid] = []
                gid += 1
            self.region_fine[c] = [local_to_global[l] for l in range(centers.shape[0])]
            for j, local in zip(idx, sub_labels):
                self.buckets[local_to_global[int(local)]].append(item_ids[int(j)])

        self.fine_centroids = np.asarray(fine_centroids, dtype=np.float32)
        self.fine_region = np.asarray(fine_region, dtype=np.int32)
        self._fitted = True

    # ── routing ──────────────────────────────────────────────────────────
    def top_fine_buckets(self, x: np.ndarray, p_coarse: int, p_fine: int) -> List[int]:
        """Return up to ``p_fine`` global fine-bucket ids reachable from the top
        ``p_coarse`` coarse regions, ranked by fine-centroid similarity."""
        if not self.fitted:
            return []
        cdots = x @ self.coarse_centroids.T
        pc = min(p_coarse, self.Kc)
        top_regions = np.argsort(cdots)[-pc:][::-1]
        cand_fine: List[int] = []
        for c in top_regions:
            cand_fine.extend(self.region_fine.get(int(c), []))
        if not cand_fine:
            return []
        cand_fine_arr = np.asarray(cand_fine, dtype=np.int64)
        fdots = self.fine_centroids[cand_fine_arr] @ x
        pf = min(p_fine, len(cand_fine_arr))
        order = np.argsort(fdots)[-pf:][::-1]
        return [int(cand_fine_arr[o]) for o in order]

    def get_bucket_items(self, fine_id: int) -> List[str]:
        return self.buckets.get(int(fine_id), [])

    # ── persistence ───────────────────────────────────────────────────────
    def get_state(self) -> Dict:
        return {
            "coarse_centroids": self.coarse_centroids,
            "fine_centroids": self.fine_centroids,
            "fine_region": self.fine_region,
            "region_fine": {int(k): v for k, v in self.region_fine.items()},
            "buckets": {int(k): v for k, v in self.buckets.items()},
        }

    @classmethod
    def from_state(cls, state: Dict, dim: int, seed: int = 42) -> "HierCodebook":
        cb = cls(dim=dim, seed=seed)
        cb.coarse_centroids = np.asarray(state["coarse_centroids"], dtype=np.float32)
        cb.fine_centroids = np.asarray(state["fine_centroids"], dtype=np.float32)
        cb.fine_region = np.asarray(state["fine_region"], dtype=np.int32)
        cb.region_fine = {int(k): list(v) for k, v in state["region_fine"].items()}
        cb.buckets = {int(k): list(v) for k, v in state["buckets"].items()}
        cb._fitted = True
        return cb
