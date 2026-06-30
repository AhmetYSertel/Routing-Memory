# Routing Memory (RM)

**Lightweight long-term memory for LLM agents via vector-quantized routing.**

RM replaces brute-force dense retrieval with a VQ codebook that routes N items into K centroid buckets. Queries probe only the top-n centroids, rerank by dot product, and return results — preserving **99%+ recall** at a fraction of the latency and memory cost.

The retrieval core is, by design, a member of the IVF (inverted-file) family: the K-means codebook is the coarse quantizer, buckets are inverted lists, and `n_probes` is `nprobe`. RM's contribution is not the mechanism but its packaging into a **tiered hot/cold memory** for long-lived agents: routing state (centroids + item-id index) stays in RAM, while full embeddings live in cold storage and are fetched only for probed buckets. Measured on resident-set size, the tiered design uses **14.4× less RAM** than dense flat search (a 768× reduction in *per-item routing overhead*) while preserving retrieval accuracy exactly. See the paper in `paper_en/`.

```
pip install routing-memory
```

## Quick Start

```python
from rm import RoutingMemory

memory = RoutingMemory()

# Store memories
memory.add("User prefers dark mode for all applications")
memory.add("Meeting with Alice scheduled for March 15 at 2pm")
memory.add("Project deadline is end of Q1 2026")

# Search
results = memory.search("what are the user's UI preferences?", top_k=3)
for r in results:
    print(f"  [{r['score']:.3f}] {r['text']}")
```

## Features

| Feature | Description |
|---------|-------------|
| **VQ Codebook** | MiniBatchKMeans clustering with adaptive K = ceil(N/B_target) |
| **Multi-probe retrieval** | Query top-n centroids, collect candidates, rerank by dot product |
| **Score filtering** | Threshold-based filtering saves tokens by dropping low-relevance results |
| **Drift detection** | Rolling qerr monitoring with automatic alarm when distribution shifts |
| **Online adaptation** | EMA centroid updates, bucket splits, idle centroid pruning |
| **Persistence** | SQLite backend for durable storage across sessions |
| **Pluggable backends** | Swap embedding models or storage engines via clean interfaces |

## Architecture

```
Query ──> Encode ──> Top-n Centroids ──> Collect Candidates ──> Dot-Product Rerank ──> Filter ──> Results
                          |                                           |
                     VQ Codebook                               Score Threshold
                     (K centroids)                               (tau >= 0.3)
```

**Compression**: Each item needs only a 2-byte centroid assignment vs 384x4 = 1536 bytes for dense fp32. That's **768x compression**.

**Recall**: With n=4 probes on 5K items: R@5 = 0.9916 (99.2% of dense baseline).

## API Reference

### `RoutingMemory`

```python
RoutingMemory(
    db_path="rm_memory.db",      # SQLite path (None for in-memory)
    embedding_model="all-MiniLM-L6-v2",  # any sentence-transformers model
    n_probes=3,                  # centroids to probe per query
    score_threshold=0.3,         # minimum retrieval score
    seed=42,                     # random seed
)
```

**Methods:**

| Method | Description |
|--------|-------------|
| `add(text, item_id=None, metadata=None)` | Store a memory item, returns item ID |
| `search(query, top_k=5, threshold=None)` | Semantic search, returns list of dicts |
| `search_with_signals(query, top_k=5)` | Search with routing signals (confidence, margin, qerr) |
| `stats()` | Memory statistics (item count, K, compression, drift) |
| `codebook_info()` | Codebook details (K, dim, Gini, dead codes) |
| `save()` | Persist codebook state |
| `close()` | Close storage connection |

### Low-level Components

```python
from rm import Codebook, L1Retriever, DriftMonitor

# Direct codebook access
cb = Codebook(dim=384, seed=42)
cb.fit(embeddings, item_ids)
centroid_id, qerr = cb.encode(query_embedding)
conf = cb.conf(query_embedding)
margin = cb.margin(query_embedding)

# Retriever
retriever = L1Retriever(cb, n_probes=4, top_k=10, score_threshold=0.3)
result = retriever.query(query_embedding)  # returns L1Result

# Drift monitor
monitor = DriftMonitor()
alarm = monitor.record(qerr, margin)  # returns DriftAlarm or None
```

## Experiment Suite

RM ships with 13 reproducible experiments (7 hypothesis tests + 6 application benchmarks).

```bash
# Run all experiments
python -m rm.experiments.run_all

# Run specific experiments
python -m rm.experiments.run_all --select H1 H2 A4
```

### Results Summary

| Exp | Name | Key Metric | Result |
|-----|------|-----------|--------|
| H1 | Codebook Fundamentals | Fidelity@K=64 | 0.7415 |
| H2 | Retrieval Quality | R@5 (n=4 probes) | 0.9916 |
| H3 | Score-Based Filtering | Savings@tau=0.7 | 59.1% (R@5=0.958) |
| H4 | Adaptive K Heuristics | Best heuristic | sqrtN (lowest Gini) |
| H5 | Drift Detection | Alarm latency | 11 episodes |
| H6 | Multi-Encoder Robustness | RM/Dense ratio spread | 0.0036 |
| H7 | Storage & Latency | Per-item compression | 768x vs fp32 |
| A1 | MS-MARCO Passage Retrieval | R@5 (n=4) | 0.9585 |
| A2 | LoCoMo Conversational Memory | R@5 | 0.9934 |
| A3 | Enrichment Generalization | Delta RM | +0.053 |
| A4 | Million-Scale (1M items) | R@5 | 0.8556 |
| A5 | Pareto Frontier | RM dominant at n>=4 | 91.8% R@5 @ 2.8ms |
| A6 | Bucket Imbalance | Gini (100K, K=256) | 0.3628 |

All experiments use real embeddings (all-MiniLM-L6-v2, d=384) and seed=42.

## Project Structure

```
rm/
  rm/                     # Core package
    __init__.py
    codebook.py           # VQ codebook (MiniBatchKMeans, adaptive K)
    retrieval.py          # Multi-probe retrieval with dot-product rerank
    filtering.py          # Score-based result filtering
    drift.py              # Distribution drift detection
    memory.py             # RoutingMemory high-level API
    embeddings/           # Pluggable embedding backends
      base.py             # Abstract interface
      local.py            # sentence-transformers wrapper
    storage/              # Pluggable storage backends
      base.py             # Abstract interface
      sqlite.py           # SQLite persistence
  experiments/            # 13 reproducible experiments
    run_all.py            # Experiment runner (--select support)
    shared/               # Data generation, plotting utilities
    h1_codebook/ .. h7_storage/   # Hypothesis tests
    a1_msmarco/ .. a6_imbalance/  # Application benchmarks
  tests/                  # pytest test suite
  pyproject.toml          # Package configuration
  LICENSE                 # MIT
```

## Development

```bash
git clone https://github.com/AhmetYSertel/routing-memory.git
cd routing-memory
pip install -e ".[dev]"
pytest tests/ -v
```

## Repository layout

```
rm/
  codebook.py          VQ codebook (MiniBatchKMeans, adaptive K, online split/prune)
  retrieval.py         L1Retriever — RAM-resident multi-probe retrieval + rerank
  retrieval_tiered.py  TieredL1Retriever — cold-tier fetch: embeddings fetched
                       from storage per probed bucket, not held in RAM
  filtering.py         score-based (tau) token filtering
  drift.py             rolling-qerr drift detection
  storage/sqlite.py    SQLite backend; get_embeddings_for() is the cold-tier
                       batch-fetch primitive for tiered retrieval
  memory.py            RoutingMemory orchestration

experiments/
  tiered_bench.py      isolated-process RSS + fetch-inclusive latency + recall,
                       A/B across dense / RAM-RM / tiered-RM
  make_figures_en.py   figure generator (also copied into paper_en/)
  figures_en/          generated figures
  results/             tiered_bench_results.json (measured numbers)
  h1_*..a6_*           prior experiments (retrieval quality, robustness, scaling)

paper_en/              paper (PDF + pdfLaTeX source + figures/, Overleaf-ready)
```

### Tiered architecture (measured)

Routing state (centroids + item-id index) stays in RAM; full embeddings live in
cold SQLite and are fetched only for probed buckets. Measured at N=50K, d=384, K=512:

| System | RAM (RSS) | R@5 | p50 | p95 |
|--------|-----------|-----|-----|-----|
| Dense | 77.6 MB | 1.00 | 10.6 ms | 11.4 ms |
| RM (RAM-resident) | 111.8 MB | 1.00 | 1.3 ms | 3.1 ms |
| **RM (tiered)** | **5.4 MB** | **1.00** | **3.7 ms** | **9.6 ms** |

Cold fetch does not change recall (RAM-resident and tiered return identical R@5);
it trades ~14× RAM for a few milliseconds of per-query latency. Reproduce with
`python experiments/tiered_bench.py`.

## Citation

If you use RM in your research, please cite the RM paper:

```bibtex
@article{sertel2026rm,
  title={Routing Memory: A Tiered, Vector-Quantized Memory System for Long-Lived Language-Model Agents},
  author={Sertel, Ahmet Yigit},
  year={2026}
}
```

## License

MIT
