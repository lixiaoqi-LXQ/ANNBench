"""
Benchmark runner for ANN algorithms.
"""
import numpy as np
import time
from typing import Dict, Any, Tuple, List, Optional
from dataclasses import dataclass, asdict
import json
import os
from datetime import datetime
import pickle


@dataclass
class BenchmarkResult:
    """Container for benchmark results."""

    # Configuration
    dataset_name: str
    dataset_path: str
    algorithm_name: str
    algorithm_params: Dict[str, Any]

    # Query parameters
    k: int
    batch_size: Optional[int]  # None means all queries at once
    n_queries: int

    # Results
    recall: float
    qps: float  # Queries per second
    latency_ms: float  # Average latency in milliseconds
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float

    # Metadata
    timestamp: str
    build_time_seconds: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'BenchmarkResult':
        """Create from dictionary."""
        return cls(**data)

    def save(self, filepath: str):
        """Save to JSON file."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, filepath: str) -> 'BenchmarkResult':
        """Load from JSON file."""
        with open(filepath, 'r') as f:
            data = json.load(f)
        return cls.from_dict(data)


def run_benchmark(dataset, algorithm, k: int = 10, batch_size: Optional[int] = 1000,
                  n_queries_target: int = 10_000_000, warmup_runs: int = 2,
                  save_index: bool = False, index_dir: str = 'index',
                  verbose: bool = False) -> BenchmarkResult:
    """
    Run a benchmark for a given algorithm and dataset.

    Args:
        dataset: Dataset instance
        algorithm: Algorithm instance
        k: Number of neighbors to retrieve
        batch_size: Batch size for querying. If None or <= 0, queries all at once
        n_queries_target: Target number of queries for QPS measurement
        warmup_runs: Number of warmup runs before timing
        save_index: Whether to save the built index
        index_dir: Directory to save index files
        verbose: Enable verbose output

    Returns:
        BenchmarkResult containing all measurements
    """
    use_batching = batch_size is not None and batch_size > 0
    batch_info = f"batch_size={batch_size}" if use_batching else "batch_size=all_queries"

    print(f"\nBenchmarking {algorithm.name}")
    print(f"  k={k}, {batch_info}, n_queries_target={n_queries_target}")

    # Get dataset name from path
    dataset_name = os.path.basename(dataset.path)

    if verbose:
        print(f"    [VERBOSE] Dataset: {dataset_name}")
        print(
            f"    [VERBOSE]   n_train={dataset.n_train:,}, n_test={dataset.n_test:,}, dim={dataset.dimension}")
        print(f"    [VERBOSE]   metric={dataset.metric()}")
        print(f"    [VERBOSE] Algorithm: {algorithm.name}")
        print(f"    [VERBOSE]   params={algorithm.get_query_arguments()}")

    # Build index only if not already loaded
    build_time = None
    if algorithm._index is None:
        print("  Building index...")
        if verbose:
            print(
                f"    [VERBOSE] Building index with {dataset.train.shape[0]} vectors...")
        train_start = time.time()
        algorithm.fit(dataset.train)
        build_time = time.time() - train_start
        print(f"  Index built in {build_time:.2f}s")
    else:
        print("  Using pre-loaded index")

    # Save index if requested
    if save_index:
        index_filename = f"{algorithm.name}.bin"
        index_path = os.path.join(index_dir, index_filename)
        os.makedirs(index_dir, exist_ok=True)
        algorithm.save_index(index_path)
        print(f"  Index saved to {index_filename}")

    # Prepare queries - get repeated queries for QPS measurement
    print("  Preparing queries...")
    queries = dataset.get_queries_repeated(n_queries_target)
    ground_truth = dataset.get_neighbors_repeated(n_queries_target)
    n_queries = queries.shape[0]
    if verbose:
        print(
            f"    [VERBOSE] Prepared {n_queries:,} queries (target: {n_queries_target:,})")
        print(f"    [VERBOSE] Query shape: {queries.shape}")
        print(
            f"    [VERBOSE] Query memory: ~{queries.nbytes / 1024**2:.2f} MB")

    # Normalize queries BEFORE timing (for cosine metric)
    # This ensures normalization time is not counted in query performance
    if algorithm.metric == 'cosine':
        if verbose:
            print("  Normalizing queries for cosine similarity...")
        norms = np.linalg.norm(queries, axis=1, keepdims=True)
        queries = queries / (norms + 1e-10)

    # Warmup
    print(f"  Warming up ({warmup_runs} runs)...")
    warmup_batch_size = batch_size if use_batching else n_queries
    if verbose:
        print(
            f"    [VERBOSE] Warmup batch_size={warmup_batch_size}, warmup_runs={warmup_runs}")
    for _ in range(warmup_runs):
        warmup_queries = queries[:warmup_batch_size]
        algorithm.query(warmup_queries, k)
    if verbose:
        print(f"    [VERBOSE] Warmup complete")

    # Measure QPS
    if use_batching:
        # Measure QPS with batch processing
        print(f"  Measuring QPS with batch_size={batch_size}...")
        latencies_ms = []
        num_batches = (n_queries + batch_size - 1) // batch_size

        if verbose:
            print(f"    [VERBOSE] Starting QPS measurement...")
            print(
                f"    [VERBOSE] Processing {num_batches} batches of size {batch_size}...")

        total_start = time.time()
        for i in range(0, n_queries, batch_size):
            batch_queries = queries[i:i + batch_size]

            if verbose and ((i + batch_size) % (batch_size * max(1, num_batches // 10)) == 0 or i + batch_size >= n_queries):
                print(
                    f"    [VERBOSE] Processed {min(i + batch_size, n_queries):,} / {n_queries:,} queries...")

            # For latency measurement, we track individual batch times
            batch_start = time.time()
            indices, _ = algorithm.query(batch_queries, k)
            batch_time = time.time() - batch_start

            latencies_ms.append(batch_time * 1000)

        total_time = time.time() - total_start

        qps = n_queries / total_time
        avg_latency_ms = total_time * 1000 / (n_queries / batch_size)

        # Compute percentiles
        latencies_ms = np.array(latencies_ms)
        p50 = np.percentile(latencies_ms, 50)
        p95 = np.percentile(latencies_ms, 95)
        p99 = np.percentile(latencies_ms, 99)
    else:
        # Query all at once (no batching)
        print(f"  Measuring QPS (all {n_queries} queries at once)...")
        latencies_ms = []

        if verbose:
            print(f"    [VERBOSE] Starting QPS measurement...")

        total_start = time.time()
        indices, _ = algorithm.query(queries, k)
        total_time = time.time() - total_start
        print(f"  Search completed in {total_time:.2f}s")

        qps = n_queries / total_time
        avg_latency_ms = total_time * 1000 / n_queries

        # For non-batched queries, use a subset to measure latency distribution
        # Measure latency on smaller subset to avoid memory/time issues
        n_latency_samples = min(10000, n_queries)
        latency_queries = queries[:n_latency_samples]

        for q in latency_queries:
            # Measure single query latency
            q_start = time.time()
            algorithm.query(q.reshape(1, -1), k)
            latencies_ms.append((time.time() - q_start) * 1000)

        latencies_ms = np.array(latencies_ms)
        p50 = np.percentile(latencies_ms, 50)
        p95 = np.percentile(latencies_ms, 95)
        p99 = np.percentile(latencies_ms, 99)

    print(f"  QPS: {qps:.2f}")
    print(f"  Avg latency: {avg_latency_ms:.4f} ms")
    print(
        f"  Percentiles - p50: {p50:.2f}ms, p95: {p95:.2f}ms, p99: {p99:.2f}ms")

    # Measure recall on single queries (for accuracy)
    print("  Measuring recall...")
    n_recall_queries = dataset.n_test
    if verbose:
        print(
            f"    [VERBOSE] Measuring recall@{k} on {n_recall_queries:,} queries...")
    recall_queries = dataset.test[:n_recall_queries]
    recall_gt = dataset.neighbors[:n_recall_queries]

    # Normalize recall queries for cosine metric (before timing)
    if algorithm.metric == 'cosine':
        norms = np.linalg.norm(recall_queries, axis=1, keepdims=True)
        recall_queries = recall_queries / (norms + 1e-10)

    # For recall, use single queries
    indices, _ = algorithm.query(recall_queries, k)
    recall = compute_recall(recall_gt, indices, k)

    print(f"  Recall@{k}: {recall:.4f}")

    result = BenchmarkResult(
        dataset_name=dataset_name,
        dataset_path=dataset.path,
        algorithm_name=algorithm.name,
        algorithm_params=algorithm.get_query_arguments(),
        k=k,
        batch_size=batch_size,
        n_queries=n_queries,
        recall=recall,
        qps=qps,
        latency_ms=avg_latency_ms,
        p50_latency_ms=p50,
        p95_latency_ms=p95,
        p99_latency_ms=p99,
        timestamp=datetime.now().isoformat(),
        build_time_seconds=build_time
    )

    return result


def compute_recall(ground_truth: np.ndarray, predictions: np.ndarray, k: int = 10) -> float:
    """Compute recall@k."""
    matches = 0
    total = 0

    for gt, pred in zip(ground_truth, predictions):
        # Count matches
        matches += len(np.intersect1d(gt, pred))
        total += k

    return matches / total if total > 0 else 0.0
