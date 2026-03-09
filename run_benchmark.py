"""
Main benchmark runner for ANN algorithms.
"""
from typing import Optional
from utils.runner import run_benchmark, BenchmarkResult
from algorithms.cuvs_base import CuvsCagra, CuvsIVFFlat
from algorithms.faiss_base import FaissHNSW, FaissIVFFlat, FaissIVFPQ
from datasets import HDF5Dataset, FBinDataset
import sys
import os
import argparse
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))


# Algorithm configurations with parameter sweeps
# Each algorithm config includes instances and their corresponding query_params
ALGORITHM_CONFIGS = {
    'faiss-hnsw': {
        'name': 'faiss-hnsw',
        'class': FaissHNSW,
        'instances': [
            lambda metric, verbose: FaissHNSW(
                metric=metric, M=32, efConstruction=200, verbose=verbose),
            # lambda metric, verbose: FaissHNSW(metric=metric, M=32, efConstruction=400, verbose=verbose),
        ],
        'query_params': [
            {'ef': 2}, {'ef': 5}, {'ef': 8}, {'ef': 12},
        ],
    },
    'faiss-ivfflat': {
        'name': 'faiss-ivfflat',
        'class': FaissIVFFlat,
        'instances': [
            lambda metric, verbose: FaissIVFFlat(
                metric=metric, nlist=10000, verbose=verbose),
            # lambda metric, verbose: FaissIVFFlat(metric=metric, nlist=200, verbose=verbose),
            # lambda metric, verbose: FaissIVFFlat(metric=metric, nlist=400, verbose=verbose),
        ],
        'query_params': [
            {'nprobe': 1}, {'nprobe': 2}, {'nprobe': 4}, {
                'nprobe': 8}
        ],
    },
    'faiss-ivfpq': {
        'name': 'faiss-ivfpq',
        'class': FaissIVFPQ,
        'instances': [
            lambda metric, verbose: FaissIVFPQ(
                metric=metric, nlist=10000, M=960, nbits=8, verbose=verbose),
            # lambda metric, verbose: FaissIVFPQ(metric=metric, nlist=200, M=16, nbits=8, verbose=verbose),
            # lambda metric, verbose: FaissIVFPQ(metric=metric, nlist=200, M=8, nbits=8, verbose=verbose),
        ],
        'query_params': [
            {'nprobe': 1}, {'nprobe': 2}, {'nprobe': 4}, {
                'nprobe': 8}, {'nprobe': 16}
        ],
    },
    'cuvs-cagra': {
        'name': 'cuvs-cagra',
        'class': CuvsCagra,
        'instances': [
            lambda metric, verbose: CuvsCagra(
                metric=metric, graph_degree=32, verbose=verbose),
        ],
        'query_params': [
            {'itopk_size': 2}, {'itopk_size': 4}, {'itopk_size': 8},
            {'itopk_size': 10}, {'itopk_size': 12}, {
                'itopk_size': 14}, {'itopk_size': 16}
        ],
    },
    'cuvs-ivfflat': {
        'name': 'cuvs-ivfflat',
        'class': CuvsIVFFlat,
        'instances': [
            lambda metric, verbose: CuvsIVFFlat(
                metric=metric, nlist=10000, verbose=verbose),
        ],
        'query_params': [
            {'nprobe': 1}, {'nprobe': 2}, {'nprobe': 4}, {
                'nprobe': 8}, {'nprobe': 16}
        ],
    },
}


def get_index_filename(dataset_name: str, algo_key: str, algo_params: str) -> str:
    """Generate index filename based on dataset and build parameters."""
    return f"{dataset_name}_{algo_key}_{algo_params}.bin"


def get_dataset(dataset_path: str):
    """
    Get appropriate dataset object based on path type.

    Args:
        dataset_path: Path to dataset file or directory

    Returns:
        Dataset instance (HDF5Dataset or FBinDataset)
    """
    path = Path(dataset_path)

    if path.is_dir():
        return FBinDataset(dataset_path)
    elif path.suffix == '.hdf5':
        return HDF5Dataset(dataset_path)
    else:
        raise ValueError(
            f"Unsupported dataset path: {dataset_path}. "
            "Expected .hdf5 file or directory with fbin/ibin files."
        )


def run_single_benchmark(dataset_path: str, algorithm, algo_key: str,
                         query_params: dict, k: int = 10,
                         batch_size: Optional[int] = None,
                         n_queries_target: int = 1_000_000, output_dir: str = 'data/raw',
                         index_dir: str = 'data/index',
                         verbose: bool = False):
    """Run a single benchmark configuration."""
    try:
        dataset = get_dataset(dataset_path)
        dataset_name = os.path.basename(dataset_path)

        # Build parameters from the algorithm instance
        build_params = []
        if hasattr(algorithm, 'M'):
            build_params.append(f"M{algorithm.M}")
        if hasattr(algorithm, 'efConstruction'):
            build_params.append(f"efCon{algorithm.efConstruction}")
        if hasattr(algorithm, 'nlist'):
            build_params.append(f"nlist{algorithm.nlist}")
        if hasattr(algorithm, 'graph_degree'):
            build_params.append(f"deg{algorithm.graph_degree}")
        if hasattr(algorithm, 'M') and hasattr(algorithm, 'nbits'):
            build_params.append(f"M{algorithm.M}_bits{algorithm.nbits}")

        build_params_str = '_'.join(build_params)
        index_filename = get_index_filename(
            dataset_name, algo_key, build_params_str)
        index_path = os.path.join(index_dir, index_filename)

        # Check if index exists and load it
        if os.path.exists(index_path):
            print(f"    Loading index from {index_filename}...")
            algorithm.load_index(index_path)
        else:
            print(f"    Building index and saving to {index_filename}...")
            algorithm.fit(dataset.train)
            os.makedirs(os.path.dirname(index_path), exist_ok=True)
            algorithm.save_index(index_path)

        # Set query parameters
        algorithm.set_query_arguments(**query_params)

        result = run_benchmark(
            dataset=dataset,
            algorithm=algorithm,
            k=k,
            batch_size=batch_size,
            n_queries_target=n_queries_target,
            verbose=verbose
        )

        params_str = '_'.join(f"{k}={v}" for k, v in query_params.items())
        batch_str = 'all' if batch_size is None else str(batch_size)
        output_filename = f"{dataset_name}_{algo_key}_{params_str}_k{k}_batch{batch_str}.json"
        output_path = os.path.join(output_dir, output_filename)
        result.save(output_path)

        print(
            f"    Recall: {result.recall:.4f}, QPS: {result.qps:.2f}, Latency: {result.latency_ms:.2f}ms")
        dataset.cleanup()
        return result

    except Exception as e:
        print(f"    ERROR: {e}")
        import traceback
        traceback.print_exc()
        return None


def main():
    parser = argparse.ArgumentParser(description='Run ANN benchmarks')
    parser.add_argument('--dataset', type=str,
                        help='Path to dataset file or directory')
    parser.add_argument('--dataset-dir', type=str, default='/data/datasets',
                        help='Directory containing datasets')
    parser.add_argument('--algorithms', type=str, nargs='+', default=['faiss-hnsw'],
                        help='Algorithms to test (e.g., faiss-hnsw cuvs-cagra faiss-ivfflat)')
    parser.add_argument('--metric', type=str, default=None,
                        choices=['euclidean', 'cosine', 'inner_product'],
                        help='Distance metric (default: inferred from dataset)')
    parser.add_argument('--k', type=int, default=10,
                        help='Number of neighbors to retrieve')
    parser.add_argument('--batch-size', type=int, default=None,
                        help='Batch size (default: None for all queries at once, specify positive int to enable batching)')
    parser.add_argument('--n-queries', type=int, default=10_000_000,
                        help='Target number of queries for QPS measurement')
    parser.add_argument('--output-dir', type=str, default='data',
                        help='Output directory for results')
    parser.add_argument('--verbose', action='store_true',
                        help='Enable verbose output')
    args = parser.parse_args()

    # Determine metric - use provided metric or infer from dataset
    metric = args.metric
    if not metric and args.dataset:
        dataset_name_lower = args.dataset.lower()
        if 'euclidean' in dataset_name_lower:
            metric = 'euclidean'
        elif 'cosine' in dataset_name_lower:
            metric = 'cosine'
        elif 'inner' in dataset_name_lower or 'ip' in dataset_name_lower:
            metric = 'inner_product'
        else:
            metric = 'euclidean'

    # Set output directories
    output_dir = args.output_dir
    raw_dir = os.path.join(output_dir, 'raw')
    index_dir = os.path.join(output_dir, 'index')
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(index_dir, exist_ok=True)

    # Determine datasets
    if args.dataset:
        dataset_paths = [args.dataset]
    else:
        dataset_dir = Path(args.dataset_dir)
        dataset_paths = [str(p) for p in dataset_dir.glob('*.hdf5')]

    if not dataset_paths:
        print(f"No datasets found in {args.dataset_dir}")
        return

    print("=" * 60)
    print("ANN Benchmark Runner")
    print("=" * 60)
    print(f"Datasets: {len(dataset_paths)}")
    print(f"Algorithms: {args.algorithms}")
    print(f"Metric: {metric}")
    print(f"Output: {raw_dir}")
    print(f"Index dir: {index_dir}")
    batch_info = f"batch_size={args.batch_size}" if args.batch_size else "batch_size=all_queries"
    print(f"Queries: {args.n_queries:,}, k={args.k}, {batch_info}")
    print("=" * 60)

    all_results = []

    for dataset_path in dataset_paths:
        dataset_name = os.path.basename(dataset_path)
        print(f"\nDataset: {dataset_name}")

        # Infer metric from each dataset if not specified
        dataset_metric = metric
        if not dataset_metric:
            dataset_name_lower = dataset_name.lower()
            if 'euclidean' in dataset_name_lower:
                dataset_metric = 'euclidean'
            elif 'cosine' in dataset_name_lower:
                dataset_metric = 'cosine'
            elif 'inner' in dataset_name_lower or 'ip' in dataset_name_lower:
                dataset_metric = 'inner_product'
            else:
                dataset_metric = 'euclidean'

        for algo_key in args.algorithms:
            if algo_key not in ALGORITHM_CONFIGS:
                print(f"  Unknown algorithm: {algo_key}")
                continue

            config = ALGORITHM_CONFIGS[algo_key]
            display_name = config['name']
            print(f"\n  {display_name}:")

            for algo_creator in config['instances']:
                algo = algo_creator(dataset_metric, args.verbose)
                for query_params in config['query_params']:
                    params_str = ', '.join(
                        f"{k}={v}" for k, v in query_params.items())
                    print(f"    {params_str}...")

                    result = run_single_benchmark(
                        dataset_path=dataset_path,
                        algorithm=algo,
                        algo_key=algo_key,
                        query_params=query_params,
                        k=args.k,
                        batch_size=args.batch_size,
                        n_queries_target=args.n_queries,
                        output_dir=raw_dir,
                        index_dir=index_dir,
                        verbose=args.verbose
                    )
                    print(f"{'-' * 60}\n")
                    if result:
                        all_results.append(result)

    print("\n" + "=" * 60)
    print(f"Benchmark complete! {len(all_results)} results saved to {raw_dir}")
    print("=" * 60)
    print("\nTo generate plots, run:")
    print("  python -m utils.plot")


if __name__ == '__main__':
    main()
