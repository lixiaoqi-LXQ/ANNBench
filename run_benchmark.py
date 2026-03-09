"""
Main benchmark runner for ANN algorithms.
"""
from datasets import HDF5Dataset, FBinDataset
from utils.config import (
    load_config, resolve_algorithm_class,
    get_dataset_specific_test_params, infer_metric_from_path
)
from utils.runner import run_benchmark, BenchmarkResult
import sys
import os
import argparse
from pathlib import Path
from typing import Optional, Dict, Any

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))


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


def build_params_to_string(build_params: Dict[str, Any]) -> str:
    """
    Convert build params dictionary to a compact string for filenames.

    Args:
        build_params: Dictionary of build parameters

    Returns:
        String representation like "M32_efCon200_nlist10000"
    """
    if not build_params:
        return "default"

    param_map = {
        'M': 'M',
        'efConstruction': 'efCon',
        'nlist': 'nlist',
        'nbits': 'bits',
        'graph_degree': 'deg',
        'bbs': 'bbs',
        'intermediate_graph_degree': 'intdeg',
    }

    parts = []
    for key, value in sorted(build_params.items()):
        short_key = param_map.get(key, key)
        parts.append(f"{short_key}{value}")

    return '_'.join(parts)


def query_params_to_string(query_params: Dict[str, Any]) -> str:
    """
    Convert query params dictionary to a compact string for filenames.

    Args:
        query_params: Dictionary of query parameters

    Returns:
        String representation like "ef=2_nprobe=1"
    """
    if not query_params:
        return "default"

    parts = []
    for key, value in sorted(query_params.items()):
        parts.append(f"{key}={value}")
    return '_'.join(parts)


def get_index_filename(dataset_name: str, algo_name: str,
                       build_params_str: str) -> str:
    """
    Generate index filename based on dataset, algorithm name, and build parameters.

    Args:
        dataset_name: Name of dataset
        algo_name: Name of algorithm (e.g., 'faiss-hnsw')
        build_params_str: String representation of build params

    Returns:
        Index filename like "dataset_algo_M32_efCon200.bin"
    """
    return f"{dataset_name}_{algo_name}_{build_params_str}.bin"


def get_result_filename(dataset_name: str, algo_name: str,
                        build_params_str: str, query_params_str: str,
                        k: int, batch_size: Optional[int]) -> str:
    """
    Generate result filename including build_params to avoid conflicts.

    Args:
        dataset_name: Name of dataset
        algo_name: Name of algorithm
        build_params_str: String representation of build params
        query_params_str: String representation of query params
        k: Number of neighbors
        batch_size: Batch size (None means all queries at once)

    Returns:
        Result filename like "dataset_algo_M32_efCon200_ef=2_k10_batchall.json"
    """
    batch_str = 'all' if batch_size is None else str(batch_size)
    return f"{dataset_name}_{algo_name}_{build_params_str}_{query_params_str}_k{k}_batch{batch_str}.json"


def run_single_benchmark(dataset_path: str, algorithm, algo_name: str,
                         build_params: Dict[str, Any], query_params: Dict[str, Any],
                         k: int, batch_size: Optional[int],
                         n_queries_target: int, output_dir: str, index_dir: str,
                         verbose: bool, warmup_runs: int) -> Optional[BenchmarkResult]:
    """
    Run a single benchmark configuration.

    Args:
        dataset_path: Path to dataset
        algorithm: Algorithm instance
        algo_name: Algorithm name for file naming
        build_params: Build parameters used
        query_params: Query parameters to test
        k: Number of neighbors to retrieve
        batch_size: Batch size for queries
        n_queries_target: Target number of queries for QPS measurement
        output_dir: Directory for result JSON files
        index_dir: Directory for index files
        verbose: Enable verbose output
        warmup_runs: Number of warmup runs

    Returns:
        BenchmarkResult or None if error occurred
    """
    try:
        dataset = get_dataset(dataset_path)
        dataset_name = os.path.basename(dataset_path)

        # Get metric from dataset (or infer)
        metric = dataset.metric()

        # Generate strings for file naming
        build_params_str = build_params_to_string(build_params)
        query_params_str = query_params_to_string(query_params)

        index_filename = get_index_filename(
            dataset_name, algo_name, build_params_str
        )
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
            warmup_runs=warmup_runs,
            verbose=verbose
        )

        output_filename = get_result_filename(
            dataset_name, algo_name, build_params_str,
            query_params_str, k, batch_size
        )
        output_path = os.path.join(output_dir, output_filename)
        result.save(output_path)

        print(f"    Recall: {result.recall:.4f}, QPS: {result.qps:.2f}, "
              f"Latency: {result.latency_ms:.2f}ms")
        dataset.cleanup()
        return result

    except Exception as e:
        print(f"    ERROR: {e}")
        import traceback
        traceback.print_exc()
        return None


def main():
    parser = argparse.ArgumentParser(
        description='Run ANN benchmarks from YAML configuration'
    )
    parser.add_argument(
        '--config', '-c', type=str, required=True,
        help='Path to YAML configuration file'
    )
    parser.add_argument(
        '--filter-algorithms', type=str, nargs='+',
        help='Filter algorithms by name (e.g., faiss-hnsw cuvs-cagra)'
    )
    parser.add_argument(
        '--filter-datasets', type=str, nargs='+',
        help='Filter datasets by name'
    )
    parser.add_argument(
        '--verbose', '-v', action='store_true',
        help='Enable verbose output'
    )
    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)

    # Apply filters if specified
    if args.filter_algorithms:
        config.algorithms = [
            a for a in config.algorithms
            if a.name in args.filter_algorithms
        ]
    if args.filter_datasets:
        config.datasets = [
            d for d in config.datasets
            if d.name in args.filter_datasets
        ]

    # Create output directories
    raw_dir = os.path.join(config.output.base_dir, config.output.raw_dir)
    index_dir = os.path.join(config.output.base_dir, config.output.index_dir)
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(index_dir, exist_ok=True)

    # Print summary
    print("=" * 60)
    print("ANN Benchmark Runner")
    print("=" * 60)
    print(f"Datasets: {len(config.datasets)}")
    print(f"Algorithms: {len(config.algorithms)}")
    print(f"Output: {raw_dir}")
    print(f"Index dir: {index_dir}")
    batch_info = (f"batch_size={config.test_params.batch_size}"
                  if config.test_params.batch_size else "batch_size=all_queries")
    print(f"Queries: {config.test_params.n_queries_target:,}, "
          f"k={config.test_params.k}, {batch_info}")
    print("=" * 60)

    all_results = []

    for dataset_config in config.datasets:
        print(f"\nDataset: {dataset_config.name}")
        dataset_path = dataset_config.path

        # Get test params for this dataset
        test_params = get_dataset_specific_test_params(config, dataset_config)

        for algo_config in config.algorithms:
            algo_name = algo_config.name
            print(f"\n  {algo_name}:")

            # Resolve algorithm class (use name if class_name not specified)
            class_identifier = algo_config.class_name if algo_config.class_name else algo_config.name
            AlgoClass = resolve_algorithm_class(class_identifier)

            # Get metric for this dataset
            if dataset_config.metric is None:
                metric = infer_metric_from_path(dataset_path)
            else:
                metric = dataset_config.metric

            # Iterate over build configurations
            for build_params in algo_config.builds:
                # Create algorithm instance with build params
                algorithm = AlgoClass(
                    metric=metric, verbose=args.verbose, **build_params)

                # Print build params info
                if build_params:
                    params_str = ', '.join(
                        f"{k}={v}" for k, v in build_params.items())
                    print(f"    Build params: {params_str}")

                # Iterate over query parameters
                for query_params in algo_config.query_params:
                    qparams_str = ', '.join(
                        f"{k}={v}" for k, v in query_params.items()
                    )
                    print(f"    Query: {qparams_str}...")

                    result = run_single_benchmark(
                        dataset_path=dataset_path,
                        algorithm=algorithm,
                        algo_name=algo_name,
                        build_params=build_params,
                        query_params=query_params,
                        k=test_params.k,
                        batch_size=test_params.batch_size,
                        n_queries_target=test_params.n_queries_target,
                        output_dir=raw_dir,
                        index_dir=index_dir,
                        verbose=args.verbose,
                        warmup_runs=test_params.warmup_runs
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
