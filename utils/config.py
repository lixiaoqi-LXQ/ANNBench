"""
Configuration loader for ANN benchmarks.
Supports YAML-based configuration for datasets, algorithms, and test parameters.
"""
from pathlib import Path
from typing import Dict, Any, List, Optional, Type
from dataclasses import dataclass, field
import importlib


# Algorithm name mapping: config name -> (module_path, class_name)
ALGORITHM_NAME_TO_CLASS = {
    # FAISS algorithms
    'faiss-hnsw': ('algorithms.faiss_base', 'FaissHNSW'),
    'faiss-ivfflat': ('algorithms.faiss_base', 'FaissIVFFlat'),
    'faiss-ivfpq': ('algorithms.faiss_base', 'FaissIVFPQ'),
    'faiss-ivffastscan': ('algorithms.faiss_base', 'FaissIVFFastScan'),
    # CUVS algorithms
    'cuvs-cagra': ('algorithms.cuvs_base', 'CuvsCagra'),
    'cuvs-ivfflat': ('algorithms.cuvs_base', 'CuvsIVFFlat'),
}

# Kept for backward compatibility with class name
ALGORITHM_CLASS_MAP = {
    'FaissHNSW': ('algorithms.faiss_base', 'FaissHNSW'),
    'FaissIVFFlat': ('algorithms.faiss_base', 'FaissIVFFlat'),
    'FaissIVFPQ': ('algorithms.faiss_base', 'FaissIVFPQ'),
    'FaissIVFFastScan': ('algorithms.faiss_base', 'FaissIVFFastScan'),
    'CuvsCagra': ('algorithms.cuvs_base', 'CuvsCagra'),
    'CuvsIVFFlat': ('algorithms.cuvs_base', 'CuvsIVFFlat'),
}


@dataclass
class DatasetConfig:
    """Dataset configuration."""
    name: str
    path: str
    metric: Optional[str] = None  # If None, inferred from filename
    test_params: Optional[Dict[str, Any]] = None  # Optional override of global test_params


@dataclass
class AlgorithmConfig:
    """Algorithm configuration."""
    name: str  # e.g., 'faiss-hnsw' (used in output filenames)
    class_name: Optional[str] = None  # Optional, inferred from name if not provided
    builds: List[Dict[str, Any]] = field(default_factory=list)  # List of build parameter dicts
    query_params: List[Dict[str, Any]] = field(default_factory=list)  # List of query parameter dicts


@dataclass
class TestParams:
    """Test parameters."""
    k: int = 10
    batch_size: Optional[int] = None
    n_queries_target: int = 10_000_000
    warmup_runs: int = 2


@dataclass
class OutputConfig:
    """Output directory configuration."""
    base_dir: str = 'data'
    raw_dir: str = 'raw'  # results JSON files
    index_dir: str = 'index'  # index files


@dataclass
class BenchmarkConfig:
    """Complete benchmark configuration."""
    datasets: List[DatasetConfig]
    algorithms: List[AlgorithmConfig]
    test_params: TestParams
    output: OutputConfig


def load_config(config_path: str) -> BenchmarkConfig:
    """
    Load benchmark configuration from YAML file.

    Args:
        config_path: Path to YAML configuration file

    Returns:
        BenchmarkConfig object
    """
    import yaml

    with open(config_path, 'r') as f:
        data = yaml.safe_load(f)

    # Parse datasets
    datasets = [DatasetConfig(**d) for d in data.get('datasets', [])]

    # Parse algorithms
    algorithms = []
    for algo_data in data.get('algorithms', []):
        builds = algo_data.get('build_params', [])
        if not builds:
            builds = [{}]  # Default empty build params

        # class_name is optional, will be inferred from name if not provided
        algorithms.append(AlgorithmConfig(
            name=algo_data['name'],
            class_name=algo_data.get('class'),  # Optional
            builds=builds,
            query_params=algo_data.get('query_params', [{}])
        ))

    # Parse test_params (global)
    test_params_data = data.get('test_params', {})
    test_params = TestParams(
        k=test_params_data.get('k', 10),
        batch_size=test_params_data.get('batch_size'),
        n_queries_target=test_params_data.get('n_queries_target', 10_000_000),
        warmup_runs=test_params_data.get('warmup_runs', 2)
    )

    # Parse output config
    output_data = data.get('output', {})
    output = OutputConfig(
        base_dir=output_data.get('base_dir', 'data'),
        raw_dir=output_data.get('raw_dir', 'raw'),
        index_dir=output_data.get('index_dir', 'index')
    )

    return BenchmarkConfig(
        datasets=datasets,
        algorithms=algorithms,
        test_params=test_params,
        output=output
    )


def resolve_algorithm_class(name_or_class: str) -> Type:
    """
    Resolve algorithm name or class name to actual Python class.

    First tries as algorithm name (e.g., 'faiss-hnsw'), then as class name.

    Args:
        name_or_class: Algorithm name (faiss-hnsw) or class name (FaissHNSW)

    Returns:
        The actual algorithm class

    Raises:
        ValueError: If not found in any mapping
    """
    # First try as algorithm name (e.g., faiss-hnsw)
    name_lower = name_or_class.lower()
    if name_lower in ALGORITHM_NAME_TO_CLASS:
        module_path, class_attr = ALGORITHM_NAME_TO_CLASS[name_lower]
        module = importlib.import_module(module_path)
        return getattr(module, class_attr)

    # Fallback: try as class name (for backward compatibility)
    if name_or_class in ALGORITHM_CLASS_MAP:
        module_path, class_attr = ALGORITHM_CLASS_MAP[name_or_class]
        module = importlib.import_module(module_path)
        return getattr(module, class_attr)

    raise ValueError(
        f"Unknown algorithm: {name_or_class}. "
        f"Available names: {list(ALGORITHM_NAME_TO_CLASS.keys())}"
    )


def get_dataset_specific_test_params(
    config: BenchmarkConfig,
    dataset_config: DatasetConfig
) -> TestParams:
    """
    Get test params for a specific dataset.
    If dataset-specific params exist, merge with global params.
    Dataset-specific params override global params.

    Args:
        config: Full benchmark configuration
        dataset_config: Dataset configuration

    Returns:
        TestParams for this dataset
    """
    if dataset_config.test_params is None:
        return config.test_params

    # Merge with dataset-specific params (dataset-specific overrides)
    params_dict = {
        'k': dataset_config.test_params.get('k', config.test_params.k),
        'batch_size': dataset_config.test_params.get('batch_size', config.test_params.batch_size),
        'n_queries_target': dataset_config.test_params.get('n_queries_target', config.test_params.n_queries_target),
        'warmup_runs': dataset_config.test_params.get('warmup_runs', config.test_params.warmup_runs),
    }

    return TestParams(**params_dict)


def infer_metric_from_path(path: str) -> str:
    """
    Infer distance metric from dataset path.

    Args:
        path: Path to dataset file or directory

    Returns:
        Metric string: 'euclidean', 'cosine', or 'inner_product'
    """
    path_lower = path.lower()
    if 'euclidean' in path_lower or 'l2' in path_lower:
        return 'euclidean'
    elif 'cosine' in path_lower:
        return 'cosine'
    elif 'inner' in path_lower or 'ip' in path_lower:
        return 'inner_product'
    else:
        return 'euclidean'  # Default
