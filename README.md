# ANNBench - Approximate Nearest Neighbor Benchmark

A comprehensive benchmark framework for evaluating ANN (Approximate Nearest Neighbor) algorithms.

## Quick Start

### 1. Environment Setup

Install required dependencies:

```bash
pip install pyyaml faiss-cpu h5py numpy matplotlib

# For GPU algorithms, additional requirements:
pip install cupy cuvs
```

### 2. Run Quick Test

Use the provided test configuration for quick validation:

```bash
cd ANNBench
python run_benchmark.py --config config/test_config.yaml
```

This will run a small-scale benchmark (100 queries) to verify everything works correctly.

## Project Structure

```
ANNBench
├── algorithms/          # ANN algorithm implementations
│   ├── base.py         # Abstract base class
│   ├── faiss_base.py   # FAISS CPU algorithms
│   └── cuvs_base.py    # cuvs GPU algorithms
├── datasets/            # Dataset abstractions
│   ├── base.py         # Abstract base class
│   ├── hdf5_dataset.py  # HDF5 format support
│   └── fbin_dataset.py  # Binary format support
├── utils/              # Utility modules
│   ├── runner.py       # Benchmark runner
│   ├── config.py       # YAML configuration loader
│   ├── metrics.py      # Evaluation metrics
│   └── plot.py         # Plotting tool
├── raw-results/         # Raw benchmark results (JSON)
├── figures/              # Plots (PNG)
├── index/                # Saved index files (.bin)
├── run_benchmark.py     # Main benchmark script
├── config/              # Configuration files directory
│   └── README.md             # This file
```

## Supported Algorithms

### FAISS CPU
- **HNSW**: Hierarchical Navigable Small World
  - Parameters: M (degree), efConstruction, ef (query-time)
- **IVFFlat**: Inverted File Flat
  - Parameters: nlist, nprobe (query-time)
- **IVFPQ**: Inverted File Product Quantization
  - Parameters: nlist, M, nbits, nprobe
- **IVFFastScan**: Inverted File FastScan
  - Parameters: nlist, nprobe

### cuvs GPU
- **CAGRA**: CUDA-Accelerated Graph Retrieval
  - Parameters: graph_degree, itopk_size, search_width, algo
- **IVFFlat**: Inverted File Flat
  - Parameters: nlist, nprobe

## Dataset Support

Supports multiple dataset formats:

### HDF5 Format
Standard ANN benchmark structure:
- `train`: Training vectors (N x D)
- `test`: Test/Query vectors
- `neighbors`: Ground truth neighbor indices
- `distances`: Ground truth distances

### Binary Format (fbin/ibin)
- `.fbin`: Float32 vectors
- `.ibin`: Int32 indices

Easy to extend for other formats via the abstract dataset interface.

## Configuration

### Pre-defined configurations

Configuration files are stored in the `config/` directory for different test scenarios:

- `config/sift_config.yaml` - SIFT-128 dataset configuration
- `config/gist_config.yaml` - GIST-960 dataset configuration

Use configuration file:

```bash
# Test SIFT dataset with all algorithms
python run_benchmark.py --config config/sift_config.yaml

# Test GIST dataset with specific algorithms
python run_benchmark.py --config config/gist_config.yaml --filter-algorithms faiss-hnsw cuvs-cagra
```

### Configuration File Format

All benchmark parameters are specified in a YAML configuration file.

```yaml
# Global test parameters
test_params:
  k: 10                       # Number of neighbors to retrieve
  n_queries_target: 1000000      # Target number of queries for QPS
  batch_size: null              # null = all queries at once
  warmup_runs: 2              # Number of warmup runs

# Output paths
output:
  base_dir: "data"
  raw_dir: "raw"              # Results JSON files
  index_dir: "index"            # Index files

# Datasets to benchmark
datasets:
  - name: sift-128-normal
    path: "/data/datasets/sift-128-normal"
    # metric: optional, inferred from path if not specified
    # test_params: optional, overrides global test_params

  - name: gist-960-euclidean
    path: "/data/datasets/gist-960-euclidean.hdf5"

# Algorithms to test (use algorithm names, not class names)
algorithms:
  - name: faiss-hnsw
    build_params:
      - {M: 32, efConstruction: 200}
      - {M: 32, efConstruction: 400}
    query_params:
      - {ef: 2}
      - {ef: 5}
      - {ef: 8}
      - {ef: 12}

  - name: faiss-ivfflat
    build_params:
      - {nlist: 10000}
      - {nlist: 200}
    query_params:
      - {nprobe: 1}
      - {nprobe: 2}
      - {nprobe: 4}
      - {nprobe: 8}

  - name: faiss-ivfpq
    build_params:
      - {nlist: 10000, M: 128, nbits: 8}
    query_params:
      - {nprobe: 1}
      - {nprobe: 2}
      - {nprobe: 4}
      - {nprobe: 8}
      - {nprobe: 16}

  - name: faiss-ivffastscan
    build_params:
      - {nlist: 10000}
    query_params:
      - {nprobe: 1}
      - {nprobe: 2}
      - {nprobe: 4}

  - name: cuvs-cagra
    build_params:
      - {graph_degree: 32}
    query_params:
      - {itopk_size: 1}
      - {itopk_size: 2}
      - {itopk_size: 4}
      - {itopk_size: 8}
      - {itopk_size: 10}
      - {itopk_size: 12}
      - {itopk_size: 14}
      - {itopk_size: 16}

  - name: cuvs-ivfflat
    build_params:
      - {nlist: 10000}
    query_params:
      - {nprobe: 1}
      - {nprobe: 2}
      - {nprobe: 4}
      - {nprobe: 8}
      - {nprobe: 16}
```

### Supported Algorithm Names

- `faiss-hnsw`
- `faiss-ivfflat`
- `faiss-ivfpq`
- `faiss-ivffastscan`
- `cuvs-cagra`
- `cuvs-ivfflat`

Note: Use algorithm names (lowercase, with hyphens) instead of Python class names.

## Usage

### Run Benchmark with Configuration

```bash
cd ANNBench
python run_benchmark.py --config config/sift_config.yaml
```

### Optional Filters

```bash
python run_benchmark.py --config config/sift_config.yaml \
    --filter-algorithms faiss-hnsw faiss-ivfflat \
    --filter-datasets sift-128-normal
```

### Generate Plots

```bash
# Use default paths (relative to project root: ./data/raw, ./data/figures)
python -m utils.plot

# Specify custom paths:
python -m utils.plot --raw-dir ./data/raw --output-dir ./data/figures
```

## Output

Results are saved to the configured output directory:

- `raw/`: JSON files with benchmark metrics
  - Filename format: `{dataset}_{algo}_{build_params}_{query_params}_k{k}_batch{batch}.json`
  - Example: `sift-128-normal_faiss-hnsw_M32_efCon200_ef=2_k10_batchall.json`
- `index/`: Serialized index files
- `figures/`: PNG plots (recall-qps, recall-latency)

## Metrics

- **Recall@k**: Fraction of correct neighbors retrieved
- **QPS**: Queries per second (throughput)
- **Latency**: Average query latency (ms)
- **Percentiles**: p50, p95, p99 latency

## Requirements

- Python 3.8+
- faiss-cpu >= 1.7
- h5py
- numpy
- matplotlib
- PyYAML

For GPU algorithms, additional requirements:
- cupy
- cuvs (RAPIDS)

## Notes

- Normalization for cosine similarity is handled before timing, ensuring accurate performance measurement
- Query count for QPS measurement: configurable (default: 10,000,000)
- Indices are saved and can be reused across runs
- Result filenames include both build and query parameters to avoid conflicts
