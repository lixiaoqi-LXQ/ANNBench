# ANNBench - Approximate Nearest Neighbor Benchmark

TODO：

- [ ] time measurement: normalize should be placed outside of algo.query()

A comprehensive benchmark framework for evaluating ANN (Approximate Nearest Neighbor) algorithms.

## Project Structure

```
/home/lxq/ANNBench/
├── algorithms/          # ANN algorithm implementations
│   ├── base.py         # Abstract base class
│   ├── faiss_base.py   # FAISS CPU algorithms
│   └── cuvs_base.py    # cuvs GPU algorithms
├── datasets/            # Dataset abstractions
│   ├── base.py         # Abstract base class
│   └── hdf5_dataset.py  # HDF5 format support
├── utils/              # Utility modules
│   └── runner.py       # Benchmark runner
├── raw-results/         # Raw benchmark results (JSON)
├── figures/              # Plots (PNG)
├── index/                # Saved index files (.bin)
├── run_bench.sh         # Main benchmark script
├── plot_results.py       # Plotting script
└── README.md             # This file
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

Currently supports HDF5 format with standard ANN benchmark structure:
- `train`: Training vectors (N x D)
- `test`: Test/Query vectors
- `neighbors`: Ground truth neighbor indices
- `distances`: Ground truth distances

Easy to extend for other formats via the abstract dataset interface.

## Usage

### Run All Benchmarks
```bash
cd /home/lxq/ANNBench
bash run_bench.sh
```

### Run Specific Dataset
```bash
~/.anns/bin/python run_benchmark.py --dataset /data/datasets/sift-128-euclidean.hdf5 \
    --algorithms faiss --k 10 --batch-size 1000 --n-queries 1000000 --qps-only
```

### Generate Plots
```bash
~/.anns/bin/python plot_results.py
```

## Output

Results are saved to `/data/annbench/`:
- `raw/`: JSON files with benchmark metrics
- `figures/`: PNG plots (recall-qps, recall-latency)
- `index/`: Serialized index files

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

For GPU algorithms, additional requirements:
- cupy
- cuvs (RAPIDS)

## Notes

- Query count for QPS measurement: 1,000,000 (1M)
- Batch size: 1000
- For latency tests, batch_size=1
- Indices are saved and can be reused
- Failed tests are automatically retried
