#!/bin/bash
# List of benchmark commands

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON="${HOME}/.anns/bin/python -u"

# # FAISS HNSW - sift-128-euclidean
# $PYTHON $SCRIPT_DIR/run_benchmark.py --dataset /data/datasets/sift-128-normal --algorithms faiss-hnsw

# # FAISS IVFFlat - sift-128-euclidean
# $PYTHON $SCRIPT_DIR/run_benchmark.py --dataset /data/datasets/sift-128-normal --algorithms faiss-ivfflat

# # FAISS IVFPQ - sift-128-euclidean
# $PYTHON $SCRIPT_DIR/run_benchmark.py --dataset /data/datasets/sift-128-normal --algorithms faiss-ivfpq

# cuvs CAGRA - sift-128-euclidean
$PYTHON $SCRIPT_DIR/run_benchmark.py --dataset /data/datasets/sift-128-normal --algorithms cuvs-cagra

# cuvs IVFFlat - sift-128-euclidean
$PYTHON $SCRIPT_DIR/run_benchmark.py --dataset /data/datasets/sift-128-normal --algorithms cuvs-ivfflat

# # FAISS HNSW - gist-960-euclidean
# $PYTHON $SCRIPT_DIR/run_benchmark.py --dataset /data/datasets/gist-960-euclidean.hdf5 --n-queries 2000000 --algorithms faiss-hnsw

# # FAISS IVFFlat - gist-960-euclidean
# $PYTHON $SCRIPT_DIR/run_benchmark.py --dataset /data/datasets/gist-960-euclidean.hdf5 --n-queries 2000000 --algorithms faiss-ivfflat

# FAISS IVFPQ - gist-960-euclidean
# $PYTHON $SCRIPT_DIR/run_benchmark.py --dataset /data/datasets/gist-960-euclidean.hdf5 --n-queries 2000000 --algorithms faiss-ivfpq

# cuvs CAGRA - gist-960-euclidean
$PYTHON $SCRIPT_DIR/run_benchmark.py --dataset /data/datasets/gist-960-euclidean.hdf5 --n-queries 2000000 --algorithms cuvs-cagra

# cuvs IVFFlat - gist-960-euclidean
$PYTHON $SCRIPT_DIR/run_benchmark.py --dataset /data/datasets/gist-960-euclidean.hdf5 --n-queries 2000000 --algorithms cuvs-ivfflat

echo "All benchmarks complete!"
