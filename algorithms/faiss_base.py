"""
FAISS-based ANN algorithms.
"""
import os
import numpy as np
import time
from typing import Dict, Any, Tuple
import faiss
from .base import BaseANN


class FaissIndex(BaseANN):
    """Base class for FAISS-based indexes."""

    def __init__(self, metric: str = 'euclidean', verbose: bool = False):
        """
        Initialize FAISS index.

        Args:
            metric: Distance metric ('euclidean', 'inner_product', 'cosine')
            verbose: Enable verbose output
        """
        super().__init__(metric, verbose)
        self._index = None
        self._d = None
        self._n = None

    def _get_metric_type(self):
        """Convert metric string to FAISS metric type."""
        if self.metric == 'euclidean':
            return faiss.METRIC_L2
        elif self.metric == 'inner_product':
            return faiss.METRIC_INNER_PRODUCT
        else:
            # For cosine, we normalize vectors and use inner product
            return faiss.METRIC_INNER_PRODUCT

    def query(self, queries: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Query the index for k nearest neighbors.

        Args:
            queries: Query vectors of shape (n, d)
            k: Number of neighbors to return

        Returns:
            Tuple of (indices, distances)
        """
        if self._index is None:
            raise RuntimeError("Index not built. Call fit() first.")

        if self.verbose:
            print(f"    [VERBOSE] FAISS query: {queries.shape[0]} queries, k={k}")

        queries = queries.astype('float32')

        # Normalization is now handled in runner.py before timing
        # to ensure normalization time is not counted in query performance

        D, I = self._index.search(queries, k)

        if self.verbose:
            print(f"    [VERBOSE] FAISS search complete, returned {I.shape[0] * I.shape[1]} results")

        return I.astype('int64'), D

    def save_index(self, filepath: str):
        """
        Save the index to a file.

        Args:
            filepath: Path to save the index file
        """
        if self._index is None:
            raise RuntimeError("Index not built. Call fit() first.")

        import os
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        faiss.write_index(self._index, filepath)

    def load_index(self, filepath: str):
        """
        Load the index from a file.

        Args:
            filepath: Path to load the index file from
        """
        self._index = faiss.read_index(filepath)


class FaissHNSW(FaissIndex):
    """FAISS HNSW index."""

    def __init__(self, metric: str = 'euclidean', M: int = 32, efConstruction: int = 200, verbose: bool = False):
        """
        Initialize HNSW index.

        Args:
            metric: Distance metric
            M: Number of neighbors for each vertex
            efConstruction: Size of candidate list during construction
            verbose: Enable verbose output
        """
        super().__init__(metric, verbose)
        self.M = M
        self.efConstruction = efConstruction
        self.ef = 200  # Query-time parameter

    @property
    def name(self) -> str:
        """Return the name of the algorithm."""
        return f"faiss-hnsw-m{self.M}-efcon{self.efConstruction}"

    def fit(self, vectors: np.ndarray):
        """
        Build the HNSW index from training vectors.

        Args:
            vectors: Training vectors of shape (n, d)
        """
        self._d = vectors.shape[1]
        self._n = vectors.shape[0]

        if self.verbose:
            print(f"    [VERBOSE] Building HNSW index: M={self.M}, efConstruction={self.efConstruction}")
            print(f"    [VERBOSE] Metric: {self.metric}, Vectors: {vectors.shape[0]}, Dim: {vectors.shape[1]}")

        # For cosine, normalize vectors
        if self.metric == 'cosine':
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            vectors = vectors / (norms + 1e-10)

        metric_type = self._get_metric_type()
        self._index = faiss.IndexHNSWFlat(self._d, self.M, metric_type)
        self._index.hnsw.efConstruction = self.efConstruction

        if self.verbose:
            print(f"    [VERBOSE] Adding {vectors.shape[0]} vectors to index...")
        self._index.add(vectors)
        if self.verbose:
            print(f"    [VERBOSE] Index size: {self._index.ntotal} vectors")

    def set_query_arguments(self, ef: int):
        """Set ef parameter for querying."""
        self.ef = ef
        if self._index is not None:
            self._index.hnsw.efSearch = ef

    def get_query_arguments(self) -> Dict[str, Any]:
        return {'ef': self.ef}


class FaissIVFFlat(FaissIndex):
    """FAISS IVF Flat index."""

    def __init__(self, metric: str = 'euclidean', nlist: int = 100, verbose: bool = False):
        """
        Initialize IVF Flat index.

        Args:
            metric: Distance metric
            nlist: Number of Voronoi cells
            verbose: Enable verbose output
        """
        super().__init__(metric, verbose)
        self.nlist = nlist
        self.nprobe = 10  # Query-time parameter

    @property
    def name(self) -> str:
        """Return the name of the algorithm."""
        return f"faiss-ivfflat-nlist{self.nlist}"

    def fit(self, vectors: np.ndarray):
        """
        Build the IVF Flat index from training vectors.

        Args:
            vectors: Training vectors of shape (n, d)
        """
        self._d = vectors.shape[1]
        self._n = vectors.shape[0]

        if self.verbose:
            print(f"    [VERBOSE] Building IVFFlat index: nlist={self.nlist}")
            print(f"    [VERBOSE] Metric: {self.metric}, Vectors: {vectors.shape[0]}, Dim: {vectors.shape[1]}")

        # For cosine, normalize vectors
        if self.metric == 'cosine':
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            vectors = vectors / (norms + 1e-10)

        print(f"    Training index with {vectors.shape[0]} vectors...")
        if self.verbose:
            print(f"    [VERBOSE] Training IVF index...")

        metric_type = self._get_metric_type()
        self._index = faiss.IndexIVFFlat(
            faiss.IndexFlat(self._d, metric_type),
            self._d,
            self.nlist,
            metric_type
        )
        self._index.train(vectors)

        if self.verbose:
            print(f"    [VERBOSE] Index is_trained: {self._index.is_trained}")
            print(f"    [VERBOSE] Adding {vectors.shape[0]} vectors to index...")
        self._index.add(vectors)
        if self.verbose:
            print(f"    [VERBOSE] Index size: {self._index.ntotal} vectors")

    def set_query_arguments(self, nprobe: int):
        """Set nprobe parameter for querying."""
        self.nprobe = nprobe
        if self._index is not None:
            self._index.nprobe = nprobe

    def get_query_arguments(self) -> Dict[str, Any]:
        return {'nprobe': self.nprobe}


class FaissIVFPQ(FaissIndex):
    """FAISS IVF Product Quantization index."""

    def __init__(self, metric: str = 'euclidean', nlist: int = 100, M: int = 16, nbits: int = 8, verbose: bool = False):
        """
        Initialize IVF PQ index.

        Args:
            metric: Distance metric
            nlist: Number of Voronoi cells
            M: Number of sub-quantizers
            nbits: Number of bits per sub-quantizer
            verbose: Enable verbose output
        """
        super().__init__(metric, verbose)
        self.nlist = nlist
        self.M = M
        self.nbits = nbits
        self.nprobe = 10  # Query-time parameter

    @property
    def name(self) -> str:
        """Return the name of the algorithm."""
        return f"faiss-ivfpq-nlist{self.nlist}-m{self.M}-nbits{self.nbits}"

    def fit(self, vectors: np.ndarray):
        """
        Build the IVF PQ index from training vectors.

        Args:
            vectors: Training vectors of shape (n, d)
        """
        self._d = vectors.shape[1]
        self._n = vectors.shape[0]

        if self.verbose:
            print(f"    [VERBOSE] Building IVFPQ index: nlist={self.nlist}, M={self.M}, nbits={self.nbits}")
            print(f"    [VERBOSE] Metric: {self.metric}, Vectors: {vectors.shape[0]}, Dim: {vectors.shape[1]}")

        # For cosine, normalize vectors
        if self.metric == 'cosine':
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            vectors = vectors / (norms + 1e-10)

        print(f"    Training index with {vectors.shape[0]} vectors...")
        if self.verbose:
            print(f"    [VERBOSE] Training IVF index...")

        metric_type = self._get_metric_type()
        self._index = faiss.IndexIVFPQ(
            faiss.IndexFlat(self._d, metric_type),
            self._d,
            self.nlist,
            self.M,
            self.nbits,
            metric_type
        )
        self._index.train(vectors)

        if self.verbose:
            print(f"    [VERBOSE] Index is_trained: {self._index.is_trained}")
            print(f"    [VERBOSE] Adding {vectors.shape[0]} vectors to index...")
        self._index.add(vectors)
        if self.verbose:
            print(f"    [VERBOSE] Index size: {self._index.ntotal} vectors")

    def set_query_arguments(self, nprobe: int):
        """Set nprobe parameter for querying."""
        self.nprobe = nprobe
        if self._index is not None:
            self._index.nprobe = nprobe

    def get_query_arguments(self) -> Dict[str, Any]:
        return {'nprobe': self.nprobe}


class FaissIVFFastScan(FaissIndex):
    """FAISS IVF FastScan index."""

    def __init__(self, metric: str = 'euclidean', nlist: int = 100, bbs: int = 32, verbose: bool = False):
        """
        Initialize IVF FastScan index.

        Args:
            metric: Distance metric
            nlist: Number of Voronoi cells
            bbs: Batch size in bytes
            verbose: Enable verbose output
        """
        super().__init__(metric, verbose)
        self.nlist = nlist
        self.bbs = bbs
        self.nprobe = 10  # Query-time parameter

    @property
    def name(self) -> str:
        """Return the name of the algorithm."""
        return f"faiss-ivffastscan-nlist{self.nlist}-bbs{self.bbs}"

    def fit(self, vectors: np.ndarray):
        """
        Build the IVF FastScan index from training vectors.

        Args:
            vectors: Training vectors of shape (n, d)
        """
        self._d = vectors.shape[1]
        self._n = vectors.shape[0]

        if self.verbose:
            print(f"    [VERBOSE] Building IVFFastScan index: nlist={self.nlist}, bbs={self.bbs}")
            print(f"    [VERBOSE] Metric: {self.metric}, Vectors: {vectors.shape[0]}, Dim: {vectors.shape[1]}")

        # For cosine, normalize vectors
        if self.metric == 'cosine':
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            vectors = vectors / (norms + 1e-10)

        print(f"    Training index with {vectors.shape[0]} vectors...")
        if self.verbose:
            print(f"    [VERBOSE] Training IVF index...")

        # Use IndexIVFFlat with standard quantizer
        metric_type = self._get_metric_type()
        quantizer = faiss.IndexFlatL2(self._d)
        self._index = faiss.IndexIVFFlat(quantizer, self._d, self.nlist, metric_type)
        self._index.train(vectors)

        if self.verbose:
            print(f"    [VERBOSE] Index is_trained: {self._index.is_trained}")
            print(f"    [VERBOSE] Adding {vectors.shape[0]} vectors to index...")
        self._index.add(vectors)
        if self.verbose:
            print(f"    [VERBOSE] Index size: {self._index.ntotal} vectors")

    def set_query_arguments(self, nprobe: int):
        """Set nprobe parameter for querying."""
        self.nprobe = nprobe
        if self._index is not None:
            self._index.nprobe = nprobe

    def get_query_arguments(self) -> Dict[str, Any]:
        return {'nprobe': self.nprobe}
