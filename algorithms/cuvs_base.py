"""
CUVS (RAPIDS) GPU-based ANN algorithms.
"""
import os
import numpy as np
from typing import Dict, Any, Tuple, Optional, List
from .base import BaseANN


class CuvsCagra(BaseANN):
    """CUVS CAGRA index."""

    def __init__(self, metric: str = 'euclidean', graph_degree: int = 128,
                 intermediate_graph_degree: int = 128, verbose: bool = False):
        """
        Initialize CAGRA index.

        Args:
            metric: Distance metric ('euclidean', 'inner_product')
            graph_degree: Degree of the graph
            intermediate_graph_degree: Intermediate graph degree
        """
        super().__init__(metric, verbose)
        self.graph_degree = graph_degree
        self.intermediate_graph_degree = intermediate_graph_degree
        self._index = None
        self._d = None
        self._n = None
        self.itopk_size = 64  # Query-time parameter
        self.search_width = 1  # Query-time parameter
        self.algo = 'auto'  # 'auto', 'single_cta', 'multi_cta'

    @property
    def name(self) -> str:
        return f"cuvs-cagra-deg{self.graph_degree}"

    def _get_metric_type(self) -> str:
        """Convert metric string to CUVS metric type."""
        if self.metric == 'euclidean':
            return 'sqeuclidean'
        elif self.metric == 'inner_product':
            return 'inner_product'
        else:
            # For cosine, we normalize vectors and use inner product
            return 'inner_product'

    def fit(self, vectors: np.ndarray):
        """
        Build the CAGRA index from training vectors.

        Args:
            vectors: Training vectors of shape (n, d)
        """
        self._d = vectors.shape[1]
        self._n = vectors.shape[0]

        if self.verbose:
            print(f"    [VERBOSE] Building CAGRA index: graph_degree={self.graph_degree}")
            print(f"    [VERBOSE] Metric: {self.metric}, Vectors: {vectors.shape[0]}, Dim: {vectors.shape[1]}")

        # For cosine, normalize vectors
        if self.metric == 'cosine':
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            vectors = vectors / (norms + 1e-10)

        from cuvs.neighbors import cagra
        import cupy as cp

        if self.verbose:
            print(f"    [VERBOSE] GPU vector memory: {vectors.nbytes / 1024**2:.2f} MB")

        # Build index
        if self.verbose:
            print(f"    [VERBOSE] Starting CAGRA build...")

        self._index = cagra.build(
            cagra.IndexParams(
                metric=self._get_metric_type(),
                graph_degree=self.graph_degree,
                intermediate_graph_degree=self.intermediate_graph_degree,
            ),
            cp.asarray(vectors.astype('float32'))
        )

        # Synchronize to ensure build completes
        cp.cuda.Stream.null.synchronize()

        if self.verbose:
            print(f"    [VERBOSE] CAGRA build complete")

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
            print(f"    [VERBOSE] CAGRA query: {queries.shape[0]} queries, k={k}")
            print(f"    [VERBOSE] Search params: itopk_size={self.itopk_size}, search_width={self.search_width}, algo={self.algo}")

        queries = queries.astype('float32')

        # For cosine, normalize queries
        if self.metric == 'cosine':
            norms = np.linalg.norm(queries, axis=1, keepdims=True)
            queries = queries / (norms + 1e-10)

        from cuvs.neighbors import cagra
        import cupy as cp

        # Set search parameters
        search_params = cagra.SearchParams(
            itopk_size=self.itopk_size,
            search_width=self.search_width,
            algo=self.algo
        )

        if self.verbose:
            print(f"    [VERBOSE] Transferring queries to GPU: {queries.nbytes / 1024**2:.2f} MB")

        queries_gpu = cp.asarray(queries)

        # Search
        if self.verbose:
            print(f"    [VERBOSE] Starting CAGRA search...")

        distances_gpu, indices_gpu = cagra.search(
            search_params, self._index, queries_gpu, k
        )

        # Synchronize before converting back
        cp.cuda.Stream.null.synchronize()

        if self.verbose:
            print(f"    [VERBOSE] CAGRA search complete")

        # Convert back to numpy
        indices = cp.asnumpy(indices_gpu).astype('int64')
        distances = cp.asnumpy(distances_gpu).astype('float32')

        return indices, distances

    def set_query_arguments(self, itopk_size: int = 64, search_width: int = 1,
                 algo: str = 'auto'):
        """Set query-time parameters."""
        self.itopk_size = itopk_size
        self.search_width = search_width
        self.algo = algo

    def get_query_arguments(self) -> Dict[str, Any]:
        return {
            'itopk_size': self.itopk_size,
            'search_width': self.search_width,
            'algo': self.algo
        }

    def save_index(self, filepath: str):
        """Save the CAGRA index to a file."""
        if self._index is None:
            raise RuntimeError("Index not built. Call fit() first.")
        import os
        dir_path = os.path.dirname(filepath)
        if dir_path:
            os.makedirs(dir_path, exist_ok=True)

        from cuvs.neighbors import cagra

        # Save index (include_dataset=True to save space, dataset is in original hdf5)
        cagra.save(filepath, self._index, include_dataset=True)

    def load_index(self, filepath: str):
        """Load the CAGRA index from a file."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Index file not found: {filepath}")

        from cuvs.neighbors import cagra

        # Load index
        self._index = cagra.load(filepath)

        # Set dimension from loaded index
        self._d = self._index.dim


class CuvsIVFFlat(BaseANN):
    """CUVS IVF Flat index."""

    def __init__(self, metric: str = 'euclidean', nlist: int = 100, verbose: bool = False):
        """
        Initialize IVF Flat index.

        Args:
            metric: Distance metric ('euclidean', 'inner_product')
            nlist: Number of Voronoi cells
        """
        super().__init__(metric, verbose)
        self.nlist = nlist
        self._index = None
        self._d = None
        self._n = None
        self.nprobe = 10  # Query-time parameter

    @property
    def name(self) -> str:
        return f"cuvs-ivfflat-nlist{self.nlist}"

    def _get_metric_type(self) -> str:
        """Convert metric string to CUVS metric type."""
        if self.metric == 'euclidean':
            return 'sqeuclidean'
        elif self.metric == 'inner_product':
            return 'inner_product'
        else:
            return 'inner_product'

    def fit(self, vectors: np.ndarray):
        """
        Build the IVF Flat index from training vectors.

        Args:
            vectors: Training vectors of shape (n, d)
        """
        self._d = vectors.shape[1]
        self._n = vectors.shape[0]

        # For cosine, normalize vectors
        if self.metric == 'cosine':
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            vectors = vectors / (norms + 1e-10)

        from cuvs.neighbors import ivf_flat
        import cupy as cp

        # Build IVF index
        index_params = ivf_flat.IndexParams(
            metric=self._get_metric_type(),
            n_lists=self.nlist,
            kmeans_n_iters=20,
            kmeans_trainset_fraction=1.0
        )

        self._index = ivf_flat.build(
            index_params,
            cp.asarray(vectors.astype('float32'))
        )

        # Synchronize to ensure build completes
        cp.cuda.Stream.null.synchronize()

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
            print(f"    [VERBOSE] CAGRA query: {queries.shape[0]} queries, k={k}")
            print(f"    [VERBOSE] Search params: itopk_size={self.itopk_size}, search_width={self.search_width}, algo={self.algo}")

        queries = queries.astype('float32')

        # For cosine, normalize queries
        if self.metric == 'cosine':
            norms = np.linalg.norm(queries, axis=1, keepdims=True)
            queries = queries / (norms + 1e-10)

        from cuvs.neighbors import ivf_flat
        import cupy as cp

        queries_gpu = cp.asarray(queries)

        # Set search parameters
        search_params = ivf_flat.SearchParams(n_probes=self.nprobe)

        # Search
        distances_gpu, indices_gpu = ivf_flat.search(
            search_params, self._index, queries_gpu, k
        )

        # Synchronize before converting back
        cp.cuda.Stream.null.synchronize()

        indices = cp.asnumpy(indices_gpu).astype('int64')
        distances = cp.asnumpy(distances_gpu).astype('float32')

        return indices, distances

    def set_query_arguments(self, nprobe: int):
        """Set nprobe parameter for querying."""
        self.nprobe = nprobe

    def get_query_arguments(self) -> Dict[str, Any]:
        return {'nprobe': self.nprobe}

    def save_index(self, filepath: str):
        """Save the IVF Flat index to a file."""
        if self._index is None:
            raise RuntimeError("Index not built. Call fit() first.")
        import os
        dir_path = os.path.dirname(filepath)
        if dir_path:
            os.makedirs(dir_path, exist_ok=True)

        from cuvs.neighbors import ivf_flat

        # Save index (include_dataset=True to save space)
        ivf_flat.save(filepath, self._index, include_dataset=True)

    def load_index(self, filepath: str):
        """Load the IVF Flat index from a file."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Index file not found: {filepath}")

        from cuvs.neighbors import ivf_flat

        # Load index
        self._index = ivf_flat.load(filepath)

        # Set dimension from loaded index
        self._d = self._index.dim
