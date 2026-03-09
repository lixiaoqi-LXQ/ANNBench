"""
Abstract base class for ANN algorithm implementations.
"""
import os
import numpy as np
from abc import ABC, abstractmethod
from typing import Dict, Any, Tuple
import pickle


class BaseANN(ABC):
    """Base class for ANN algorithm implementations."""
    def __init__(self, metric: str = 'euclidean', verbose: bool = False):
        """
        Initialize ANN algorithm.

        Args:
            metric: Distance metric ('euclidean', 'inner_product', 'cosine')
        """
        self.metric = metric
        self.verbose = verbose
        self._index = None
        self._d = None
        self._n = None

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the name of the algorithm."""
        pass

    @abstractmethod
    def fit(self, vectors: np.ndarray):
        """
        Build the index from training vectors.

        Args:
            vectors: Training vectors of shape (n, d)
        """
        pass

    @abstractmethod
    def query(self, queries: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Query the index for k nearest neighbors.

        Args:
            queries: Query vectors of shape (n, d)
            k: Number of neighbors to return

        Returns:
            Tuple of (indices, distances)
                - indices: Indices of neighbors of shape (n, k)
                - distances: Distances to neighbors of shape (n, k)
        """
        pass

    @abstractmethod
    def set_query_arguments(self, **kwargs):
        """
        Set query-time parameters.

        Args:
            **kwargs: Algorithm-specific query parameters
        """
        pass

    @abstractmethod
    def get_query_arguments(self) -> Dict[str, Any]:
        """
        Get current query-time parameters.

        Returns:
            Dictionary of query parameters
        """
        pass

    def cleanup(self):
        """Clean up and free resources."""
        self._index = None

    def save_index(self, filepath: str):
        """
        Save the index to a file.

        Args:
            filepath: Path to save the index file
        """
        raise NotImplementedError("save_index must be implemented by subclass")

    def load_index(self, filepath: str):
        """
        Load the index from a file.

        Args:
            filepath: Path to load the index file from
        """
        raise NotImplementedError("load_index must be implemented by subclass")


def get_metric_type(metric: str):
    """Convert metric string to FAISS metric type."""
    import faiss
    if metric == 'euclidean':
        return faiss.METRIC_L2
    elif metric == 'inner_product':
        return faiss.METRIC_INNER_PRODUCT
    else:
        # For cosine, we normalize vectors and use inner product
        return faiss.METRIC_INNER_PRODUCT
