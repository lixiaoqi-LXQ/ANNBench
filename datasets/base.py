"""
Abstract base class for dataset implementations.
"""
import numpy as np
from abc import ABC, abstractmethod
from typing import Tuple, Optional


class BaseDataset(ABC):
    """Base class for dataset implementations."""

    def __init__(self, path: str):
        """
        Initialize the dataset.

        Args:
            path: Path to the dataset file
        """
        self.path = path
        self._train = None
        self._test = None
        self._neighbors = None
        self._distances = None

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Return the dimensionality of vectors."""
        pass

    @property
    @abstractmethod
    def n_train(self) -> int:
        """Return the number of training vectors."""
        pass

    @property
    @abstractmethod
    def n_test(self) -> int:
        """Return the number of test vectors."""
        pass

    @property
    @abstractmethod
    def n_neighbors(self) -> int:
        """Return the number of ground truth neighbors."""
        pass

    @property
    def train(self) -> np.ndarray:
        """Get training vectors (n_train, dimension)."""
        if self._train is None:
            self._train = self._load_train()
        return self._train

    @property
    def test(self) -> np.ndarray:
        """Get test/query vectors (n_test, dimension)."""
        if self._test is None:
            self._test = self._load_test()
        return self._test

    @property
    def neighbors(self) -> np.ndarray:
        """
        Get ground truth neighbors (n_test, n_neighbors).
        Returns indices of nearest neighbors in training set.
        """
        if self._neighbors is None:
            self._neighbors = self._load_neighbors()
        return self._neighbors

    @property
    def distances(self) -> np.ndarray:
        """
        Get ground truth distances (n_test, n_neighbors).
        Returns distances to nearest neighbors.
        """
        if self._distances is None:
            self._distances = self._load_distances()
        return self._distances

    @abstractmethod
    def _load_train(self) -> np.ndarray:
        """Load training vectors from the dataset."""
        pass

    @abstractmethod
    def _load_test(self) -> np.ndarray:
        """Load test vectors from the dataset."""
        pass

    @abstractmethod
    def _load_neighbors(self) -> np.ndarray:
        """Load ground truth neighbors from the dataset."""
        pass

    @abstractmethod
    def _load_distances(self) -> np.ndarray:
        """Load ground truth distances from the dataset."""
        pass

    @abstractmethod
    def metric(self) -> str:
        """
        Return the distance metric used by the dataset.
        Common values: 'euclidean', 'inner_product', 'cosine'
        """
        pass

    def get_queries_repeated(self, target_size: int) -> np.ndarray:
        """
        Repeat queries to reach target size for QPS testing.

        Args:
            target_size: Target number of queries

        Returns:
            Repeated queries of shape (target_size, dimension)
        """
        queries = self.test
        n_test = queries.shape[0]
        n_repeats = (target_size + n_test - 1) // n_test
        repeated = np.tile(queries, (n_repeats, 1))[:target_size]
        return repeated

    def get_neighbors_repeated(self, target_size: int) -> np.ndarray:
        """
        Repeat neighbors to match repeated queries.

        Args:
            target_size: Target number of queries

        Returns:
            Repeated neighbors of shape (target_size, n_neighbors)
        """
        neighbors = self.neighbors
        n_test = neighbors.shape[0]
        n_repeats = (target_size + n_test - 1) // n_test
        repeated = np.tile(neighbors, (n_repeats, 1))[:target_size]
        return repeated

    def cleanup(self):
        """Clean up loaded data to free memory."""
        self._train = None
        self._test = None
        self._neighbors = None
        self._distances = None
