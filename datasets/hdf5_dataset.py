"""
HDF5 dataset implementation.
Supports HDF5 format datasets with standard ANN benchmark structure.
"""
import h5py
import numpy as np
from typing import Optional
from .base import BaseDataset


class HDF5Dataset(BaseDataset):
    """HDF5 format dataset implementation."""

    def __init__(self, path: str, metric: Optional[str] = None):
        """
        Initialize HDF5 dataset.

        Args:
            path: Path to the HDF5 file
            metric: Distance metric to use. If None, inferred from filename.
        """
        super().__init__(path)
        self._h5_file: Optional[h5py.File] = None
        self._metric = metric

    def _open_file(self) -> h5py.File:
        """Open the HDF5 file."""
        if self._h5_file is None:
            self._h5_file = h5py.File(self.path, 'r')
        return self._h5_file

    @property
    def dimension(self) -> int:
        """Return the dimensionality of vectors."""
        f = self._open_file()
        return f['train'].shape[1]

    @property
    def n_train(self) -> int:
        """Return the number of training vectors."""
        f = self._open_file()
        return f['train'].shape[0]

    @property
    def n_test(self) -> int:
        """Return the number of test vectors."""
        f = self._open_file()
        return f['test'].shape[0]

    @property
    def n_neighbors(self) -> int:
        """Return the number of ground truth neighbors."""
        f = self._open_file()
        return f['neighbors'].shape[1]

    def _normalize_if_needed(self, data: np.ndarray, metric: str) -> np.ndarray:
        """
        Normalize data if needed to prevent overflow in GPU operations.

        For euclidean metric: check data range and normalize if values are too large.
        For cosine and inner_product metrics: no normalization here (handled by algorithms).

        Args:
            data: Input data array
            metric: Distance metric being used

        Returns:
            Normalized or original data as float32
        """
        data = data.astype('float32')

        # For cosine and inner_product, algorithms will handle normalization
        if metric in ('cosine', 'inner_product'):
            return data

        # For euclidean, check if data range is too large
        # Large values can cause overflow in distance calculations
        max_val = np.abs(data).max()
        if max_val > 1e6:
            # Normalize to prevent overflow
            # Note: this scales all distances by 1/max_val^2 for euclidean
            # The relative ordering of neighbors is preserved
            print(f"    Normalizing data (max value: {max_val:.2e}) to prevent overflow")
            data = data / (max_val + 1e-10)

        return data

    def _load_train(self) -> np.ndarray:
        """Load training vectors from the dataset."""
        f = self._open_file()
        data = np.array(f['train'][:])
        return self._normalize_if_needed(data, self.metric())

    def _load_test(self) -> np.ndarray:
        """Load test vectors from the dataset."""
        f = self._open_file()
        data = np.array(f['test'][:])
        return self._normalize_if_needed(data, self.metric())

    def _load_neighbors(self) -> np.ndarray:
        """Load ground truth neighbors from the dataset."""
        f = self._open_file()
        return np.array(f['neighbors'][:]).astype('int64')

    def _load_distances(self) -> np.ndarray:
        """Load ground truth distances from the dataset."""
        f = self._open_file()
        return np.array(f['distances'][:]).astype('float32')

    def metric(self) -> str:
        """Return the distance metric used by the dataset."""
        if self._metric is not None:
            return self._metric

        # Infer from filename
        if 'euclidean' in self.path.lower():
            return 'euclidean'
        elif 'cosine' in self.path.lower():
            return 'cosine'
        elif 'inner' in self.path.lower() or 'ip' in self.path.lower():
            return 'inner_product'
        else:
            return 'euclidean'  # Default

    def cleanup(self):
        """Clean up and close the HDF5 file."""
        super().cleanup()
        if self._h5_file is not None:
            self._h5_file.close()
            self._h5_file = None
