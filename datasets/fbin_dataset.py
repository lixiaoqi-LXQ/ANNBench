"""
FBin/IBin dataset implementation.
Supports binary float32 (.fbin) and int32 (.ibin) format datasets.
Commonly used in ANN-Bench projects.

File format:
- .fbin: 8 bytes header (uint32: num_vecs, uint32: dim) + float32 data
- .ibin: 8 bytes header (uint32: num_vecs, uint32: dim/k) + int32 data
"""
import numpy as np
from typing import Optional
from pathlib import Path
from .base import BaseDataset


class FBinDataset(BaseDataset):
    """Binary float/int dataset implementation."""

    def __init__(self, path: str, metric: Optional[str] = None):
        """
        Initialize FBin dataset.

        Args:
            path: Path to the dataset directory
            metric: Distance metric to use. If None, inferred from directory name.
        """
        super().__init__(path)
        self._metric = metric

        # Directory containing the dataset files
        if Path(path).is_dir():
            self._dataset_dir = Path(path)
        else:
            # If a file is given, use its parent directory
            self._dataset_dir = Path(path).parent

    def _read_fbin(self, filepath: str) -> np.ndarray:
        """
        Read .fbin format file (float32 vectors).

        Format: [uint32: num_vecs][uint32: dim][float32 * (num_vecs * dim)]

        Args:
            filepath: Path to .fbin file

        Returns:
            numpy array of shape (num_vecs, dim)
        """
        with open(filepath, "rb") as f:
            header = np.fromfile(f, count=2, dtype=np.uint32)
            num_vecs, dim = header[0], header[1]
            data = np.fromfile(f, dtype=np.float32).reshape((num_vecs, dim))
            return data

    def _read_ibin(self, filepath: str) -> np.ndarray:
        """
        Read .ibin format file (int32 indices).

        Format: [uint32: num_vecs][uint32: dim/k][int32 * (num_vecs * dim/k)]

        Args:
            filepath: Path to .ibin file

        Returns:
            numpy array of shape (num_vecs, dim/k) as int64
        """
        with open(filepath, "rb") as f:
            header = np.fromfile(f, count=2, dtype=np.uint32)
            num_vecs, dim = header[0], header[1]
            data = np.fromfile(f, dtype=np.int32).reshape((num_vecs, dim))
            return data.astype('int64')

    def _get_file_path(self, filename: str) -> str:
        """
        Get full path to a dataset file.

        Args:
            filename: Name of the file (e.g., 'train.fbin')

        Returns:
            Full path to the file
        """
        filepath = self._dataset_dir / filename
        if not filepath.exists():
            raise FileNotFoundError(f"Dataset file not found: {filepath}")
        return str(filepath)

    @property
    def dimension(self) -> int:
        """Return the dimensionality of vectors."""
        # Read from train.fbin header to get dimension
        train_path = self._get_file_path('train.fbin')
        with open(train_path, 'rb') as f:
            _, dim = np.fromfile(f, count=2, dtype=np.uint32)
            return int(dim)

    @property
    def n_train(self) -> int:
        """Return the number of training vectors."""
        train_path = self._get_file_path('train.fbin')
        with open(train_path, 'rb') as f:
            num_vecs, _ = np.fromfile(f, count=2, dtype=np.uint32)
            return int(num_vecs)

    @property
    def n_test(self) -> int:
        """Return the number of test vectors."""
        test_path = self._get_file_path('test.fbin')
        with open(test_path, 'rb') as f:
            num_vecs, _ = np.fromfile(f, count=2, dtype=np.uint32)
            return int(num_vecs)

    @property
    def n_neighbors(self) -> int:
        """Return the number of ground truth neighbors."""
        neighbors_path = self._get_file_path('neighbors.ibin')
        with open(neighbors_path, 'rb') as f:
            _, dim = np.fromfile(f, count=2, dtype=np.uint32)
            return int(dim)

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
        train_path = self._get_file_path('train.fbin')
        data = self._read_fbin(train_path)
        return self._normalize_if_needed(data, self.metric())

    def _load_test(self) -> np.ndarray:
        """Load test vectors from the dataset."""
        test_path = self._get_file_path('test.fbin')
        data = self._read_fbin(test_path)
        return self._normalize_if_needed(data, self.metric())

    def _load_neighbors(self) -> np.ndarray:
        """Load ground truth neighbors from the dataset."""
        neighbors_path = self._get_file_path('neighbors.ibin')
        return self._read_ibin(neighbors_path)

    def _load_distances(self) -> np.ndarray:
        """Load ground truth distances from the dataset."""
        distances_path = self._get_file_path('distances.fbin')
        return self._read_fbin(distances_path)

    def metric(self) -> str:
        """Return the distance metric used by the dataset."""
        if self._metric is not None:
            return self._metric

        # Infer from directory name
        dir_name = self._dataset_dir.name.lower()
        if 'euclidean' in dir_name:
            return 'euclidean'
        elif 'cosine' in dir_name:
            return 'cosine'
        elif 'inner' in dir_name or 'ip' in dir_name:
            return 'inner_product'
        else:
            return 'euclidean'  # Default
