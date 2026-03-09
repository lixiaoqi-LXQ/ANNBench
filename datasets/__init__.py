"""
Dataset abstraction layer for ANN benchmarks.
Supports HDF5 and FBin/IBin formats, designed to be extensible for other formats.
"""
from .base import BaseDataset
from .hdf5_dataset import HDF5Dataset
from .fbin_dataset import FBinDataset

__all__ = ['BaseDataset', 'HDF5Dataset', 'FBinDataset']
