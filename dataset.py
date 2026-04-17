import torch
import h5py
import numpy as np
from torch.utils.data import Dataset, DataLoader, DistributedSampler


class HDF5Dataset(Dataset):
    """
    Lazy-loading HDF5 dataset. The file is never fully loaded into memory —
    each worker opens its own file handle after the fork so handles are not
    shared across processes (h5py is not fork-safe).
    """

    def __init__(self, h5_file: str, split: str):
        self.h5_file = h5_file
        self.x_key = f"X_{split}"
        self.y_key = f"y_{split}"
        self._h5 = None  # opened lazily per worker

        # Read only shape metadata on init — no data loaded
        with h5py.File(h5_file, "r") as f:
            self.length = f[self.x_key].shape[0]
            self.spec_length = f[self.x_key].shape[1]

    def _open(self):
        """Open file handle on first access inside a worker process."""
        if self._h5 is None:
            self._h5 = h5py.File(self.h5_file, "r")

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        self._open()
        x = torch.tensor(np.array(self._h5[self.x_key][idx]), dtype=torch.float32)
        y = torch.tensor(int(self._h5[self.y_key][idx]) - 1, dtype=torch.long)
        return x, y

    def __del__(self):
        if self._h5 is not None:
            try:
                self._h5.close()
            except Exception:
                pass


def get_spec_length(h5_file: str) -> int:
    """Return the input sequence length without loading any data."""
    with h5py.File(h5_file, "r") as f:
        return f["X_train"].shape[1]


def get_dataloaders(
    h5_file: str,
    batch_size: int = 256,
    world_size: int = 1,
    rank: int = 0,
    num_workers: int = 8,
    num_classes: int = 230,
    prefetch_factor: int = 4,
):
    """
    Returns lazy DataLoaders for train, val, and test splits.
    Input sequence length is auto-detected from the HDF5 file.

    Args:
        h5_file:        Path to the HDF5 dataset.
        batch_size:     Batch size per GPU.
        world_size:     Total number of GPUs (for DistributedSampler).
        rank:           Current process rank.
        num_workers:    DataLoader worker processes per GPU.
        num_classes:    Number of output classes.
        prefetch_factor: Batches to prefetch per worker.

    Returns:
        train_loader, val_loader, test_loader, num_classes, spec_length
    """
    train_ds = HDF5Dataset(h5_file, "train")
    val_ds   = HDF5Dataset(h5_file, "val")
    test_ds  = HDF5Dataset(h5_file, "test")

    spec_length = train_ds.spec_length  # auto-detected from file

    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True)  if world_size > 1 else None
    val_sampler   = DistributedSampler(val_ds,   num_replicas=world_size, rank=rank, shuffle=False) if world_size > 1 else None
    test_sampler  = DistributedSampler(test_ds,  num_replicas=world_size, rank=rank, shuffle=False) if world_size > 1 else None

    loader_kwargs = dict(
        num_workers=num_workers,
        pin_memory=True,
        prefetch_factor=prefetch_factor,
        persistent_workers=(num_workers > 0),
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size,
        sampler=train_sampler, shuffle=(train_sampler is None),
        drop_last=True, **loader_kwargs,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size,
        sampler=val_sampler, shuffle=False, **loader_kwargs,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size,
        sampler=test_sampler, shuffle=False, **loader_kwargs,
    )

    return train_loader, val_loader, test_loader, num_classes, spec_length
