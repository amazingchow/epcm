"""Walk-forward validation helpers with a purge window."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class RollingTimeSeriesSplitter:
    """Generate rolling train/test splits with a purge gap.

    The splitter uses fixed-size train and test windows. A purge window is inserted
    between train and test indices to reduce temporal leakage from slowly changing
    microstructure states.
    """

    train_window_size: int
    test_window_size: int
    purge_window_size: int = 0
    n_splits: int = 3

    def split(self, n_samples: int):
        """Yield train/test indices for a time-ordered dataset."""

        if n_samples < self.train_window_size + self.test_window_size + self.purge_window_size:
            raise ValueError("Not enough samples for the configured train/test windows.")

        test_span = self.test_window_size
        latest_test_end = n_samples
        earliest_test_end = latest_test_end - (self.n_splits - 1) * test_span
        if earliest_test_end - test_span - self.purge_window_size <= 0:
            raise ValueError("Not enough samples for the configured number of splits.")

        for split_id in range(self.n_splits):
            test_end = earliest_test_end + split_id * test_span
            test_start = test_end - self.test_window_size
            train_end = test_start - self.purge_window_size
            train_start = max(0, train_end - self.train_window_size)
            if train_end <= train_start:
                continue
            yield np.arange(train_start, train_end), np.arange(test_start, test_end)

    def max_splits(self, n_samples: int) -> int:
        """Estimate how many valid splits fit in a dataset."""

        available = n_samples - self.train_window_size - self.purge_window_size
        if available < self.test_window_size:
            return 0
        return available // self.test_window_size
