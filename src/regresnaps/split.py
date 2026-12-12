"""The mining / test split used everywhere: rows with index % 10 < 7 are mined, the rest are held out."""
import numpy as np

FOLD, MINE_FOLDS = 10, 7


def mining_rows(n):
    return np.arange(n) % FOLD < MINE_FOLDS


def test_rows(n):
    return ~mining_rows(n)
