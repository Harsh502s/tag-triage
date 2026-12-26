"""Turn tag lists into a binary matrix in vocabulary order."""

import numpy as np


def binarize(tags, vocab: list[str]) -> np.ndarray:
    """Rows of 0/1 per vocabulary tag; tags outside the vocabulary are ignored."""
    index = {t: i for i, t in enumerate(vocab)}
    y = np.zeros((len(tags), len(vocab)), dtype=np.int8)
    for row, items in enumerate(tags):
        for t in items:
            if t in index:
                y[row, index[t]] = 1
    return y
