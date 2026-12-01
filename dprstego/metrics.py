"""Information measures for hidden bits that come back as real values.

Every hidden value carries one bit in its sign. The receiver turns each recovered
value into a log-likelihood ratio (LLR): its sign is the bit and its size is the
confidence. These functions measure how much information such LLRs deliver.
"""
import math

import numpy as np
from scipy import special


def h2(p):
    """Binary entropy in bits."""
    p = float(np.clip(p, 1e-12, 1 - 1e-12))
    return -p * math.log2(p) - (1 - p) * math.log2(1 - p)


def rate(llr, bits):
    """Information per hidden value (bits) delivered by a decoder that uses these LLRs:

        R = 1 - mean( log2(1 + exp(-s * llr)) ),  s = +1 for bit 1, -1 for bit 0.

    R equals the mutual information when the LLRs are exact, and is lower when they are
    miscalibrated. It is the highest code rate an ideal error-correcting code could use."""
    s = np.where(bits, 1.0, -1.0)
    return 1.0 - np.mean(np.logaddexp(0.0, -s * llr)) / math.log(2.0)


def hard_llr(values, flip_rate):
    """LLRs of plain 0/1 decisions: every bit gets the same confidence."""
    p = float(np.clip(flip_rate, 1e-9, 0.5 - 1e-9))
    return np.where(values > 0, 1.0, -1.0) * math.log((1 - p) / p)


def gaussian_k(gain, sigma):
    """Slope of the LLR for the model  recovered = gain * true + Gaussian error(sigma),
    with the true value standard normal:  P(bit = 1 | y) = Phi(k * y)."""
    return gain / (sigma * math.sqrt(gain * gain + sigma * sigma))


def gaussian_llr(values, k):
    return special.log_ndtr(k * values) - special.log_ndtr(-k * values)


def binned_llr_table(values, bits, n_bins):
    """Measured LLR per bin of the recovered value (equal-count bins). Returns (edges, table)."""
    edges = np.quantile(values, np.linspace(0.0, 1.0, n_bins + 1)[1:-1])
    which = np.digitize(values, edges)
    n1 = np.bincount(which, weights=bits.astype(float), minlength=n_bins)
    n_all = np.bincount(which, minlength=n_bins)
    return edges, np.log((n1 + 0.5) / (n_all - n1 + 0.5))


def apply_llr_table(values, edges, table):
    return table[np.digitize(values, edges)]
