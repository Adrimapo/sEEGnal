# -*- coding: utf-8 -*-
"""Hysteresis shared by muscle_tcn and muscle_lgbm."""

import numpy as np
import scipy.ndimage


def low_threshold(threshold, low_ratio):
    """Hysteresis low threshold = low_ratio x threshold; None (no hysteresis) for a ratio of 1 or more."""
    return None if low_ratio >= 1 else threshold * low_ratio


def hysteresis(high, low):
    """Boolean mask of the runs of `low | high` that contain at least one `high` element."""
    high = np.asarray(high, bool)
    runs, _ = scipy.ndimage.label(np.asarray(low, bool) | high)
    kept = np.unique(runs[high])
    return np.isin(runs, kept[kept > 0])
