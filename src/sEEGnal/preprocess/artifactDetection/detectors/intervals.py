# -*- coding: utf-8 -*-
"""Event intervals in recording seconds: found in masks, merged, filtered and turned into MNE annotations."""

import mne
import numpy as np


def mask_runs(mask):
    """Half-open (start, stop) index runs where `mask` is True."""
    padded = np.concatenate([[False], np.asarray(mask, dtype=bool), [False]])
    edges = np.flatnonzero(np.diff(padded.astype(np.int8)))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


def mask_to_intervals(mask, rate, first=0):
    """Runs of True as (start, end) recording seconds, end exclusive: element i is second (first + i) / rate."""
    return [((first + a) / rate, (first + b) / rate) for a, b in mask_runs(mask)]


def merge_close(intervals, max_gap=0.0):
    """Sorted events, with those that overlap or are at most max_gap seconds apart merged."""
    out = []
    for start, end in sorted((float(s), float(e)) for s, e in intervals):
        if out and start - out[-1][1] <= max_gap:
            out[-1] = (out[-1][0], max(out[-1][1], end))
        else:
            out.append((start, end))
    return out


def drop_short(intervals, min_len):
    """The events lasting at least min_len seconds."""
    return [(s, e) for s, e in intervals if e - s >= min_len]


def merge_intervals(intervals):
    """Non-empty events, overlapping or touching ones merged."""
    return merge_close([(s, e) for s, e in intervals if float(e) > float(s)])


def to_annotations(intervals, description):
    """One annotation per merged event; onsets in recording seconds."""
    events = merge_intervals(intervals)
    return mne.Annotations(onset=[s for s, _ in events], duration=[e - s for s, e in events],
                           description=[description] * len(events))
