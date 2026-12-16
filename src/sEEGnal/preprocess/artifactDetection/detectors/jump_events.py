# -*- coding: utf-8 -*-
"""

Scores -> events of the jump detectors, as in the code their settings were chosen with. Events are (start, end)
recording seconds, end exclusive.

"""

import numpy as np
from scipy import ndimage

from sEEGnal.preprocess.artifactDetection.detectors.intervals import merge_close


def channel_hits(scores, threshold, min_channels=1, max_channels=None):
    """Boolean per epoch: the number of channels (scores is channels x epochs) above threshold is within bounds."""

    count = (np.atleast_2d(scores) > threshold).sum(axis=0)
    hit = count >= min_channels
    if max_channels is not None:
        hit &= count <= max_channels
    return hit


def near(mask, reach):
    """True where `mask` is True within +-`reach` entries (binary dilation)."""
    return ndimage.binary_dilation(np.asarray(mask, dtype=bool), structure=np.ones(2 * reach + 1, dtype=bool))


def grow_extents(seeds, above, reach, pad=0, fallback_half=0):
    """

    Seed frame ranges grown to the runs of `above` within `reach` frames, padded by `pad`; a seed with no run keeps
    fallback_half frames each side. Returns merged (start, end) frame ranges, end exclusive.

    """

    above = np.asarray(above, dtype=bool)
    n = len(above)
    labels, _ = ndimage.label(above)
    runs = ndimage.find_objects(labels)
    out = []
    for a, b in seeds:
        window = labels[max(0, a - reach):min(n, b + reach)]
        ids = np.unique(window[window > 0])
        if len(ids):
            out += [(max(0, runs[i - 1][0].start - pad), min(n, runs[i - 1][0].stop + pad)) for i in ids]
        else:
            out.append((max(0, a - fallback_half), min(n, b + fallback_half)))
    return [(int(s), int(e)) for s, e in merge_close(out)]


def postprocess(intervals, gap_s=0.0, min_len_s=0.0, dilation_s=0.0, span=None):
    """Gaps < gap_s filled, events < min_len_s dropped, dilation_s added each side, clipped to span (None: no clip)."""

    out = []
    for start, end in merge_close(intervals):
        if out and start - out[-1][1] < gap_s:
            out[-1] = (out[-1][0], max(out[-1][1], end))
        else:
            out.append((start, end))
    out = [(s - dilation_s, e + dilation_s) for s, e in out if e - s >= min_len_s]
    if span is not None:
        out = [(max(s, span[0]), min(e, span[1])) for s, e in out if s < span[1] and e > span[0]]
    return merge_close(out)


def view_span(view):
    """(start, end) recording seconds covered by a view's data."""
    start = view['first_samp'] / view['sfreq']
    return start, start + view['data'].shape[1] / view['sfreq']
