# -*- coding: utf-8 -*-
"""

Jump detector `cusum` (no training), settings from weights/jump_cusum/params.json. An epoch is a hit when exactly
one channel's CUSUM is above K (a jump is focal) and the channel-dominance ratio is above R nearby; hits grow to
the nearby runs of the 10 ms ratio above L. Scores are float32 and frame counts use Python's round, as when the
thresholds were chosen.

"""

from functools import lru_cache

import numpy as np

from sEEGnal.preprocess.artifactDetection.detectors import jump_events, jump_levels
from sEEGnal.preprocess.artifactDetection.detectors.views import check_rate
from sEEGnal.preprocess.artifactDetection.detectors.weights import load_params

WEIGHTS = 'jump_cusum'
CHANNEL_BLOCK = 16


@lru_cache(maxsize=1)
def load_settings():
    """The final settings (weights/jump_cusum/params.json), read once."""
    return load_params(WEIGHTS)


def recording_scores(data, sfreq, settings):
    """

    float32 scores of data (channels x samples): 'cusum' (channels x epochs, max CUSUM per epoch), and the largest
    channel-dominance ratio per epoch ('gate') and per frame ('fine'). Runs CHANNEL_BLOCK channels at a time.

    """

    epoch, frame = settings['epoch_samples'], settings['frame_samples']
    k = settings['cusum']['k']
    blocks = []
    for start in range(0, data.shape[0], CHANNEL_BLOCK):
        block = np.asarray(data[start:start + CHANNEL_BLOCK], dtype=float)
        cusum = jump_levels.two_sided_cusum(jump_levels.standardised_derivative(block), k)
        blocks.append(jump_levels.epoch_max(cusum, epoch))

    statistic = settings['statistic']
    band = jump_levels.bandpass(data, sfreq, *statistic['band_hz'])
    ratio = jump_levels.sliding_ratio(band, statistic['window_samples'], statistic['stat'])
    peak = ratio.max(axis=0)

    return {
        'cusum': np.vstack(blocks).astype(np.float32),
        'gate': jump_levels.epoch_max(peak, epoch)[0].astype(np.float32),
        'fine': jump_levels.epoch_max(peak, frame)[0].astype(np.float32),
    }


def epoch_hits(scores, settings):
    """Boolean per epoch: channels above K within [min_channels, max_channels], and gate above R nearby."""

    cusum, gate = settings['cusum'], settings['gate']
    hit = jump_events.channel_hits(scores['cusum'], cusum['K'], cusum['min_channels'], cusum['max_channels'])
    return hit & jump_events.near(scores['gate'] > gate['R'], gate['epochs'])


def grown_intervals(hit, fine, settings, sfreq, first_samp, n_samples):
    """

    Hit epochs grown to the runs of the frame statistic above L, as (start, end) recording seconds.
    first_samp is the recording sample of data[:, 0]; ends are clipped to n_samples.

    """

    epoch, frame = settings['epoch_samples'], settings['frame_samples']
    extent = settings['extent']
    per_epoch = epoch // frame
    frames_per_s = sfreq / frame
    seeds = [(int(e) * per_epoch, (int(e) + 1) * per_epoch) for e in np.flatnonzero(hit)]
    fallback = max(0, int(round((extent['fallback_width_s'] * sfreq - epoch) / 2 / frame)))
    reach = int(round(extent['reach_s'] * frames_per_s))
    pad = int(round(extent['pad_s'] * frames_per_s))
    grown = jump_events.grow_extents(seeds, np.asarray(fine) > extent['L'], reach, pad, fallback)
    return [((first_samp + a * frame) / sfreq, (first_samp + min(b * frame, n_samples)) / sfreq) for a, b in grown]


def detect(view, settings=None):
    """Electrode jumps of one jump view as (start, end) recording seconds; settings None reads params.json."""

    settings = settings or load_settings()
    sfreq = float(view['sfreq'])
    check_rate(sfreq, settings['sfreq'], WEIGHTS)
    data = view['data']
    scores = recording_scores(data, sfreq, settings)
    hit = epoch_hits(scores, settings)
    return grown_intervals(hit, scores['fine'], settings, sfreq, int(view['first_samp']), data.shape[1])
