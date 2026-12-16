# -*- coding: utf-8 -*-
"""

The preprocessed view each detector runs on. It must match the views the detectors' weights
and settings were chosen on. Bad channels come from the derivatives' channels.tsv.

A view is a dict: data (float32, channels x samples), ch_names, sfreq, first_samp, bads, artifact.
Sample i of data is recording second (first_samp + i) / sfreq.

"""

from dataclasses import dataclass

import numpy as np

import sEEGnal.tools.bids_tools as bids_tools
import sEEGnal.tools.mne_tools as mne_tools
from sEEGnal.io.read_bids_files import read_BIDS_files

RESAMPLE_HZ = 500
CROP_SECONDS = 10
# The 58 scalp channels the detectors were trained on (sEEGnal's former configuration list).
TRAINING_CHANNELS = (
    'Fp1', 'Fpz', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8', 'FC5', 'FC1', 'FC2', 'FC6', 'T7', 'C3', 'Cz', 'C4', 'T8',
    'CP5', 'CP1', 'CP2', 'CP6', 'P7', 'P3', 'Pz', 'P4', 'P8', 'POz', 'O1', 'O2', 'AF7', 'AF3', 'AF4', 'AF8', 'F5',
    'F1', 'F2', 'F6', 'FC3', 'FCz', 'FC4', 'C5', 'C1', 'C2', 'C6', 'CP3', 'CP4', 'P5', 'P1', 'P2', 'P6', 'PO3',
    'PO4', 'FT7', 'FT8', 'TP7', 'TP8', 'PO7', 'PO8',
)


@dataclass(frozen=True)
class ViewSpec:
    band: tuple
    bad_channels: str  # 'exclude' or 'interpolate'
    average_reference: bool
    channels: tuple  # empty: the training channels present in the recording


VIEW_SPECS = {
    'muscle': ViewSpec((1.0, 145.0), 'exclude', True, ()),
    'jump': ViewSpec((0.5, 45.0), 'interpolate', True, ()),
    'EOG': ViewSpec((0.5, 15.0), 'interpolate', False, ('Fp1', 'Fpz', 'Fp2')),
}


def check_rate(sfreq, expected, detector):
    """Raise unless a view's rate is the one the detector's settings were chosen on."""
    if float(sfreq) != float(expected):
        raise ValueError(f"{detector} expects {float(expected):g} Hz views, got {float(sfreq):g} Hz")


def bad_channel_names(config, BIDS):
    """Bad channel names from the recording's channels.tsv (prepare_eeg clears info['bads'])."""
    channels = bids_tools.read_channels(config, BIDS)
    return np.array(list(channels.loc[channels['status'] == 'bad', 'name']), dtype=str)


def build_view(config, BIDS, artifact):
    """The view of one recording for `artifact` ('muscle', 'jump' or 'EOG'), as described in the module docstring."""

    spec = VIEW_SPECS[artifact]
    present = set(read_BIDS_files(BIDS, preload=False)[0].ch_names)
    raw = mne_tools.prepare_eeg(
        config, BIDS, preload=True,
        channels_to_include=[c for c in TRAINING_CHANNELS if c in present],
        channels_to_exclude=config['global']['channels_to_exclude'],
        resample_frequency=RESAMPLE_HZ,
        notch_filter=True,
        freq_limits=list(spec.band),
        crop_seconds=CROP_SECONDS,
        metadata_badchannels=True,
        exclude_badchannels=spec.bad_channels == 'exclude',
        interpolate_badchannels=spec.bad_channels == 'interpolate',
        rereference='average' if spec.average_reference else False,
    )
    raw.apply_proj()
    if spec.channels:
        raw.pick(list(spec.channels))

    return {
        'artifact': artifact,
        'sfreq': float(raw.info['sfreq']),
        'first_samp': int(raw.first_samp),
        'ch_names': np.array(raw.ch_names),
        'data': raw.get_data().astype(np.float32),
        'bads': bad_channel_names(config, BIDS),
    }
