# -*- coding: utf-8 -*-
"""

Which detector runs for each artifact type and how its intervals become annotations. Detector modules are imported
only when selected, so torch or aeon load only if needed.

"""

import importlib

from sEEGnal.preprocess.artifactDetection.detectors import weights
from sEEGnal.preprocess.artifactDetection.detectors.intervals import to_annotations
from sEEGnal.preprocess.artifactDetection.detectors.views import build_view

ARTIFACT_TYPES = ('jump', 'EOG', 'muscle')
LABELS = {'jump': 'bad_jump', 'EOG': 'bad_EOG', 'muscle': 'bad_muscle'}

_PACKAGE = 'sEEGnal.preprocess.artifactDetection.detectors'
DETECTOR_MODULES = {
    ('muscle', 'tcn'): f'{_PACKAGE}.muscle_tcn',
    ('muscle', 'lgbm'): f'{_PACKAGE}.muscle_lgbm',
    ('jump', 'minirocket'): f'{_PACKAGE}.jump_minirocket',
    ('jump', 'cusum'): f'{_PACKAGE}.jump_cusum',
    ('EOG', 'rules'): f'{_PACKAGE}.eog_rules',
    ('EOG', 'ica_rule'): f'{_PACKAGE}.eog_ica_rule',
}
ALGORITHMS = {artifact: tuple(name for (kind, name) in DETECTOR_MODULES if kind == artifact)
              for artifact in ARTIFACT_TYPES}

# The detector of each type with the best test precision score when none is configured.
DEFAULT_ALGORITHMS = {'jump': 'minirocket', 'EOG': 'rules', 'muscle': 'tcn'}


def artifact_key(key):
    """'eog', 'EOG', 'Muscle'... -> the canonical artifact type name."""
    for artifact in ARTIFACT_TYPES:
        if str(key).lower() == artifact.lower():
            return artifact
    raise ValueError(f"Unknown artifact type {key!r}; valid: {', '.join(ARTIFACT_TYPES)}")


def check_algorithm(artifact, algorithm):
    if algorithm not in ALGORITHMS[artifact]:
        raise ValueError(f"Unknown {artifact} algorithm {algorithm!r}; valid: {', '.join(ALGORITHMS[artifact])}")


def resolve_algorithms(config, overrides=None):
    """

    {artifact: algorithm} for every type: the defaults, replaced by config['artifactDetection']['algorithms'], replaced
    by `overrides` (e.g. {'muscle': 'tcn', 'eog': 'rules'}; None values ignored).

    """

    chosen = dict(DEFAULT_ALGORITHMS)
    configured = (config.get('artifactDetection') or {}).get('algorithms') or {}
    for source in (configured, overrides or {}):
        for key, name in source.items():
            if name is None:
                continue
            artifact = artifact_key(key)
            check_algorithm(artifact, name)
            chosen[artifact] = name
    return chosen


def detector_module(artifact, algorithm):
    """The module of a detector (imported on first use)."""
    return importlib.import_module(DETECTOR_MODULES[(artifact, algorithm)])


def detect_annotations(config, BIDS, artifact, algorithm=None):
    """Annotations of one artifact type on one recording (algorithm None: the configured one). Writes nothing."""

    artifact = artifact_key(artifact)
    if algorithm is None:
        algorithm = resolve_algorithms(config)[artifact]
    check_algorithm(artifact, algorithm)

    weights.set_weights_root((config.get('artifactDetection') or {}).get('weights_dir'))
    view = build_view(config, BIDS, artifact)
    intervals = detector_module(artifact, algorithm).detect(view)
    return to_annotations(intervals, LABELS[artifact])
