# -*- coding: utf-8 -*-
"""
Where the detectors find their settings (params.json) and trained models (fold<k>.pt, .txt.gz, .npz).

The weights are distributed separately from the package. Each detector's files are looked up, in this order, in the
folder set with set_weights_root (config['artifactDetection']['weights_dir']), in $SEEGNAL_ARTIFACT_WEIGHTS and in
artifactDetection/weights/ of a source checkout. A weights folder may hold <artifact>_<algorithm>/ or
<artifact>/<algorithm>/ subfolders.
"""

import json
import os
from pathlib import Path

WEIGHTS_ROOT = Path(__file__).resolve().parents[1] / 'weights'
WEIGHTS_ENV = 'SEEGNAL_ARTIFACT_WEIGHTS'
_weights_root = None


def set_weights_root(path):
    """Folder with the detectors' weights (None: back to $SEEGNAL_ARTIFACT_WEIGHTS, then the package)."""
    global _weights_root
    _weights_root = Path(path).expanduser() if path else None


def _find(name, pattern, what):
    """First folder of detector `name` that has files matching `pattern`, searched as described above."""
    artifact, _, algorithm = name.partition('_')
    roots = [root for root in (_weights_root, os.environ.get(WEIGHTS_ENV)) if root] + [WEIGHTS_ROOT]
    for root in roots:
        root = Path(root).expanduser()
        for folder in (root / name, root / artifact / algorithm):
            if folder.is_dir() and any(folder.glob(pattern)):
                return folder
    raise FileNotFoundError(f"No {what} for detector {name!r}: set config['artifactDetection']['weights_dir'] or "
                            f"${WEIGHTS_ENV} to the folder with the detectors' weights")


def weights_dir(name):
    """Folder with one detector's settings, e.g. weights_dir('muscle_tcn')."""
    return _find(name, 'params.json', 'settings (params.json)')


def models_dir(name):
    """Folder with one detector's trained models (fold<k>.* files)."""
    return _find(name, 'fold*', 'trained models')


def load_params(name, filename='params.json'):
    """A detector's final settings (JSON)."""
    return json.loads((weights_dir(name) / filename).read_text())
