"""
Selectable artifact detectors of the artifactDetection path, two per artifact type.

| artifact | detectors (default first) |
|----------|---------------------------|
| muscle   | tcn, lgbm                 |
| jump     | minirocket, cusum         |
| EOG      | rules, ica_rule           |

registry picks the detector (keyword arguments of artifact_detection > config['artifactDetection']['algorithms'] >
default). Each detector module exposes detect(view) -> [(start_s, end_s), ...] in recording seconds, run on the view
built by views; settings and trained models are read from config['artifactDetection']['weights_dir'] (see weights).
"""
