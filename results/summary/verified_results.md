# Verified Results

These results are from completed experiment runs and the final MSc project report.

| Model | Dataset | Metric | Result |
| --- | --- | --- | ---: |
| UMIL baseline | UCF-Crime | AUC@all | 83.28% |
| UMIL baseline | UCF-Crime | AUC@anomaly-only | 62.72% |
| FeatureUMIL | XD-Violence | coarse segment AP | 94.29% |
| FeatureUMIL | XD-Violence | coarse segment AUC | 94.47% |
| FeatureUMIL + CLIP text | XD-Violence | coarse segment AP | 94.19% |
| FeatureUMIL + CLIP text | XD-Violence | semantic mAP | 65.50% |
| FeatureUMIL + CLIP text | XD-Violence | semantic top-1 | 76.00% |

The XD-Violence metrics are coarse segment-level metrics from pre-extracted I3D features, not official frame-level leaderboard metrics.
