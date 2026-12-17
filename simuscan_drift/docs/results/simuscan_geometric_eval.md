# SimuScan-Drift Evaluation

- data: `C:\Users\hzfq0862\PycharmProjects\drift_simulation\simuscan_drift\runs\simuscan_geometric\dataset`
- image size: 256
- device: cpu
- generated: 2026-12-17T12:35:33.182638+00:00

## Weights

| Label | Path |
|---|---|
| base | `C:\Users\hzfq0862\PycharmProjects\SimuScan-AFMtools\AppAutomatitation\models\geometric.pt` |
| tuned | `C:\Users\hzfq0862\PycharmProjects\drift_simulation\simuscan_drift\runs\simuscan_geometric\finetune\quick\weights\best.pt` |

## Metrics

| Weight | Test set | mAP50-95 (B) | mAP50-95 (M) | mAP50 (B) | mAP50 (M) | Precision (M) | Recall (M) |
|---|---|---|---|---|---|---|---|
| base | test_clean | 0.7508 | - | 1.0000 | - | - | - |
| base | test_drift_medium | 0.7433 | - | 1.0000 | - | - | - |
| base | test_drift_mild | 0.7681 | - | 1.0000 | - | - | - |
| base | test_drift_severe | 0.7468 | - | 0.9632 | - | - | - |
| tuned | test_clean | 0.8582 | - | 1.0000 | - | - | - |
| tuned | test_drift_medium | 0.8194 | - | 1.0000 | - | - | - |
| tuned | test_drift_mild | 0.8657 | - | 1.0000 | - | - | - |
| tuned | test_drift_severe | 0.8285 | - | 0.9901 | - | - | - |

## Change relative to clean test set

| Weight | Test set | Metric | Clean | Drift | Delta |
|---|---|---|---:|---:|---:|
| base | test_drift_medium | mAP50-95 (B) | 0.7508 | 0.7433 | -0.0075 |
| base | test_drift_medium | mAP50 (B) | 1.0000 | 1.0000 | +0.0000 |
| base | test_drift_mild | mAP50-95 (B) | 0.7508 | 0.7681 | +0.0174 |
| base | test_drift_mild | mAP50 (B) | 1.0000 | 1.0000 | +0.0000 |
| base | test_drift_severe | mAP50-95 (B) | 0.7508 | 0.7468 | -0.0040 |
| base | test_drift_severe | mAP50 (B) | 1.0000 | 0.9632 | -0.0368 |
| tuned | test_drift_medium | mAP50-95 (B) | 0.8582 | 0.8194 | -0.0389 |
| tuned | test_drift_medium | mAP50 (B) | 1.0000 | 1.0000 | +0.0000 |
| tuned | test_drift_mild | mAP50-95 (B) | 0.8582 | 0.8657 | +0.0074 |
| tuned | test_drift_mild | mAP50 (B) | 1.0000 | 1.0000 | +0.0000 |
| tuned | test_drift_severe | mAP50-95 (B) | 0.8582 | 0.8285 | -0.0297 |
| tuned | test_drift_severe | mAP50 (B) | 1.0000 | 0.9901 | -0.0099 |

## Fine-tuned minus base

| Test set | Metric | Base | Tuned | Delta |
|---|---|---:|---:|---:|
| test_clean | mAP50-95 (B) | 0.7508 | 0.8582 | +0.1075 |
| test_clean | mAP50 (B) | 1.0000 | 1.0000 | +0.0000 |
| test_drift_medium | mAP50-95 (B) | 0.7433 | 0.8194 | +0.0761 |
| test_drift_medium | mAP50 (B) | 1.0000 | 1.0000 | +0.0000 |
| test_drift_mild | mAP50-95 (B) | 0.7681 | 0.8657 | +0.0975 |
| test_drift_mild | mAP50 (B) | 1.0000 | 1.0000 | +0.0000 |
| test_drift_severe | mAP50-95 (B) | 0.7468 | 0.8285 | +0.0818 |
| test_drift_severe | mAP50 (B) | 0.9632 | 0.9901 | +0.0269 |
