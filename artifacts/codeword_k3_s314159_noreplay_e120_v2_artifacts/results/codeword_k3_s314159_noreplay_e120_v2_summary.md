# Codeword experiment archive: codeword_k3_s314159_noreplay_e120_v2

## 中文实验归档
本报告仅根据提供的 checkpoint/ledger/evaluation 元数据生成，不代表未记录的源码版本。
统一训练预算：B=1000（来源=ledger）；replay_mode=none（来源=cli_assertion）。

## Experiment purpose
Evaluate cumulative codeword recovery, forgetting, and clean accuracy.

## Method and configuration
- Method: Sequential codeword / no-replay
- Dataset/architecture: CIFAR-10 / ResNet18
- T=3, q=10, L=16, B=1000 (source=ledger), replay_mode=none (source=cli_assertion), samples-per-position=200

## Stage results
| stage | identity observations (symbol accuracy / Hamming) | exact | valid | chain | clean M0 -> Mt (delta pp) |
|---:|---|---|---|---|---|
| 1 | id_0 1.000 / 0; id_1 0.188 / 13; id_2 0.312 / 11 | id_0=True, id_1=False, id_2=False | id_0=True, id_1=False, id_2=False | accepted | 92.62000274658203 -> 92.69999694824219 (0.07999420166015625) |
| 2 | id_0 0.500 / 8; id_1 1.000 / 0; id_2 0.125 / 14 | id_0=False, id_1=True, id_2=False | id_0=False, id_1=True, id_2=False | chain_anomaly_rejected | 92.62000274658203 -> 92.87999725341797 (0.2599945068359375) |
| 3 | id_0 0.188 / 13; id_1 0.312 / 11; id_2 1.000 / 0 | id_0=False, id_1=False, id_2=True | id_0=False, id_1=False, id_2=True | chain_anomaly_rejected | 92.62000274658203 -> 92.83999633789062 (0.21999359130859375) |

## Clean curve
| stage | M0 | Mt | delta (pp) |
|---:|---:|---:|---:|
| 1 | 92.62000274658203 | 92.69999694824219 | 0.07999420166015625 |
| 2 | 92.62000274658203 | 92.87999725341797 | 0.2599945068359375 |
| 3 | 92.62000274658203 | 92.83999633789062 | 0.21999359130859375 |

## Prefix and decoy limits
- Ordered prefix claims use chain_status and complete_prefix_recovery_rate.
- Sequential no-replay is a catastrophic-forgetting baseline.
- stage 1: exact=id_0; forgotten=id_1, id_2; chain=accepted.
- stage 2: exact=id_1; forgotten=id_0, id_2; chain=chain_anomaly_rejected.
- stage 3: exact=id_2; forgotten=id_0, id_1; chain=chain_anomaly_rejected.
- Decoys observed: 20; pilot diagnostic only. Do not interpret this as final FPR.

## Conclusions and boundaries
- Claimable: hashes and metrics recorded by the supplied inputs.
- Not claimable: exact historical source reproduction without a recorded Git SHA.
- source_git_provenance: `retrospective_unavailable`

## Inputs and SHA-256
| role | path | sha256 |
|---|---|---|
| manifest | `/root/autodl-tmp/WatermarkNN/data/codeword_k3_s314159_train_v2/codeword_manifest.json` | `61f044d619ab9d7d3e5d420a17d19170abd4beda06bb6e1ae5acfc6dc72ff200` |
| m0_checkpoint | `/root/autodl-tmp/WatermarkNN/checkpoint/model_nowm_smoke.t7` | `d21b9e5a9d05d70249c68371399be14ebfa1e973d1541419378f5bd9e918fbfc` |
| stage_1_checkpoint | `/root/autodl-tmp/WatermarkNN/checkpoint/codeword/M_1_codeword_k3_s314159_stage1_e120_v1.t7` | `9afc19779e8bca827bde46d1ac47c4a7f3ab404cb7c781749226cf9a5f7f69b6` |
| stage_1_log | `/root/autodl-tmp/WatermarkNN/log/log_codeword_k3_s314159_stage1_e120_v1.txt` | `81fda9eea559af749ca6f3ceebde26a027a3aba86c6d67b1dbcc432933934306` |
| stage_1_ledger | `/root/autodl-tmp/WatermarkNN/results/ledger_codeword_k3_s314159_stage1_e120_v1.jsonl` | `d646569869630f1e1e24538598d0bb9e65bc48cab53ef45fa991f2a7f9ce088f` |
| stage_1_evaluation | `/root/autodl-tmp/WatermarkNN/results_codeword/codeword_k3_s314159_stage1_e120_eval_v1.json` | `1ce17d89f7df68c3b2d9b7b37928011d67422b0122cf3f9e8d8e78b2e1e18e22` |
| stage_2_checkpoint | `/root/autodl-tmp/WatermarkNN/checkpoint/codeword/M_2_codeword_k3_s314159_stage2_e120_v2.t7` | `663ad7f0e8e3a32535e5c6daa848e72280e400193d7ce7a44d8d65c9638d94cc` |
| stage_2_log | `/root/autodl-tmp/WatermarkNN/log/log_codeword_k3_s314159_stage2_e120_v2.txt` | `1ce7eb6ef41ac261fd6e9a3aef2307650f3d8f69c387806f0d9583b2cb69d861` |
| stage_2_ledger | `/root/autodl-tmp/WatermarkNN/results/ledger_codeword_k3_s314159_stage2_e120_v2.jsonl` | `c9d3561f48c43280beff16dd735f188c195c2d262b85c432be67e1846b659eaa` |
| stage_2_evaluation | `/root/autodl-tmp/WatermarkNN/results_codeword/codeword_k3_s314159_stage2_e120_eval_v1.json` | `c9857786c622bf2283764379ed78a73864a64b2d7065bc1ccef7c5c9793fd94d` |
| stage_3_checkpoint | `/root/autodl-tmp/WatermarkNN/checkpoint/codeword/M_3_codeword_k3_s314159_stage3_e120_v1.t7` | `afaddf0c7cb3f59e46d42daa573d87fc85020b8834bd102cf7ebb835dff60dfb` |
| stage_3_log | `/root/autodl-tmp/WatermarkNN/log/log_codeword_k3_s314159_stage3_e120_v1.txt` | `0c28a17d1dcd87d077c51db8e55c466dae9c1134f041084052d825ae0f6ab860` |
| stage_3_ledger | `/root/autodl-tmp/WatermarkNN/results/ledger_codeword_k3_s314159_stage3_e120_v1.jsonl` | `ce8cab9d631fc90ab689e1ea525ca4b7008d2a9efdb7783544d57bd0d6005dc9` |
| stage_3_evaluation | `/root/autodl-tmp/WatermarkNN/results_codeword/codeword_k3_s314159_stage3_e120_eval_v1.json` | `db194ab7f66504518e98a5ec4097a680454d7bc6301cd2def802f3e522a47e4d` |
