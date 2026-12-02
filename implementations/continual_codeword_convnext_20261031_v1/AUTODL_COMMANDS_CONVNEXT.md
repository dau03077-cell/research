# ConvNeXt-T · K=3 执行步骤

只做 K=3。K=5、K=10 等这一项结果确认后再谈。

## 0. 为什么先训 M0

ConvNeXt 没有现成的起点模型。你先要训一个无水印 M0，它的普通分类准确率就是后面所有阶段的保真度基线。
**M0 不达标就不要往下跑。**

## 1. 上传解压（FileZilla 用二进制模式）

```bash
cd /root/autodl-tmp
na=$(sha256sum continual_codeword_convnext_20261031_v1.tar.gz | cut -d' ' -f1)
grep -q "$na" continual_codeword_convnext_20261031_v1.tar.gz.sha256 && echo "checksum OK"
mkdir -p convnext_work
tar -xzf continual_codeword_convnext_20261031_v1.tar.gz -C convnext_work
cd convnext_work/continual_codeword_convnext_20261031_v1
```

## 2. 冒烟：确认模型能跑

```bash
python - <<'PY'
import torch
from method.core import build_model
m = build_model('convnext_t_cifar')
x = torch.randn(2, 3, 32, 32)
print('params(M): %.2f' % (sum(p.numel() for p in m.parameters())/1e6))
print('features:', tuple(m.extract_features(x).shape))
print('logits  :', tuple(m(x).shape))
PY
```

期望：`features: (2, 768)`、`logits: (2, 10)`、参数量约 28M。
**如果 features 不是 768 或参数量差很多，先停下告诉我。**

## 3. 训 ConvNeXt M0（约 2–3 小时）

```bash
PROJECT=/root/autodl-tmp/WatermarkNN
nohup python train_clean_m0.py --project "$PROJECT" --recipe adamw \
      --out "$PROJECT/m0_runs/convnext_t_cifar_20261031_v1" \
      > "$PROJECT/m0_runs/convnext_m0.log" 2>&1 &
```

先看 3 轮，确认 loss 在降：

```bash
tail -5 "$PROJECT/m0_runs/convnext_m0.log"
```

跑完看结果：

```bash
cat "$PROJECT/m0_runs/convnext_t_cifar_20261031_v1/summary.json"
```

**判据：**

| final_test_accuracy | 动作 |
|---|---|
| ≥ 95.5% | 直接用 |
| 94.5–95.5% | 可用，表里如实写 |
| 93–94.5% | 先别往下，把 `epochs.jsonl` 发我 |
| < 93% | 配方或 stem 有问题，停下 |

## 4. 预检

```bash
PROJECT=/root/autodl-tmp/WatermarkNN
M0="$PROJECT/m0_runs/convnext_t_cifar_20261031_v1/final_m0.pt"

python run_continual.py test --output ./diag/tests.json

python run_continual.py preflight --project "$PROJECT" --device cuda \
  --tests ./diag/tests.json --output ./diag/preflight.json \
  --m0 "$M0" --architecture convnext_t_cifar
```

预检会校验：M0 存在、架构被识别为 `convnext_t_cifar`、特征维度是 768。

## 5. 初始化 + 技术链（1 轮/阶段，只查接线）

```bash
PROJECT=/root/autodl-tmp/WatermarkNN
M0="$PROJECT/m0_runs/convnext_t_cifar_20261031_v1/final_m0.pt"
TECH=./diag/tech_run

python run_continual.py init --config configs/technical.json --project "$PROJECT" \
  --device cuda --tests ./diag/tests.json --preflight ./diag/preflight.json \
  --run "$TECH" --architecture convnext_t_cifar

bash run_chain.sh "$TECH" convnext_t_cifar
```

技术链的数值一定很差（每阶段 1 轮），**只看是否跑通、是否生成 3 个阶段的评估文件**。

## 6. 正式 K=3

```bash
PROJECT=/root/autodl-tmp/WatermarkNN
M0="$PROJECT/m0_runs/convnext_t_cifar_20261031_v1/final_m0.pt"
RUN="$PROJECT/runs/convnext_k3_20261031_v1"

python run_continual.py init --config configs/k3_convnext.json --project "$PROJECT" \
  --device cuda --tests ./diag/tests.json --preflight ./diag/preflight.json \
  --prerequisite "$TECH" --run "$RUN" --architecture convnext_t_cifar

nohup bash run_chain.sh "$RUN" convnext_t_cifar > ./diag/convnext_k3.log 2>&1 &
```

约 6–8 小时。跑完后主结果在：

```
$RUN/stage_3/evaluation/result.json
$RUN/actual_budget.json
```

## 7. 要回传的数字

| 项目 | 来源 |
|---|---|
| M0 普通分类 | `m0_runs/.../summary.json` 的 `final_test_accuracy` |
| 阶段 1/2/3 普通分类 | 各 `stage_N/evaluation/result.json` 的 `ordinary_accuracy` |
| 逐身份码字 | 同上，`identities[].positions` 统计 winner 与 target 相等数 |
| 完整恢复 | `full_active_prefix_recovery` |
| 实际预算 | `actual_budget.json` |

## 8. 必须写进论文的三点

1. **ConvNeXt 没有 BatchNorm**。本文的水印前向依赖冻结 BN 运行统计，在这套架构上该机制不存在，
   LN 的参数会被水印梯度直接更新。这是本组实验要检验的核心问题。
2. **stem 被改过**。上游 ConvNeXt 的 4×4 stride-4 stem 会把 32×32 压到 8×8，CIFAR 版改成 3×3 stride-1。
   若与 ImageNet 上的 ConvNeXt 结果比较，必须说明。
3. **M0 配方与 ResNet18 不同**（AdamW vs SGD）。所以跨架构比较只能看“相对各自 M0 的变化”，不能看绝对值。
