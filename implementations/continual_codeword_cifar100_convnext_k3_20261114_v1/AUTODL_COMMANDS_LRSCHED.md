# CIFAR-100 · ConvNeXt-T · K=3（方案 A）

流水线与 CIFAR-10 的 ConvNeXt-T K=3（continual_codeword_convnext_k3_20261110_v1）相同，只换了数据集和分类头。CIFAR-100 部分的改动与 ResNet18 / AlexNet 的 CIFAR-100 包逐行一致：

| 项目 | CIFAR-10 ConvNeXt-T | 本包 |
|---|---|---|
| 数据 | CIFAR-10 | CIFAR-100（fine labels，100 类） |
| 分类头 | 768→10 | 768→100 |
| M0 | m0_runs/convnext_t_m0_v1/final_m0.pt（92.07%） | m0_runs/cifar100_convnext_t_m0_v1/final_m0.pt（68.80%） |
| 码字 | 16 位，每位 0–9 | 相同；符号 s 对应 CIFAR-100 的第 s 类（类别 0–9） |
| 干净类别参考 | 10 个类 | 这 10 个符号类（每类 500 张训练图） |
| 判定 | 逐位多数票，精确匹配 | 相同；落在 10 个符号类之外的 top-1 计入 `other`，不可能匹配码字 |
| 学习率调度、回放、预算 | — | 完全相同（每阶段 40 轮干净 lr=1e-2 + 80 轮水印 lr=1e-4，总预算 240000） |

## 1. 解压

```bash
cd /root/autodl-tmp/WatermarkNN
sed -i 's/\r$//' continual_codeword_cifar100_convnext_k3_20261114_v1.tar.gz.sha256
sha256sum -c continual_codeword_cifar100_convnext_k3_20261114_v1.tar.gz.sha256
tar -xzf continual_codeword_cifar100_convnext_k3_20261114_v1.tar.gz -C implementations
cd implementations/continual_codeword_cifar100_convnext_k3_20261114_v1
export OMP_NUM_THREADS=8
```

## 2. 单测与预检

```bash
PROJECT=/root/autodl-tmp/WatermarkNN
D=$PROJECT/diagnostics/cifar100_convnext_k3_v1
mkdir -p $D
python run_continual.py test --output $D/tests.json 2>&1 | tee $D/tests.log | tail -5
python run_continual.py preflight --project $PROJECT --device cuda --tests $D/tests.json --output $D/preflight.json
python -c "import json;d=json.load(open('$D/preflight.json'));print(d['passed'], d['m0_sha256'][:12])"
```

单测应为 `Ran 13 tests ... OK`，最后一行应为 `True d7d926654255`。

## 3. 技术链（三阶段各 2 轮）

```bash
TECH=$PROJECT/runs/cifar100_convnext_tech_v1
python run_continual.py init --config configs/technical.json --project $PROJECT --device cuda \
  --tests $D/tests.json --preflight $D/preflight.json --run $TECH
bash run_chain.sh $TECH 2>&1 | tee $D/tech.log | tail -8
ls $TECH/stage_*/evaluation/result.json $TECH/complete.json
```

## 4. 正式 K=3

```bash
RUN=$PROJECT/runs/cifar100_convnext_k3_v1
python run_continual.py init --config configs/k3.json --project $PROJECT --device cuda \
  --tests $D/tests.json --preflight $D/preflight.json --prerequisite $TECH --run $RUN
nohup bash run_chain.sh $RUN > $D/k3.log 2>&1 &
sleep 120; tail -3 $D/k3.log
```

查看进度（新开终端也能直接用）：

```bash
L=/root/autodl-tmp/WatermarkNN/diagnostics/cifar100_convnext_k3_v1/k3.log
tail -2 $L; pgrep -f run_chain.sh >/dev/null && echo 运行中 || echo 已结束
```

## 5. 读结果

```bash
cd /root/autodl-tmp/WatermarkNN/runs/cifar100_convnext_k3_v1
for s in 1 2 3; do python -c "
import json;d=json.load(open('stage_$s/evaluation/result.json'))
print('stage $s', d['ordinary_correct'], d['ordinary_count'])
for e in d['identities']:
    if e['split']=='final_query':
        c=sum(p['correct'] for p in e['positions']); n=sum(p['count'] for p in e['positions'])
        print('  ', e['identity'], c, n, sum(p['winner']==p['target'] for p in e['positions']), '/16',
              'other votes', sum(p['votes']['other'] for p in e['positions']))"; done
cat actual_budget.json
```
