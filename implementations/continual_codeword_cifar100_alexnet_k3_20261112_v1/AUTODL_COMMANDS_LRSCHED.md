# CIFAR-100 · AlexNet · K=3（方案 A）

流水线与 CIFAR-10 的 ResNet18 K=3 v2 相同，只换了数据集和模型：

| 项目 | CIFAR-10 v2 | 本包 |
|---|---|---|
| 数据 | CIFAR-10 | CIFAR-100（fine labels，100 类） |
| 模型 / 分类头 | PreAct ResNet18，10 类 | AlexNet（FedIPR 同款，特征 4096 维），100 类 |
| M0 | model_nowm_smoke.t7（92.62%） | m0_runs/cifar100_alexnet_m0_v1/final_m0.pt（68.21%） |
| 码字 | 16 位，每位 0–9 | 相同；符号 s 对应 CIFAR-100 的第 s 类（类别 0–9） |
| 干净类别参考 | 10 个类 | 这 10 个符号类（每类取 500 张训练图，CIFAR-100 每类正好 500 张） |
| 判定 | 逐位多数票，精确匹配 | 相同；top-1 落在 10 个符号类之外的票可以出现，但不可能匹配任何码字符号 |
| 学习率调度、回放、预算 | — | 完全相同 |

结果文件里每个位置的 `votes` 多了一项 `other`，表示落在 10 个符号类之外的票数。

## 1. 解压

```bash
cd /root/autodl-tmp/WatermarkNN
sed -i 's/\r$//' continual_codeword_cifar100_alexnet_k3_20261112_v1.tar.gz.sha256
sha256sum -c continual_codeword_cifar100_alexnet_k3_20261112_v1.tar.gz.sha256
tar -xzf continual_codeword_cifar100_alexnet_k3_20261112_v1.tar.gz -C implementations
cd implementations/continual_codeword_cifar100_alexnet_k3_20261112_v1
export OMP_NUM_THREADS=8
```

## 2. 单测与预检

```bash
PROJECT=/root/autodl-tmp/WatermarkNN
D=$PROJECT/diagnostics/cifar100_alexnet_k3_v1
mkdir -p $D
python run_continual.py test --output $D/tests.json 2>&1 | tee $D/tests.log | tail -5
python run_continual.py preflight --project $PROJECT --device cuda --tests $D/tests.json --output $D/preflight.json
python -c "import json;d=json.load(open('$D/preflight.json'));print(d['passed'], d['m0_sha256'][:12])"
```

最后一行应为 `True 4edfb7342cef`。

## 3. 技术链（三阶段各 2 轮）

```bash
TECH=$PROJECT/runs/cifar100_alexnet_tech_v1
python run_continual.py init --config configs/technical.json --project $PROJECT --device cuda \
  --tests $D/tests.json --preflight $D/preflight.json --run $TECH
bash run_chain.sh $TECH 2>&1 | tee $D/tech.log | tail -8
ls $TECH/stage_*/evaluation/result.json $TECH/complete.json
```

## 4. 正式 K=3

```bash
RUN=$PROJECT/runs/cifar100_alexnet_k3_v1
python run_continual.py init --config configs/k3.json --project $PROJECT --device cuda \
  --tests $D/tests.json --preflight $D/preflight.json --prerequisite $TECH --run $RUN
nohup bash run_chain.sh $RUN > $D/k3.log 2>&1 &
sleep 120; tail -3 $D/k3.log
```

## 5. 读结果

```bash
cd /root/autodl-tmp/WatermarkNN/runs/cifar100_alexnet_k3_v1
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
