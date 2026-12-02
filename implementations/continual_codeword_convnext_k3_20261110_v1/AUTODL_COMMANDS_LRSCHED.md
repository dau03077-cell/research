# ConvNeXt-T · K=3

流水线与 ResNet18 K=3 v2（93.90 / 94.24 / 94.24%）完全相同，只换了模型：

| 项目 | ResNet18 v2 | 本包 |
|---|---|---|
| 模型 | PreAct ResNet18，特征 512 维 | ConvNeXt-T（CIFAR stem），特征 768 维 |
| M0 | checkpoint/model_nowm_smoke.t7（92.62%） | m0_runs/convnext_t_m0_v1/final_m0.pt（92.07%） |
| 学习率调度、码字、回放、预算、判定规则 | — | 完全相同 |

ConvNeXt 没有 BatchNorm，所以水印前向的“冻结 BN 统计”在这个模型上不起作用。这是两个模型之间唯一的机制差别，写论文时要说明。

## 1. 解压

```bash
cd /root/autodl-tmp/WatermarkNN
sed -i 's/\r$//' continual_codeword_convnext_k3_20261110_v1.tar.gz.sha256
sha256sum -c continual_codeword_convnext_k3_20261110_v1.tar.gz.sha256
tar -xzf continual_codeword_convnext_k3_20261110_v1.tar.gz -C implementations
cd implementations/continual_codeword_convnext_k3_20261110_v1
export OMP_NUM_THREADS=8
```

## 2. 单测与预检

```bash
PROJECT=/root/autodl-tmp/WatermarkNN
D=$PROJECT/diagnostics/convnext_k3_v1
mkdir -p $D
python run_continual.py test --output $D/tests.json 2>&1 | tee $D/tests.log | tail -5
python run_continual.py preflight --project $PROJECT --device cuda --tests $D/tests.json --output $D/preflight.json
python -c "import json;d=json.load(open('$D/preflight.json'));print(d['passed'], d['m0_sha256'][:12])"
```

最后一行应为 `True 26755a6900ad`。

## 3. 技术链（三阶段各 2 轮）

```bash
TECH=$PROJECT/runs/convnext_tech_v1
python run_continual.py init --config configs/technical.json --project $PROJECT --device cuda \
  --tests $D/tests.json --preflight $D/preflight.json --run $TECH
bash run_chain.sh $TECH 2>&1 | tee $D/tech.log | tail -8
ls $TECH/stage_*/evaluation/result.json $TECH/complete.json
```

## 4. 正式 K=3

```bash
RUN=$PROJECT/runs/convnext_k3_v1
python run_continual.py init --config configs/k3.json --project $PROJECT --device cuda \
  --tests $D/tests.json --preflight $D/preflight.json --prerequisite $TECH --run $RUN
nohup bash run_chain.sh $RUN > $D/k3.log 2>&1 &
sleep 120; tail -3 $D/k3.log
```

## 5. 读结果

```bash
cd $PROJECT/runs/convnext_k3_v1
for s in 1 2 3; do python -c "
import json;d=json.load(open('stage_$s/evaluation/result.json'))
print('stage $s', d['ordinary_correct'], d['ordinary_count'])
for e in d['identities']:
    if e['split']=='final_query':
        c=sum(p['correct'] for p in e['positions']); n=sum(p['count'] for p in e['positions'])
        print('  ', e['identity'], c, n, sum(p['winner']==p['target'] for p in e['positions']), '/16')"; done
cat actual_budget.json
```
