# ResNet18 · K=3 · 修改后的学习率调度

与 9 月 18 日那次运行（92.88%）的唯一区别是嵌入阶段的学习率：

| 项目 | 旧运行 | 本次 |
|---|---|---|
| M0 | model_nowm_smoke.t7（92.62%） | 同一个文件，不重训 |
| 每阶段 | 120 轮，固定 lr=1e-4 | 前 40 轮 lr=1e-2，只训普通任务；后 80 轮开水印，lr 从 1e-2 余弦降到 1e-4 |
| 每阶段水印呈现 | 120,000 | 80,000（K=3 全链 240,000） |
| 码字、patch、判定规则 | — | 不变 |

M0 与 FedIPR ResNet18 用的是同一个文件，所以两边起点相同。

## 1. 上传与解压

FileZilla 使用二进制模式，把 `continual_codeword_resnet_lrsched_20261109_v2.tar.gz` 和 `.sha256` 传到 `/root/autodl-tmp/WatermarkNN/`。

```bash
cd /root/autodl-tmp/WatermarkNN
sed -i 's/\r$//' continual_codeword_resnet_lrsched_20261109_v2.tar.gz.sha256
sha256sum -c continual_codeword_resnet_lrsched_20261109_v2.tar.gz.sha256
mkdir -p implementations
tar -xzf continual_codeword_resnet_lrsched_20261109_v2.tar.gz -C implementations
cd implementations/continual_codeword_resnet_lrsched_20261109_v2
```

## 2. 单测与预检

```bash
PROJECT=/root/autodl-tmp/WatermarkNN
D=$PROJECT/diagnostics/resnet_lrsched_k3_v2
mkdir -p $D
python run_continual.py test --output $D/tests.json 2>&1 | tee $D/tests.log
python run_continual.py preflight --project $PROJECT --device cuda --tests $D/tests.json --output $D/preflight.json
```

单测失败就停，把 `tests.log` 发回。

## 3. 技术链（三阶段各 2 轮：1 轮只训普通任务 + 1 轮开水印，只检查接线）

```bash
python run_continual.py init --config configs/technical.json --project $PROJECT --device cuda \
  --tests $D/tests.json --preflight $D/preflight.json --run $PROJECT/runs/resnet_lrsched_tech_v2
bash run_chain.sh $PROJECT/runs/resnet_lrsched_tech_v2
```

技术链数值没有意义，只看三个阶段是否都生成 `evaluation/result.json`。

## 4. 正式 K=3（约 6–10 小时）

```bash
python run_continual.py init --config configs/k3.json --project $PROJECT --device cuda \
  --tests $D/tests.json --preflight $D/preflight.json \
  --prerequisite $PROJECT/runs/resnet_lrsched_tech_v2 --run $PROJECT/runs/resnet_lrsched_k3_v2
nohup bash run_chain.sh $PROJECT/runs/resnet_lrsched_k3_v2 > $D/k3.log 2>&1 &
tail -f $D/k3.log
```

## 5. 读结果

```bash
cd $PROJECT/runs/resnet_lrsched_k3_v2
for s in 1 2 3; do python -c "
import json;d=json.load(open('stage_$s/evaluation/result.json'))
print('stage $s', d['ordinary_correct'], d['ordinary_count'])
for e in d['identities']:
    if e['split']=='final_query':
        c=sum(p['correct'] for p in e['positions']); n=sum(p['count'] for p in e['positions'])
        print('  ', e['identity'], c, n, sum(p['winner']==p['target'] for p in e['positions']), '/16')"; done
cat actual_budget.json
```

`actual_budget.json` 里的水印呈现应为 240000；对不上说明调度没有生效。
