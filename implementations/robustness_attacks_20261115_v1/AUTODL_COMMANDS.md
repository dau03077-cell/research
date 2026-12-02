# 鲁棒性第一步：微调 + 剪枝（CIFAR-10 · ResNet18 · K=3）

攻击对象：`runs/resnet_lrsched_k3_v2` 的阶段 3 模型（含 id_0、id_1、id_2）。
攻击者：拿到模型权重，加上各类均匀抽取的 10% 训练集（5000 张）。不碰测试集，也不碰触发器密钥。

脚本直接调用产生该 run 的流水线代码（模型加载、查询图片、判定规则都是原样的）。开始攻击前，脚本先把未攻击的模型重测一遍，要求结果与已封存的 `stage_3/evaluation/result.json` 完全一致，否则直接报错退出。

| 攻击 | 设置 |
|---|---|
| 微调 | 全部参数，SGD（momentum 0.9，wd 5e-4），lr = 1e-3 和 1e-2，各 20 轮，每 5 轮测一次 |
| 剪枝 | 全局按权重绝对值剪掉所有卷积层和全连接层的最小权重，剪枝率 10/30/50/70/90%，剪后不再训练 |

## 1. 解压

```bash
cd /root/autodl-tmp/WatermarkNN
sed -i 's/\r$//' robustness_attacks_20261115_v1.tar.gz.sha256
sha256sum -c robustness_attacks_20261115_v1.tar.gz.sha256
tar -xzf robustness_attacks_20261115_v1.tar.gz -C implementations
cd implementations/robustness_attacks_20261115_v1
export OMP_NUM_THREADS=8
```

## 2. 冒烟（几分钟，只验证流程）

```bash
P=/root/autodl-tmp/WatermarkNN
A=$P/attacks
mkdir -p $A
python attack.py --pipeline $P/implementations/continual_codeword_resnet_lrsched_20261109_v2 \
  --run $P/runs/resnet_lrsched_k3_v2 --out $A/resnet_k3_smoke_v1 --smoke
```

要看到 `baseline reproduces sealed result: acc=94.24% id_0:16/16 id_1:16/16 id_2:16/16`，最后打印 `done`。

## 3. 正式

```bash
nohup python attack.py --pipeline $P/implementations/continual_codeword_resnet_lrsched_20261109_v2 \
  --run $P/runs/resnet_lrsched_k3_v2 --out $A/resnet_k3_v1 > $A/resnet_k3_v1.log 2>&1 &
sleep 60; tail -5 $A/resnet_k3_v1.log
```

查看进度：

```bash
cat /root/autodl-tmp/WatermarkNN/attacks/resnet_k3_v1.log | grep -v Warning
```

一共 14 行结果（none 1 行、finetune 8 行、prune 5 行），最后一行是 `done`。

## 4. 发回

把整个日志（上面那条 cat 的输出）发回即可。详细数据在 `$A/resnet_k3_v1/summary.json`。

其余 4 组 run 以后换 `--pipeline` 和 `--run` 就能用同一个脚本跑。
