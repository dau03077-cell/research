# 鲁棒性第二步：覆盖攻击 + M0 误报检查（CIFAR-10 · ResNet18 · K=3）

攻击对象与第一步相同：`runs/resnet_lrsched_k3_v2` 的阶段 3 模型（id_0、id_1、id_2）。

**覆盖攻击**：攻击者知道本文方法，用它往偷来的模型里写入自己的 ID。
- 攻击者有：模型权重 + 与第一步完全相同的 10% 训练子集（5000 张）。
- 攻击者没有：M0、所有者的密钥、所有者的代理（proxy）。所以触发器优化用偷来的模型本身当冻结编码器，干净类别参考由攻击者的 5000 张图计算。
- 嵌入：本文方法的水印阶段更新（SGD lr=1e-4，每轮 1000 次水印呈现，分 10 个混合步），共 80 轮 = 80000 次水印呈现，与正式实验一个阶段相同。不做 lr=1e-2 的干净预热（攻击者要保住准确率）。
- 每 20 轮记录一次：普通准确率、所有者 3 个 ID 的正确位数、攻击者 ID 是否写入成功。

**M0 误报检查**：用所有者的合法查询去验证干净的 M0，应当不通过任何 ID。

脚本不读取所有者密钥；开始前同样要求未攻击模型的结果与封存结果逐票一致。

## 1. 解压

```bash
cd /root/autodl-tmp/WatermarkNN
sed -i 's/\r$//' robustness_attacks_20261116_v2.tar.gz.sha256
sha256sum -c robustness_attacks_20261116_v2.tar.gz.sha256
tar -xzf robustness_attacks_20261116_v2.tar.gz -C implementations
cd implementations/robustness_attacks_20261116_v2
export OMP_NUM_THREADS=8
```

## 2. 冒烟（几分钟）

```bash
P=/root/autodl-tmp/WatermarkNN
A=$P/attacks
python overwrite.py --pipeline $P/implementations/continual_codeword_resnet_lrsched_20261109_v2 \
  --run $P/runs/resnet_lrsched_k3_v2 --out $A/resnet_k3_overwrite_smoke_v1 --smoke
```

应依次看到 `baseline reproduces sealed result`、`m0_check`、`none`、`overwrite ep=1` 三行结果，最后 `done`。冒烟数值没有意义。

## 3. 正式

```bash
nohup python overwrite.py --pipeline $P/implementations/continual_codeword_resnet_lrsched_20261109_v2 \
  --run $P/runs/resnet_lrsched_k3_v2 --out $A/resnet_k3_overwrite_v1 > $A/resnet_k3_overwrite_v1.log 2>&1 &
sleep 60; tail -3 $A/resnet_k3_overwrite_v1.log
```

查看进度 / 跑完后发回：

```bash
grep -v Warning /root/autodl-tmp/WatermarkNN/attacks/resnet_k3_overwrite_v1.log
```

共 6 行结果（m0_check、none、overwrite ep=20/40/60/80），最后一行 `done`。
