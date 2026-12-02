# 第一步：训练 CIFAR-100 · ConvNeXt-T 的无水印 M0

配方与 CIFAR-10 的 ConvNeXt-T M0（convnext_m0_20261109_v1，92.07%）完全相同：AdamW lr=1e-3，wd=0.05，200 轮，5 轮 warmup + 余弦，label smoothing 0.1，drop path 0.1，seed 314159。只改了数据集（CIFAR-100 fine labels）和分类头（100 类）。

数据目录沿用 ResNet18 / AlexNet CIFAR-100 用过的 `/root/autodl-tmp/WatermarkNN/data/cifar-100-python`。

## 1. 解压

```bash
cd /root/autodl-tmp/WatermarkNN
sed -i 's/\r$//' cifar100_convnext_m0_20261114_v1.tar.gz.sha256
sha256sum -c cifar100_convnext_m0_20261114_v1.tar.gz.sha256
tar -xzf cifar100_convnext_m0_20261114_v1.tar.gz -C implementations
cd implementations/cifar100_convnext_m0_20261114_v1
export OMP_NUM_THREADS=8
```

## 2. 冒烟（约 1 分钟，只训 20 个 batch）

```bash
M=/root/autodl-tmp/WatermarkNN/m0_runs
python train_m0.py smoke --out $M/cifar100_convnext_smoke_v1
grep params $M/cifar100_convnext_smoke_v1/config.json
```

需要看三点：

1. `params` 约为 2786 万（比 CIFAR-10 版多出 90 个类 × 769 ≈ 7 万）；
2. 打印出一行 `epoch=1/1 ...`，没有报错；
3. 最后打印的 summary 中有 `checkpoint_sha256`。

冒烟精度没有意义。

## 3. 正式 M0（200 轮，时长与 CIFAR-10 版相当）

```bash
M=/root/autodl-tmp/WatermarkNN/m0_runs
nohup python train_m0.py train --out $M/cifar100_convnext_t_m0_v1 > $M/cifar100_convnext_t_m0_v1.log 2>&1 &
sleep 120; tail -3 $M/cifar100_convnext_t_m0_v1.log
```

查看进度：

```bash
tail -2 /root/autodl-tmp/WatermarkNN/m0_runs/cifar100_convnext_t_m0_v1.log
```

## 4. 训完后发回

```bash
cat /root/autodl-tmp/WatermarkNN/m0_runs/cifar100_convnext_t_m0_v1/summary.json
```

我会把 `checkpoint_sha256` 写进 K=3 流水线，再给你第二个包。
