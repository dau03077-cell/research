# 第一步：训练 ConvNeXt-T 的无水印 M0

本包只训练 M0，不包含水印。M0 训完后，把 `summary.json` 发回来，再进行第二步（K=3 嵌入）。

## 1. 解压

```bash
cd /root/autodl-tmp/WatermarkNN
sed -i 's/\r$//' convnext_m0_20261109_v1.tar.gz.sha256
sha256sum -c convnext_m0_20261109_v1.tar.gz.sha256
tar -xzf convnext_m0_20261109_v1.tar.gz -C implementations
cd implementations/convnext_m0_20261109_v1
export OMP_NUM_THREADS=8
```

## 2. 冒烟（约 1 分钟，只训 20 个 batch）

```bash
M=/root/autodl-tmp/WatermarkNN/m0_runs
mkdir -p $M
python train_m0.py smoke --out $M/convnext_smoke_v1
```

需要看三点：

1. `config.json` 里的 `params` 约为 2780 万；
2. 打印出一行 `epoch=1/1 ...`，没有报错；
3. 最后打印的 summary 中有 `checkpoint_sha256`。

冒烟模型的精度没有意义，不用看。如果出现 `deterministic` 相关的报错，就停下，把报错贴回来。

## 3. 正式 M0（200 轮，预计 3–5 小时）

```bash
M=/root/autodl-tmp/WatermarkNN/m0_runs
nohup python train_m0.py train --out $M/convnext_t_m0_v1 > $M/convnext_t_m0_v1.log 2>&1 &
sleep 120; tail -3 $M/convnext_t_m0_v1.log
```

查看进度：

```bash
tail -2 /root/autodl-tmp/WatermarkNN/m0_runs/convnext_t_m0_v1.log
```

## 4. 训完后发回

```bash
cat /root/autodl-tmp/WatermarkNN/m0_runs/convnext_t_m0_v1/summary.json
```

我会把 `checkpoint_sha256` 写进 K=3 流水线，再给你第二个包。
