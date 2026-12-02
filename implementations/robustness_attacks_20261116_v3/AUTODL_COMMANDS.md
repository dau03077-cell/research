# 鲁棒性 v3：补记完整票数 + 精确 p 值（重跑，必须与 v1/v2 逐行一致）

与 v1（微调、剪枝）和 v2（覆盖、M0 误报）是**同一个实验**，只多记两项：
- 每个位置在 10 个类别上的完整票数 `hist`；
- 每个 ID 的精确 p 值 `p_value`（见 `pvalue.py`）。原假设：模型的预测与该 ID 的码字无关。

`--expect` 会逐行核对正确位数、命中图片数、普通分类正确数与旧结果完全一致，不一致直接报错退出。

**判定门槛（事先固定，不再修改）**：p < 0.001 判为该 ID 存在。原来的 16 位精确匹配照常报告，两种判定并列。

## 1. 解压

```bash
cd /root/autodl-tmp/WatermarkNN
sed -i 's/\r$//' robustness_attacks_20261116_v3.tar.gz.sha256
sha256sum -c robustness_attacks_20261116_v3.tar.gz.sha256
tar -xzf robustness_attacks_20261116_v3.tar.gz -C implementations
cd implementations/robustness_attacks_20261116_v3
python pvalue.py
```

最后一行应为 `pvalue self-test ok`。

## 2. 两个脚本依次后台运行（约 45 分钟）

```bash
P=/root/autodl-tmp/WatermarkNN
A=$P/attacks
PIPE=$P/implementations/continual_codeword_resnet_lrsched_20261109_v2
RUN=$P/runs/resnet_lrsched_k3_v2
export OMP_NUM_THREADS=8
nohup sh -c "python attack.py --pipeline $PIPE --run $RUN --out $A/resnet_k3_v3 --expect $A/resnet_k3_v1/results.jsonl && \
python overwrite.py --pipeline $PIPE --run $RUN --out $A/resnet_k3_overwrite_v3 --expect $A/resnet_k3_overwrite_v1/results.jsonl" \
  > $A/resnet_k3_v3.log 2>&1 &
sleep 120; grep -v Warning $A/resnet_k3_v3.log | tail -3
```

## 3. 查看进度 / 跑完后发回

```bash
grep -v Warning /root/autodl-tmp/WatermarkNN/attacks/resnet_k3_v3.log
```

一共 20 行结果：微调和剪枝 14 行，覆盖和 M0 6 行。两个 `done` 都出现才算跑完。
