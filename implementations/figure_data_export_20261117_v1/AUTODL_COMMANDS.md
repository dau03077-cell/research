# 导出框架图用的真实数据（CIFAR-10 · ResNet18 · K=3）

从正式 run `runs/resnet_lrsched_k3_v2` 导出：
- 登记表：3 个 ID 的真实码字、哈希链 commitment（不读私钥）；
- M0、M1、M2、M3 四个模型，分别用每个 ID（和未注册密钥）的 final_query 查询，黑盒 top-1 投票解码，与整张登记表比对。M1–M3 的结果必须与封存的阶段评估逐票一致，否则报错退出；
- 每个 ID、每个位置 1 张真实查询图，16 块真实补丁，10 张 CIFAR 测试图。

其中“M1 上查询 ID2/ID3”这类跨阶段检查，原流水线没有做过，这次是第一次真实测量。

## 运行（几分钟）

```bash
cd /root/autodl-tmp/WatermarkNN
sed -i 's/\r$//' figure_data_export_20261117_v1.tar.gz.sha256
sha256sum -c figure_data_export_20261117_v1.tar.gz.sha256
tar -xzf figure_data_export_20261117_v1.tar.gz -C implementations
cd implementations/figure_data_export_20261117_v1
P=/root/autodl-tmp/WatermarkNN
python export.py --pipeline $P/implementations/continual_codeword_resnet_lrsched_20261109_v2 \
  --run $P/runs/resnet_lrsched_k3_v2 --out $P/figure_data/resnet_k3_v1 2>&1 | grep -v Warning
```

应打印 M0、M1、M2、M3 四行，最后 `done`。

## 打包下载

```bash
cd /root/autodl-tmp/WatermarkNN/figure_data
tar -czf resnet_k3_figure_data_v1.tar.gz resnet_k3_v1
ls -la resnet_k3_figure_data_v1.tar.gz
```

用 FileZilla（二进制模式）把 `resnet_k3_figure_data_v1.tar.gz` 下载到本地 `D:\research\GitHubBaselines\WatermarkNN\figure_data\`。
