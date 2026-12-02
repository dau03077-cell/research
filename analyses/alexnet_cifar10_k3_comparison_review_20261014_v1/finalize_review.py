"""Finalize only this new review directory; historical evidence remains read only."""
import json
import hashlib
from pathlib import Path
OUT=Path(__file__).resolve().parent
WM=OUT.parents[1]
FED=WM.parent/'FedIPR/deliverables/fedipr_ext3200_20260925_v1/FedIPR_ext3200'
if (OUT/'SHA256SUMS').exists():raise FileExistsError('Review already finalized')
intro=r'''# 本次下一步：已有CIFAR-10 clean AlexNet M0包

本文件是2026-10-14审查形成的操作索引和原指令副本，不是新训练版本。原包不变，M0固定120epoch。所有训练命令仅交付，不由本轮执行。

先在WatermarkNN实例运行以下只读状态检查。发现已有运行或合同时，先核验，不创建同名输出、不删除失败目录，也不自动另起训练：

```bash
PROJECT=/root/autodl-tmp/WatermarkNN
for ITEM in \
  "$PROJECT/m0_runs/clean_alexnet_m0_20261009_v1" \
  "$PROJECT/m0_runs/clean_alexnet_m0_20261009_v1_pending_contract.json" \
  "$PROJECT/m0_jobs/clean_alexnet_m0_20261009_v1"; do
  if [ -e "$ITEM" ]; then
    printf 'EXISTS: %s\n' "$ITEM"
    ls -ld "$ITEM"
  else
    printf 'NOT FOUND: %s\n' "$ITEM"
  fi
done
```

若已完成，按下方第6节只读核验并带回来源材料，不要重新训练。若未开始，从第1节顺序操作；源码目录或环境已存在时先核对包内SHA256，不能覆盖解压。CPU测试及preflight输出同样拒绝覆盖；已成功的原记录可核对使用，失败目录保留。当前未连接服务器，无法确认其进度。

以下复制自原M0包说明。路径仍是WatermarkNN实例；FedIPR对照仅为report.md中的待实施方案，不能在旧FedIPR入口上添加虚构的M0参数。

---

'''
source=WM/'implementations/clean_alexnet_m0_20261009_v1/AUTODL_COMMANDS.md'
(OUT/'NEXT_AUTODL_COMMANDS.md').write_text(intro+source.read_text(encoding='utf-8'),encoding='utf-8')
wm=WM/'implementations/continual_codeword_alexnet_k3_20261009_v1'
m0=WM/'implementations/clean_alexnet_m0_20261009_v1'
entries=[('原ResNet正式配置',WM/'artifacts/continual_codeword_full_k3_20260918_v1/run.json',8),
('4096维和严格架构接口',wm/'models/adapter.py',6),('PSP/TPA定义',wm/'method/core.py',36),
('混合损失和BN处理',wm/'method/core.py',92),('冻结、继承和输入审计',wm/'method/pipeline.py',357),
('query统计范围',wm/'method/pipeline.py',463),('新运行密钥与代码字',wm/'method/pipeline.py',94),
('top-1唯一精确身份判定',wm/'method/protocol.py',60),('M0固定120epoch',m0/'train_clean.py',14),
('M0待审查合同',m0/'train_clean.py',166),('FedIPR随机初始化',FED/'run_extended_stage.py',150),
('FedIPR轮次和LR延续',FED/'run_extended_stage.py',267),('FedIPR普通预处理',FED/'utils/datasets.py',23),
('FedIPR水印ToTensor',FED/'utils/datasets.py',165),('FedIPR实际呈现子集',FED/'extension/accounting.py',122),
('FedIPR拼接更新及优化器',FED/'experiments/trainer_private.py',108),('FedIPR分区/理论预算',FED/'utils/continual.py',48),
('FedIPR数据来源与评价边界',FED/'DATA_PLAN.md',1)]
index='# 关键证据位置\n\n完整SHA256及读前后状态见evidence.json。以下为代码/配置事实，不等于服务器执行验收。\n\n| 检查项 | 文件位置 |\n|---|---|\n'
for label,p,line in entries:index+=f'| {label} | [{p.name}:{line}]({p.as_posix()}:{line}) |\n'
(OUT/'EVIDENCE_INDEX.md').write_text(index,encoding='utf-8')
evidence=json.loads((OUT/'evidence.json').read_text(encoding='utf-8'))
for name,row in evidence['evidence_files'].items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==row['sha256_before'],name
for p in OUT.glob('*.md'):assert '???' not in p.read_text(encoding='utf-8'),str(p)
with (OUT/'SHA256SUMS').open('x',encoding='utf-8') as f:
    for p in sorted(OUT.iterdir()):
        if p.is_file() and p.name!='SHA256SUMS':f.write(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n')
print('Review complete; historical evidence unchanged:',len(evidence['evidence_files']))
