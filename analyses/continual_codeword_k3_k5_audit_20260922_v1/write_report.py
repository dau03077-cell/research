"""Render archived audit findings from completed read-only audit outputs."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

OUT=Path(__file__).resolve().parent
M0='d21b9e5a9d05d70249c68371399be14ebfa1e973d1541419378f5bd9e918fbfc'


def rows(name):
    with (OUT/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def main():
    stages=rows('stage_summary.csv');identities=rows('identity_results.csv');positions=rows('position_results.csv')
    verification=json.loads((OUT/'verification.json').read_text(encoding='utf-8'))
    files=rows('file_verification.csv');markers=rows('marker_verification.csv');checks=rows('checks.csv');external=rows('external_evidence.csv')
    repairs=rows('download_repairs.csv')
    failed=[x for x in checks if x['status']!='PASS']
    missing=[x for x in external if x['status']!='MATCH' and x['status']!='MATCH_LOCAL_SOURCE']
    final=[x for x in stages if x['K']==x['stage']]
    text=['# 完整方法 K=3 / K=5 本地只读审计与实验汇总','',
          '审计日期：2026-09-22。每个K只有一次完整运行。原始目录各唯一定位于 `artifacts/continual_codeword_full_k3_20260918_v1` 和 `artifacts/continual_codeword_full_k5_20260918_v1`；同时检查了 `artifact`、`artifacts` 及项目内其他候选，没有按修改时间选择。',
          '', '## 审计结论与归档状态','',
          f'共核验 {len(files):,} 个本地结果文件、{len(markers)} 个根/子目录完成标记。下载文件问题 {len(repairs)} 项；语义/重算检查失败 {len(failed)} 项。分析前后重新计算全部原始文件SHA256与文件集合，一致性为 **{verification["original_bytes_unchanged"]}**。',
          '所有写入均限于本次新分析目录；没有训练、模型前向、参数调整、图片生成或新增消融。模型checkpoint/注册资产仅以 `torch.load(weights_only=True, map_location="cpu")` 读取张量和元数据，没有构建模型；PNG只读取和解码。private目录只检查存在性及文件字节哈希，未解析密钥、未输出原文、未复制私有工件。', '']
    text += ['| 实验 | 本地文件数（含根标记） | 其中PNG | 根/子标记数 | 缺失/错哈希/额外文件 |', '|---|---:|---:|---:|---:|']
    for k in ('3','5'):
        fs=[x for x in files if x['K']==k]
        text.append(f'| K={k} | {len(fs):,} | {sum(x["relative_path"].endswith(".png") for x in fs):,} | {sum(x["K"]==k for x in markers)} | {sum(x["K"]==k for x in repairs)} |')
    if not repairs:
        text+=['','根清单与子清单所列文件全部存在，SHA256全部一致，未发现中断下载造成的缺失、截断或损坏；必需工件集合（包含每阶段五个3200张图片池、标签、资产、训练trace、checkpoint和评估原预测）完整。**已下载结果目录无需定向补传。** `download_repairs.csv` 仅有表头，表示无修复项。']
    else:
        text+=['','下载完整性尚未通过；准确服务器相对路径与预期SHA256见 `download_repairs.csv`，不改写完成标记。']
    if failed:
        text+=['','未通过的检查：']+[f'- K={x["K"]} 阶段{x["stage"]} {x["section"]}：{x["detail"]}' for x in failed]
    text+=['','## final_query主结果','',
           '以下全部从每阶段原始top-1逐样本记录重算。逐位置200票，票数最高者胜出，平票取最小类标；恢复的16位代码字必须唯一精确匹配合法注册且身份已激活才接受。无旧协议threshold=14迁移，无用平均图片正确率补偿代码字错误。',
           '', '| 实验 | 阶段 | 普通分类正确/总数 | final_query图片正确/总数 | final_query图片准确率 | 精确身份恢复/已激活 | 全激活前缀恢复 |',
           '|---|---:|---:|---:|---:|---:|---|']
    for x in stages:
        text.append(f'| K={x["K"]} | {x["stage"]} | {x["ordinary_correct"]}/{x["ordinary_total"]} | {x["final_query_correct"]}/{x["final_query_total"]} | {100*float(x["final_query_accuracy"]):.5f}% | {x["final_query_identities_recovered"]}/{x["final_query_identities_total"]} | {"是" if x["final_query_full_active_prefix"]=="True" else "否"} |')
    text+=['','最终阶段单列：','','| 实验 | 普通分类 | final_query图片 | 完整身份恢复 | 聊天参照复核 |','|---|---:|---:|---:|---|']
    expected={'3':('9288','10000','9591','9600','3'),'5':('9302','10000','15958','16000','5')}
    for x in final:
        eq=tuple(x[key] for key in ('ordinary_correct','ordinary_total','final_query_correct','final_query_total','final_query_identities_recovered'))==expected[x['K']]
        text.append(f'| K={x["K"]} | {x["ordinary_correct"]}/{x["ordinary_total"]}（{100*float(x["ordinary_accuracy"]):.2f}%） | {x["final_query_correct"]}/{x["final_query_total"]}（{100*float(x["final_query_accuracy"]):.5f}%） | {x["final_query_identities_recovered"]}/{x["final_query_identities_total"]} | {"一致" if eq else "不一致，以重算为准"} |')
    text+=['','最终阶段final_query分身份：','','| 实验 | 身份 | 正确/总数 | 汉明距离 | 错误位置（1起始） | 精确归因 |','|---|---|---:|---:|---|---|']
    for x in identities:
        if x['split']=='final_query' and x['K']==x['stage']:
            text.append(f'| K={x["K"]} | {x["identity"]} | {x["correct_images"]}/{x["total_images"]} | {x["hamming_distance"]} | {x["error_positions"]} | {x["accepted_identity"] or "拒绝"} |')
    text+=['','`final_query_stage_summary.csv`保留全部阶段；`final_stage_summary.csv`单列最终阶段；`identity_results.csv`和`position_results.csv`保留所有分身份/位置票数、代码字、汉明距离、错误位置及归因（包含未注册查询）。',
           '', '## dev_query及未注册查询','',
           '| 实验 | 阶段 | dev图片正确/总数 | dev精确身份恢复 | 未注册错误接受/代码字查询次数 | 未注册图片前向数 |',
           '|---|---:|---:|---:|---:|---:|']
    for x in stages:
        text.append(f'| K={x["K"]} | {x["stage"]} | {x["dev_query_correct"]}/{x["dev_query_total"]} | {x["dev_query_identities_recovered"]}/{x["dev_query_identities_total"]} | {x["unregistered_false_acceptances"]}/{x["unregistered_trials"]} | {x["unregistered_images"]} |')
    text+=['','一次未注册试验的单位是一个key对应的完整16位置×200张代码字查询，不是单张图片。K3最终阶段只有3个未注册key查询，K5只有5个；逐阶段计数相加分别是6与15个“模型阶段×查询key”评估事件，但同一key/图片池在后续模型上重复评估，**不能把6、15或图片总数视作独立安全试验分母**。K3的合法final查询累计19,200次图片前向对应9,600张独立图片；K5累计48,000次对应16,000张。按身份建立的独立key是各次运行自己的协议，不构成多个独立训练重复。',
           '未注册查询采用与合法查询完全相同的top-1投票和精确匹配判定；来源标签只在判定之后统计错误接受。观察到的零错误接受（如上表）仅描述有限随机未注册patch样本，不能推出普遍零误归因、抵抗自适应伪造或密码学安全。完整链错误归因仍为 `not_tested`。',
           '', '## 继承、冻结与预算核验','',
           '- 本地重算源码清单和各文件SHA256，与两个run、各阶段初始记录及最终checkpoint的源码记录一致；配置与交付锁定K3/K5 full配置一致，均为120轮、seed314159、SGD lr0.0001/momentum0.9/weight_decay0.0005，PSP/TPA权重0.1、margin权重0.5且margin=1。',
           '- 每套运行阶段一均声明并绑定同一个原始M0 SHA256 `'+M0+'`；阶段二起的父文件哈希逐一对照本地立即上一阶段final.pt实际字节，checkpoint内stage/run/active_prefix/config/source/registry均一致。初始模型状态摘要与上一阶段实际张量状态摘要一致。协议 `protocol_parent_hash`/承诺链与实际 `base_checkpoint_sha256` 分开核验，未混同。',
           '- 实际反序列化每阶段16×12×12 RGB patch和16×512代理，核验张量哈希、范围/归一化、编号和注册绑定；用10个干净代理及前阶段旧代理重建每阶段fixed_bank并复算哈希。每阶段初始及最终checkpoint中完整旧资产哈希前缀均一致。PNG内实际中心patch与注册patch量化值一致，跨split同身份位置不变，不同身份位置未共用patch。',
           '- 本地逐行重算全部8阶段共480,000条嵌入训练步骤：每阶段60,000步、每轮普通索引0..49999恰各一次、十个混合步；实际水印身份/位置/图片ID/标签/代理ID与原uniform轮换调度一致；逐样本呈现计数及每轮quota与记录一致。各未加权/加权损失和总目标有限且权重正确。它核验的是服务器日志的内部一致性，不是重新执行训练。',
           '- 每身份触发优化200×128=25,600次呈现；初始化128次，量化PNG后检查3200次，记录中的梯度范数和损失有限；干净参考每类500、共5000次前向单独记账。查询/trigger_opt文件ID未出现在模型嵌入更新引用中，触发优化只引用trigger_opt固定循环索引。',
           '', '| 项目 | K=3 | K=5 |','|---|---:|---:|',
           '| 普通嵌入训练呈现 | 18,000,000 | 30,000,000 |',
           '| 水印嵌入训练呈现 | 360,000 | 600,000 |',
           '| 模型optimizer.step | 180,000 | 300,000 |',
           '| 触发优化呈现 | 76,800 | 128,000 |',
           '| 新代理初始化前向 | 384 | 640 |',
           '| 量化后trigger_opt检查前向 | 9,600 | 16,000 |',
           '| 干净参考前向 | 5,000 | 5,000 |',
           '| 普通test评估前向 | 30,000 | 50,000 |',
           '| 合法dev+final评估前向 | 38,400 | 96,000 |',
           '| 未注册查询前向 | 19,200 | 48,000 |',
           '| 总评估前向 | 87,600 | 194,000 |',
           '', '这些预算相互分列，未将触发准备及评估前向计作普通训练呈现；不宣称与历史基线总算量相同。详见 `training_budgets.csv` 和 `loss_summary.csv`。',
           '', '## 本地可证与服务器记录边界','',
           '**本地重新核验**：文件集合和SHA256、PNG可解码和实际像素哈希/量化patch、标签文件与代码字符号/位置/代理编号、各split文件/像素/记录底图摘要无交集、checkpoint元数据及保存张量哈希、冻结资产链接、源码/配置、日志调度/预算/损失、从原始top-1重算全部报告。底图摘要互异可从清单验证，但未打开private密钥重建被patch遮挡的随机背景。',
           '**仍属于服务器执行记录**：GPU/CUDA环境确实用于本次运行、增强输入摘要对应的实时张量、每次backward的实际梯度/BN行为、模型初始加载过程、推理时eval状态及推理前后未变等。不执行模型前向，所以不能从本地审计独立重新证明这些运行事实；保存张量与日志的一致性已查。完成标记和哈希是完整性链，不是带可信签名的真实性证明。',
           '原始服务器绝对路径保持不变；本地对应文件仅用于分析时映射。M0与普通CIFAR原始输入以及外部预检材料未随本次run下载的部分单列如下；这与已下载run内部文件缺损不同。',
           '', '## 尚缺的外部证据（可定向补充，不要求重新推理）','']
    grouped={}
    for x in missing:
        grouped.setdefault(x['reference'],set()).add(x['K'])
    if grouped:
        text+=['下表路径相对 `/root/autodl-tmp/WatermarkNN/`。`external_evidence.csv`记录预期哈希及状态；不将本地CPU测试记录冒充服务器记录。','','| 适用运行 | 服务器相对路径 | 状态/用途 |','|---|---|---|']
        for ref,ks in sorted(grouped.items()):
            relative=ref.removeprefix('/root/autodl-tmp/WatermarkNN/')
            purpose=('原始M0字节' if relative.startswith('checkpoint/') else '原始CIFAR数据/标签' if relative.startswith('data/') else '服务器预检/测试或先决技术链记录')
            text.append(f'| K={",".join(sorted(ks))} | `{relative}` | 本地缺少；{purpose} |')
        text+=['','K5的先决完整K3根完成标记已能与本地K3实际文件核验；K3的先决技术链根完成标记未包含在本次两个正式run中。补充该标记只核对启动门槛引用；如需另审技术链的全部工件，应另保留其所引用文件，但不影响本报告对正式run预测的重算。']
    else:text+=['本次引用的外部文件均有唯一匹配本地证据。']
    text+=['','## 可归档结论','',
           '在这两次各自从M0独立开始、完整执行所有阶段的记录中，最终阶段的final_query恢复情况如主表所示。K3与K5的run ID、身份密钥指纹/代码字和触发资产不同，K5不是续接K3模型；因此不能把两个K的差异当成严格配对的容量因果实验。每个K仅一次运行，没有训练重复间方差或统计显著性证据。',
           '新方法使用身份×位置学习patch/代理、固定干净参考、PSP/TPA、冻结旧注册资产、uniform回放和输出间隔的完整组合；新触发协议与历史目标颜色协议不同，不能把整体改善全部归因于PSP/TPA，也不能单独证明任一组件贡献。软代理区域不保证数学意义绝对互斥。',
           'final_query按锁定流程在每阶段结束后评估，未进入记录中的优化样本引用；它是本次预定独立背景查询主结果，不能再称从未查看过。如果日后据其结果改方法/参数，必须改标开发用途。dev_query与final_query表分别保留。FedIPR历史写入验证和这里的独立查询评估协议不同，不能直接排名。',
           '本轮仅完成证据核验与结果归档，不安排训练、推理、调参或新的消融。',
           '', '## 文件索引','',
           '- `stage_summary.csv`：逐阶段普通、dev、final及未注册统计。',
           '- `final_query_stage_summary.csv` / `final_stage_summary.csv`：主结果逐阶段/最终阶段表。',
           '- `identity_results.csv` / `position_results.csv`：全部身份/位置重算结果。',
           '- `file_verification.csv` / `marker_verification.csv`：准确本地/服务器路径、SHA256、完成标记核验状态。',
           '- `download_repairs.csv`：损坏/缺失结果工件的定向补传清单；无条目代表无需修复下载。',
           '- `external_evidence.csv`：源码及外部输入/预检/先决记录的证据状态。',
           '- `checks.csv` / `verification.json`：检查结果及执行边界。',
           '- `input_sha256_before.json` / `input_sha256_after.json`：原始全文件集合、大小与SHA256前后快照；只含摘要，无密钥原文。',
           '- `audit.py` / `write_report.py`：可复核分析源码；使用新目录执行，拒绝覆盖既有分析输出。','']
    with (OUT/'report.md').open('x',encoding='utf-8') as f:f.write('\n'.join(text))
    unique=[]
    for ref,ks in sorted(grouped.items()):unique.append(dict(K=','.join(sorted(ks)),server_relative_path=ref.removeprefix('/root/autodl-tmp/WatermarkNN/'),status='EXTERNAL_EVIDENCE_NOT_DOWNLOADED'))
    with (OUT/'missing_external_files.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['K','server_relative_path','status']);w.writeheader();w.writerows(unique)
    paths=sorted(p for p in OUT.iterdir() if p.is_file() and p.name!='SHA256SUMS')
    with (OUT/'SHA256SUMS').open('x',encoding='utf-8') as f:
        for p in paths:f.write(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n')
    print('Report created; no experiment writes.')


if __name__=='__main__':main()
