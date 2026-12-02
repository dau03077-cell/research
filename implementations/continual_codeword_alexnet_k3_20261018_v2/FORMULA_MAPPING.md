# 公式与迁移边界

本次基于已完成方法的公式对照迁移，未重新声称复现论文源码。历史来源：用户提供的 *MTAttack: Multi-Target Backdoor Attacks Against Large Vision-Language Models*，AAAI-26，式(2)–(5)；原核对记录在旧包 `FORMULA_MAPPING.md`，其哈希保存在本包上游清单。

原论文：固定视觉编码器，PSP按代理余弦相似度进行softmax分类，TPA将触发样本特征拉近代理；联合优化触发器/代理后做视觉指令微调。本文的连续身份、分类CE、10个干净代理和训练期PSP/TPA是本项目适配，不是原论文原生机制。

令 u=normalize(h(x))，p=normalize(P)，身份k位置j的代理索引为10+16k+j−1，j从1开始。本包唯一必要特征变动是 h 为原AlexNet分类头之前4096维展平激活，无投影。

| 计算 | 实现及保留公式 |
|---|---|
| PSP | `CE(u @ p.T / 0.1, proxy_id)`，实际批次均值 |
| TPA | `mean(sum((u-p[proxy_id])**2, dim=1))` |
| 触发优化 | PSP+TPA；只更新新16个12×12 RGB patch和新16个代理；M0及旧代理冻结，保留输入梯度 |
| 嵌入混合更新 | CE_clean+CE_wm+0.1 PSP+0.1 TPA+0.5 margin；非混合步仅CE_clean |
| 输出间隔 | `mean(max(0, 1 - z_y + max(z_non_y)))`；旧legacy函数原样保留 |
| 代理空间 | 10个M0干净类代理+已激活身份×16代理；归一化余弦与L2关系不依赖512维这个常数 |
| BN | 普通批更新统计；水印批冻结统计；eval不更新模型或BN |

本次没有修改以上公式、系数、步数或增强规则。实际AlexNet测试分别验证每个损失对首层卷积的非零有限梯度、对patch/新代理的梯度、全目标混合更新与独立手写公式一致、旧资产不变及三阶段真实保存加载。源码差异可见 `audit/PARENT_SOURCE.diff`。

4096维代理改变了特征空间本身；公式可执行迁移不等于效果等价。Passport block自身scale/bias沿架构保留，但不引入FedIPR签名损失。软代理区域没有几何不重叠或梯度不冲突保证；所有身份仍使用同一中心mask，没有新增图像空间区域隔离。
