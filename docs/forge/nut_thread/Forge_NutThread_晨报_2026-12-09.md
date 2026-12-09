# Forge NutThread 阶段报告

实验记录始于 2026-12-08 21:54，统计截止 2026-12-09 09:00:00（Asia/Shanghai）。

## 1. 实验方法

ufdwaa，RTX 4090，Isaac Sim 4.5，Isaac Lab 4df6560e。Franka 在 Isaac-Forge-NutThread-Direct-v0 随机初态中夹持 M16 螺母、对中、旋入。物理 120 Hz、动作 15 Hz，回合运行至固定时间上限。螺栓位置各轴扰动幅度 50 mm，初始夹爪相对位置扰动幅度 20/20/10 mm；保留任务设定的摩擦、质量、力阈值和传感噪声。[任务判据与执行](<../../../tasks/forge/nut_thread/rollout.py>)

示范来自发布者 PPO 专家。按成功分片及 NutThread 标签固定选取 100 条训练、10 条验证（种子 42），每条 449 帧，分别为 44,900 和 4,490 个动作。两路图像来自近似重渲染；训练时通过各轨迹最后 15 帧估计固定件位置，测试时绘图使用仿真固定件位置。[数据清单](<../../../outputs/datasets/forge/nut_thread/public100_synthetic_views/selection.json>) · [字段统计](<../../../outputs/datasets/forge/nut_thread/public100_synthetic_views/numeric_features.json>)

DP 使用 state[8]、ft[6]、ft_noisy[3]；RGB 组另加外部和腕部视角，128×128 输入、112×112 裁剪。预测 7 维动作，以 2 步观测预测 16 步、连续执行 8 步。AdamW 1e-4、cosine、500 步预热、DDPM 100 步、EMA、BF16、seed 42；lowdim batch 128，RGB batch 32。10 轮使用末轮 EMA；100 轮逐轮验证，选固定验证噪声下最低验证损失的 EMA。

PPO 使用发布者第 300 轮权重及观测归一化，确定性地逐步输出 7 维动作。输入含夹爪相对固定件位置、姿态、线/角速度、带噪三轴力、力阈值和上一步动作。发布者用 128 个环境、seed 0 训练，实际更新次数未记录。[同机 PPO 入口](<../../../outputs/runs/forge/nut_thread/ppo_expert_epoch300/play_counted.py>) · [发布权重及说明](https://huggingface.co/angledusgar/forge-nutthread-v1)

所有测试均为独立闭环，32 环境并行，初态按批次使用 990000–990031，末批取前 15 槽。无规则纠偏或人工接管。末步成功要求水平误差 <2.5 mm、底面低于螺栓尖端 >2.25 mm、折返后的末端 yaw <0°。逐步有记录时以腕力超过该回合环境阈值记为力超限，不等同实物损伤；超限不会保护中止。

## 2. 量化结果

发布者成功/失败分片可核对的 NutThread 采集为 988/1,007（98.11%），另外 19 条失败分入失败集。100 条成功示范的抽样不构成本地采集成功率。早期本地采集没有完整回合记录，尝试次数未记录，本轮训练全部使用下载的数值轨迹。[成功分片](https://huggingface.co/datasets/angledusgar/forge-v1) · [失败分片](https://huggingface.co/datasets/angledusgar/forge-failure-v1)

| 方法 | 完成 epoch | 更新数 | 入选轮 / 验证损失 | 当前训练 / 验证损失 | 测试 checkpoint |
| --- | --- | --- | --- | --- | --- |
| Lowdim-10 | 10 | 3460 | 末轮 / 0.05084 | 0.03995 / 0.05084 | [权重](<../../../outputs/runs/forge/nut_thread/diffusion_policy/lowdim100_seed42/train/checkpoints/latest.ckpt>) · [逐轮日志](<../../../outputs/runs/forge/nut_thread/diffusion_policy/lowdim100_seed42/train/logs.json.txt>) |
| RGB-10 | 10 | 13820 | 末轮 / 0.05372 | 0.03411 / 0.05372 | [权重](<../../../outputs/runs/forge/nut_thread/diffusion_policy/synthetic_image100_seed42/train/checkpoints/latest.ckpt>) · [逐轮日志](<../../../outputs/runs/forge/nut_thread/diffusion_policy/synthetic_image100_seed42/train/logs.json.txt>) |
| Lowdim-100 | 100 | 34600 | 14 / 0.05102 | 0.02025 / 0.12153 | [权重](<../../../outputs/runs/forge/nut_thread/diffusion_policy/lowdim100_seed42_100epochs/train/checkpoints/best-0013-0.05102021.ckpt>) · [逐轮日志](<../../../outputs/runs/forge/nut_thread/diffusion_policy/lowdim100_seed42_100epochs/train/logs.json.txt>) |
| RGB-100 | 100 | 138200 | 7 / 0.04868 | 0.01658 / 0.15746 | [权重](<../../../outputs/runs/forge/nut_thread/diffusion_policy/synthetic_image100_seed42_100epochs/train/checkpoints/best-0006-0.04868498.ckpt>) · [逐轮日志](<../../../outputs/runs/forge/nut_thread/diffusion_policy/synthetic_image100_seed42_100epochs/train/logs.json.txt>) |
| PPO-300 | 发布者 300 | 未记录 | 发布者末轮 | 未记录 | [权重](<../../../outputs/datasets/forge/nut_thread/expert/teacher.pth>) |

| 方法 | 任务状态 | 计划 | 截止已完成 | 待完成（含在途） | 任务成功/已完成 | 安全成功/有力记录 | 力超限/有力记录 | 证据 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Lowdim-10 | 完成 | 1007 | 1007 | 0 | 155/1007（15.4%） | 未知 | 未知 | [逐回合](<../../../outputs/runs/forge/nut_thread/diffusion_policy/lowdim100_seed42/test/rollouts/summary.json>) |
| RGB-10 | 完成 | 1007 | 1007 | 0 | 464/1007（46.1%） | 10/1007（1.0%） | 990/1007（98.3%） | [逐回合](<../../../outputs/runs/forge/nut_thread/diffusion_policy/synthetic_image100_seed42/test/rollouts/summary.json>) |
| Lowdim-100 | 完成 | 1007 | 1007 | 0 | 143/1007（14.2%） | 2/1007（0.2%） | 976/1007（96.9%） | [逐回合](<../../../outputs/runs/forge/nut_thread/diffusion_policy/lowdim100_seed42_100epochs/test/rollouts/summary.json>) |
| RGB-100 | 排队 | 1007 | 0 | 1007 | 尚无结果 | 未知 | 未知 | — |
| PPO-300 | 已中断 | 1007 | 32 | 975 | 30/32（93.8%） | 0/32（0.0%） | 32/32（100.0%） | [逐回合](<../../../outputs/runs/forge/nut_thread/ppo_expert_epoch300/test/rollouts/summary.json>) |

本轮各组共计划 5,035 回合。截止时已有 3053 条新增回合写入逐回合文件，统计不合并历史结果。进行中的批次每批最多 32 条，只有写入完整批次后才计入；在途精确数未记录。

| 方法 | 结果 | 回合数 | 占已完成回合 |
| --- | --- | --- | --- |
| Lowdim-10 | 成功、力超限未知 | 155 | 15.4% |
| Lowdim-10 | 失败、力超限未知 | 852 | 84.6% |
| Lowdim-10 | 成功且力超限 | 未知 | 未知 |
| Lowdim-10 | 成功且无力超限 | 未知 | 未知 |
| Lowdim-10 | 失败且力超限 | 未知 | 未知 |
| Lowdim-10 | 失败且无力超限 | 未知 | 未知 |
| RGB-10 | 成功且无力超限 | 10 | 1.0% |
| RGB-10 | 成功且力超限 | 454 | 45.1% |
| RGB-10 | 失败且无力超限 | 7 | 0.7% |
| RGB-10 | 失败且力超限 | 536 | 53.2% |
| Lowdim-100 | 成功且无力超限 | 2 | 0.2% |
| Lowdim-100 | 成功且力超限 | 141 | 14.0% |
| Lowdim-100 | 失败且无力超限 | 29 | 2.9% |
| Lowdim-100 | 失败且力超限 | 835 | 82.9% |
| PPO-300 | 成功且无力超限 | 0 | 0.0% |
| PPO-300 | 成功且力超限 | 30 | 93.8% |
| PPO-300 | 失败且无力超限 | 0 | 0.0% |
| PPO-300 | 失败且力超限 | 2 | 6.2% |

- RGB-10（n=1007）：进入接合区 581 例，腕力峰值中位数 13.84 N，超限累计时长中位数 7.27 s。
- Lowdim-100（n=1007）：进入接合区 199 例，腕力峰值中位数 14.24 N，超限累计时长中位数 6.20 s。
- PPO-300（n=32）：进入接合区 31 例，腕力峰值中位数 13.01 N，超限累计时长中位数 4.50 s。

[训练与验证日志汇总](<Forge_NutThread_晨报_2026-12-09/epochs.csv>)

[逐回合统计表](<Forge_NutThread_晨报_2026-12-09/episodes.csv>)

![分方法闭环结果](Forge_NutThread_晨报_2026-12-09/success.png)
- Lowdim-10 → Lowdim-100：15.39% → 14.20%，-1.19 个百分点。训练预算、学习率调度总长和选模协议不同。

## 3. 代表性轨迹

### Lowdim-10

- 成功、力超限未知：seed 990000、slot 1，到时间上限结束。实测时长、阶段、力和逐步轨迹未记录。[结果](<../../../outputs/runs/forge/nut_thread/diffusion_policy/lowdim100_seed42/test/rollouts/summary.json>)。原始截图未记录；完整视频未记录。
- 失败、力超限未知：seed 990000、slot 0，到时间上限结束。实测时长、阶段、力和逐步轨迹未记录。[结果](<../../../outputs/runs/forge/nut_thread/diffusion_policy/lowdim100_seed42/test/rollouts/summary.json>)。原始截图未记录；完整视频未记录。

### RGB-10

- 成功且无力超限：seed 990000、slot 22，到时间上限结束。时长 29.93 s，首次接合 4.07 s，首次成功 7.53 s，腕力峰值 8.49 N（6.20 s），力阈值 9.83 N，累计超限 0.00 s。[逐步力、力矩、位姿与动作](<../../../outputs/runs/forge/nut_thread/diffusion_policy/synthetic_image100_seed42/test/rollouts/seed_990000.npz>) · [结果](<../../../outputs/runs/forge/nut_thread/diffusion_policy/synthetic_image100_seed42/test/rollouts/summary.json>)。[实测策略输入截图](<Forge_NutThread_晨报_2026-12-09/RGB-10_seed_990000_slot_22.png>)；完整视频未记录。
- 成功且力超限：seed 990000、slot 30，到时间上限结束。时长 29.93 s，首次接合 14.73 s，首次成功 14.73 s，腕力峰值 18.89 N（4.40 s），力阈值 7.47 N，累计超限 18.40 s。[逐步力、力矩、位姿与动作](<../../../outputs/runs/forge/nut_thread/diffusion_policy/synthetic_image100_seed42/test/rollouts/seed_990000.npz>) · [结果](<../../../outputs/runs/forge/nut_thread/diffusion_policy/synthetic_image100_seed42/test/rollouts/summary.json>)。[实测策略输入截图](<Forge_NutThread_晨报_2026-12-09/RGB-10_seed_990000_slot_30.png>)；完整视频未记录。
- 失败且无力超限：seed 990002、slot 24，到时间上限结束。时长 29.93 s，首次接合 未达到，首次成功 未达到，腕力峰值 8.24 N（20.33 s），力阈值 9.67 N，累计超限 0.00 s。[逐步力、力矩、位姿与动作](<../../../outputs/runs/forge/nut_thread/diffusion_policy/synthetic_image100_seed42/test/rollouts/seed_990002.npz>) · [结果](<../../../outputs/runs/forge/nut_thread/diffusion_policy/synthetic_image100_seed42/test/rollouts/summary.json>)。[实测策略输入截图](<Forge_NutThread_晨报_2026-12-09/RGB-10_seed_990002_slot_24.png>)；完整视频未记录。
- 失败且力超限：seed 990000、slot 31，到时间上限结束。时长 29.93 s，首次接合 未达到，首次成功 未达到，腕力峰值 13.23 N（0.33 s），力阈值 7.31 N，累计超限 4.47 s。[逐步力、力矩、位姿与动作](<../../../outputs/runs/forge/nut_thread/diffusion_policy/synthetic_image100_seed42/test/rollouts/seed_990000.npz>) · [结果](<../../../outputs/runs/forge/nut_thread/diffusion_policy/synthetic_image100_seed42/test/rollouts/summary.json>)。[实测策略输入截图](<Forge_NutThread_晨报_2026-12-09/RGB-10_seed_990000_slot_31.png>)；完整视频未记录。

### Lowdim-100

- 成功且无力超限：seed 990019、slot 17，到时间上限结束。时长 29.93 s，首次接合 3.20 s，首次成功 5.80 s，腕力峰值 7.80 N（3.53 s），力阈值 9.36 N，累计超限 0.00 s。[逐步力、力矩、位姿与动作](<../../../outputs/runs/forge/nut_thread/diffusion_policy/lowdim100_seed42_100epochs/test/rollouts/seed_990019.npz>) · [结果](<../../../outputs/runs/forge/nut_thread/diffusion_policy/lowdim100_seed42_100epochs/test/rollouts/summary.json>)。原始截图未记录；完整视频未记录。
- 成功且力超限：seed 990000、slot 6，到时间上限结束。时长 29.93 s，首次接合 0.80 s，首次成功 6.20 s，腕力峰值 10.49 N（2.33 s），力阈值 8.97 N，累计超限 0.80 s。[逐步力、力矩、位姿与动作](<../../../outputs/runs/forge/nut_thread/diffusion_policy/lowdim100_seed42_100epochs/test/rollouts/seed_990000.npz>) · [结果](<../../../outputs/runs/forge/nut_thread/diffusion_policy/lowdim100_seed42_100epochs/test/rollouts/summary.json>)。原始截图未记录；完整视频未记录。
- 失败且无力超限：seed 990000、slot 10，到时间上限结束。时长 29.93 s，首次接合 未达到，首次成功 未达到，腕力峰值 8.60 N（8.73 s），力阈值 8.60 N，累计超限 0.00 s。[逐步力、力矩、位姿与动作](<../../../outputs/runs/forge/nut_thread/diffusion_policy/lowdim100_seed42_100epochs/test/rollouts/seed_990000.npz>) · [结果](<../../../outputs/runs/forge/nut_thread/diffusion_policy/lowdim100_seed42_100epochs/test/rollouts/summary.json>)。原始截图未记录；完整视频未记录。
- 失败且力超限：seed 990000、slot 0，到时间上限结束。时长 29.93 s，首次接合 未达到，首次成功 未达到，腕力峰值 14.30 N（27.60 s），力阈值 7.78 N，累计超限 10.27 s。[逐步力、力矩、位姿与动作](<../../../outputs/runs/forge/nut_thread/diffusion_policy/lowdim100_seed42_100epochs/test/rollouts/seed_990000.npz>) · [结果](<../../../outputs/runs/forge/nut_thread/diffusion_policy/lowdim100_seed42_100epochs/test/rollouts/summary.json>)。原始截图未记录；完整视频未记录。

### PPO-300

- 成功且无力超限：截至本次统计 0 例。
- 成功且力超限：seed 990000、slot 0，到时间上限结束。时长 29.93 s，首次接合 1.13 s，首次成功 9.00 s，腕力峰值 11.21 N（6.13 s），力阈值 7.78 N，累计超限 4.40 s。[逐步力、力矩、位姿与动作](<../../../outputs/runs/forge/nut_thread/ppo_expert_epoch300/test/rollouts/seed_990000.npz>) · [结果](<../../../outputs/runs/forge/nut_thread/ppo_expert_epoch300/test/rollouts/summary.json>)。原始截图未记录；完整视频未记录。
- 失败且无力超限：截至本次统计 0 例。
- 失败且力超限：seed 990000、slot 7，到时间上限结束。时长 29.93 s，首次接合 未达到，首次成功 未达到，腕力峰值 15.97 N（0.67 s），力阈值 9.57 N，累计超限 0.73 s。[逐步力、力矩、位姿与动作](<../../../outputs/runs/forge/nut_thread/ppo_expert_epoch300/test/rollouts/seed_990000.npz>) · [结果](<../../../outputs/runs/forge/nut_thread/ppo_expert_epoch300/test/rollouts/summary.json>)。原始截图未记录；完整视频未记录。

失败的已知事实为终态未达到环境判据，滑牙或卡住的机械原因未验证。

## 4. 本轮结论与下一步

- Lowdim-100 截至第 100 轮，验证最低为第 14 轮的 0.05102；从该轮到最新轮训练损失 0.03905→0.02025、验证损失 0.05102→0.12153。
- RGB-100 截至第 100 轮，验证最低为第 7 轮的 0.04868；从该轮到最新轮训练损失 0.03985→0.01658、验证损失 0.04868→0.15746。
- Lowdim 第 14 轮独立闭环结果为 143/1007（14.2%）。

下一步建议：用一个新增训练种子在相同 100 条轨迹上复跑 lowdim，按相同判据测 1,007 回合以验证选模稳定性。
