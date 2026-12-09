# Forge NutThread 同机策略评测

实验起始证据时间 2026-12-08 21:54:34；统计截止 2026-12-09 15:10:48，Asia/Shanghai（UTC+8）。

## 1. 实验方法

论文方法 **FORGE** 出自《FORGE: Force-Guided Exploration for Robust Contact-Rich Manipulation under Uncertainty》。本轮采用 Isaac Lab 的 NutThread 实现和 angledusgar 发布的第 300 轮 PPO 专家权重；图表及逐回合数据中的实验编号为 `PPO-300`。98.61% 为本机仿真评测结果。[论文](https://arxiv.org/abs/2408.04587) · [权重来源](https://huggingface.co/angledusgar/forge-nutthread-v1)

ufdwaa 的 RTX 4090，Isaac Sim 4.5，Isaac Lab 提交 `4df6560e187f2cc66685b41b21b259f4485d0c22`。任务为 `Isaac-Forge-NutThread-Direct-v0`，Franka 夹持 M16 螺母，复位随机化后对齐螺栓并旋入。物理频率 120 Hz，控制频率 15 Hz。

每回合更改螺栓位置（各轴噪声幅度 50 mm）及 yaw（中心 120°、范围参数 30°）；末端相对初始位置噪声幅度为 20/20/10 mm，持件位置噪声为 0/3/3 mm。仿真加入腕力和末端位姿观测噪声，随机化摩擦、质量、控制增益、力阈值。[初态配置](<../../../../../../../home/ufdwaa/workspace_pyx/LNP_Locomotion-main/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/direct/factory/factory_tasks_cfg.py>) · [扰动配置](<../../../../../../../home/ufdwaa/workspace_pyx/LNP_Locomotion-main/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/direct/forge/forge_env_cfg.py>)

公开专家 PPO 通过强化学习生成示范，按任务字符串和发布者成功标签筛选。固定 seed 42，原有 50 条加补选 50 条，训练 44,900 个逐步动作；另有 10 条验证、4,490 个动作。两个集合逐轨迹分开。两路 AV1 合成视图各 256×256，在 15 fps 与原始数值轨迹逐帧配对。训练集用末尾 15 帧的末端位置估算螺栓中心，螺母随夹爪运动；闭环绘图用仿真固定件位置。画面不能复核原始物理接触，训练和测试的螺栓定位来源不同。[数据清单](<../../../outputs/datasets/forge/nut_thread/public100_synthetic_views/selection.json>) · [字段](<../../../outputs/datasets/forge/nut_thread/public100_synthetic_views/numeric_features.json>) · [重渲染](<../../../tasks/forge/nut_thread/render_views.py>)

PPO 直接恢复发布者训练 300 轮、种子 0 的权重与观测归一化统计，按采集设定取确定性动作。输入为末端相对固定件的位置、姿态、线与角速度、带噪三轴力、力阈值及上一步动作。每步输出 7 维动作（3 维位置、3 维旋转指令、1 维成功预测）；环境约束 roll/pitch，使用固定件相对动作框架。[同机 player](<../../../outputs/runs/forge/nut_thread/ppo_expert_epoch300/play_counted.py>) · [PPO 权重](<../../../outputs/datasets/forge/nut_thread/expert/teacher.pth>) · [动作实现](<../../../../../../../home/ufdwaa/workspace_pyx/LNP_Locomotion-main/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/direct/forge/forge_env.py>)

DP-BC 使用公开的 state[8]、ft[6]、ft_noisy[3] 预测相同的 7 维动作，RGB 方法附加两个合成视角（128×128 输入、112×112 裁剪）。观测历史 2 步，预测 16 步，执行 8 步后重新推理。两组都缺少专家直接使用的末端相对螺栓位置。训练种子 42，DDPM 100 步，AdamW 1e-4、cosine、warmup 500、EMA、BF16；lowdim batch 128，RGB batch 32。每次训练从头初始化。

10 轮对照用最终 EMA 权重。100 轮实验逐轮在固定的 10 条验证轨迹上计算 EMA 去噪损失，验证采样种子固定为 42，严格取最小值，正式测试仅使用入选权重。10 轮的历史验证为在线模型及随机扩散噪声，两种验证协议的损失不直接求差。

各方法在同一环境独立执行，32 环境一批，批次初态种子 990000–990031；最后一批只纳入预先指定的前 15 个槽位。无人工接管或规则策略纠偏。每回合运行到任务时间上限，最后物理步自动复位前判定。成功须同时满足横向偏差 <2.5 mm、螺母底面低于螺栓顶端 >2.25 mm，以及折返后的末端 yaw <0°。[环境判定](<../../../../../../../home/ufdwaa/workspace_pyx/LNP_Locomotion-main/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/direct/factory/factory_env.py>) · [DP 闭环执行](<../../../tasks/forge/nut_thread/rollout.py>)

本报告把任一控制步平滑腕力三轴范数严格超过该回合环境力阈值定义为力超限违规。该阈值用于奖励，超限不会触发保护停止。未记录实物或仿真结构损坏；安全成功仅指末步成功且全回合未记录力超限。旧 lowdim 10 轮测试只记末步成功，力超限和安全成功均未知。[力阈值配置](<../../../../../../../home/ufdwaa/workspace_pyx/LNP_Locomotion-main/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/direct/forge/forge_tasks_cfg.py>) · [逐步记录](<../../../tasks/forge/nut_thread/eval_trace.py>)

## 2. 量化结果

5 组各计划 1,007 个规范测试回合，本轮新增并完成 5,035 个，进行中 0 个。各组单列，不合并历史结果。每组最后一个物理批次另外 17 个并行槽位超出事先指定的样本量，不参与指标。

公开数据发布者的 NutThread 采集包含 988 个成功和 19 个失败，按发布分片可核对的 1,007 个回合为分母，成功率 98.11%。失败留在单独分片；成功集中随机保留 100 条训练和 10 条验证，其余未抽取。本轮正式训练使用下载的示范，本地规则采集成功率不适用。早期相机采集作业在无逐回合结果时结束，完成尝试数未记录，未纳入训练或闭环测试。[公开成功集](https://huggingface.co/datasets/angledusgar/forge-v1) · [公开失败集](https://huggingface.co/datasets/angledusgar/forge-failure-v1) · [PPO 模型卡](https://huggingface.co/angledusgar/forge-nutthread-v1) · [早期采集日志](<../../../outputs/runs/forge/nut_thread/diffusion_policy/visual50_seed42/collection.log>)

| 方法 | 训练轮数 | 实际更新数 | 入选轮次（从 1 计） | 训练末轮损失 | 入选轮验证损失 | 末轮验证损失 | 配置、日志及实际 checkpoint |
|---|---:|---:|---:|---:|---:|---:|---|
| FORGE | 300（发布者） | 未记录 | 300 | 未记录 | 未记录 | 未记录 | [PPO 配置](<../../../../../../../home/ufdwaa/workspace_pyx/LNP_Locomotion-main/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/direct/forge/agents/rl_games_ppo_cfg_nut_thread.yaml>) · [本机日志](<../../../outputs/runs/forge/nut_thread/ppo_expert_epoch300/test.log>) |
| Lowdim-10 | 10 | 3,460 | 10 | 0.03995 | 0.05084 | 0.05084 | [配置](<../../../outputs/runs/forge/nut_thread/diffusion_policy/lowdim100_seed42/train/.hydra/config.yaml>) · [训练](<../../../outputs/runs/forge/nut_thread/diffusion_policy/lowdim100_seed42/train/logs.json.txt>) · [权重](<../../../outputs/runs/forge/nut_thread/diffusion_policy/lowdim100_seed42/train/checkpoints/latest.ckpt>) · [测试](<../../../outputs/runs/forge/nut_thread/diffusion_policy/lowdim100_seed42/test/eval_log.json>) |
| RGB-10 | 10 | 13,820 | 10 | 0.03411 | 0.05372 | 0.05372 | [配置](<../../../outputs/runs/forge/nut_thread/diffusion_policy/synthetic_image100_seed42/train/.hydra/config.yaml>) · [训练](<../../../outputs/runs/forge/nut_thread/diffusion_policy/synthetic_image100_seed42/train/logs.json.txt>) · [权重](<../../../outputs/runs/forge/nut_thread/diffusion_policy/synthetic_image100_seed42/train/checkpoints/latest.ckpt>) · [测试](<../../../outputs/runs/forge/nut_thread/diffusion_policy/synthetic_image100_seed42/test/eval_log.json>) |
| Lowdim-100 | 100 | 34,600 | 14 | 0.02025 | 0.05102 | 0.12153 | [配置](<../../../outputs/runs/forge/nut_thread/diffusion_policy/lowdim100_seed42_100epochs/train/.hydra/config.yaml>) · [训练](<../../../outputs/runs/forge/nut_thread/diffusion_policy/lowdim100_seed42_100epochs/train/logs.json.txt>) · [权重](<../../../outputs/runs/forge/nut_thread/diffusion_policy/lowdim100_seed42_100epochs/train/checkpoints/best-0013-0.05102021.ckpt>) · [测试](<../../../outputs/runs/forge/nut_thread/diffusion_policy/lowdim100_seed42_100epochs/test/eval_log.json>) |
| RGB-100 | 100 | 138,200 | 7 | 0.01658 | 0.04868 | 0.15746 | [配置](<../../../outputs/runs/forge/nut_thread/diffusion_policy/synthetic_image100_seed42_100epochs/train/.hydra/config.yaml>) · [训练](<../../../outputs/runs/forge/nut_thread/diffusion_policy/synthetic_image100_seed42_100epochs/train/logs.json.txt>) · [权重](<../../../outputs/runs/forge/nut_thread/diffusion_policy/synthetic_image100_seed42_100epochs/train/checkpoints/best-0006-0.04868498.ckpt>) · [测试](<../../../outputs/runs/forge/nut_thread/diffusion_policy/synthetic_image100_seed42_100epochs/test/eval_log.json>) |

![100 轮训练和验证损失](Forge_NutThread_2026-12-08/training.png)

[逐轮统计](<Forge_NutThread_2026-12-08/epochs.csv>)

| 方法 | 终态成功 / 全部 | 任务成功率 | 安全成功 / 有力记录 | 安全成功率 | 力超限 / 有力记录 | 力超限率 | 原始结果 |
|---|---:|---:|---:|---:|---:|---:|---|
| FORGE | 993/1007 | 98.61% | 8/1007 | 0.79% | 999/1007 | 99.21% | [逐回合](<../../../outputs/runs/forge/nut_thread/ppo_expert_epoch300/test/rollouts/summary.json>) |
| Lowdim-10 | 155/1007 | 15.39% | 未知 | 未知 | 未知 | 未知 | [逐回合](<../../../outputs/runs/forge/nut_thread/diffusion_policy/lowdim100_seed42/test/rollouts/summary.json>) |
| RGB-10 | 464/1007 | 46.08% | 10/1007 | 0.99% | 990/1007 | 98.31% | [逐回合](<../../../outputs/runs/forge/nut_thread/diffusion_policy/synthetic_image100_seed42/test/rollouts/summary.json>) |
| Lowdim-100 | 143/1007 | 14.20% | 2/1007 | 0.20% | 976/1007 | 96.92% | [逐回合](<../../../outputs/runs/forge/nut_thread/diffusion_policy/lowdim100_seed42_100epochs/test/rollouts/summary.json>) |
| RGB-100 | 334/1007 | 33.17% | 5/1007 | 0.50% | 990/1007 | 98.31% | [逐回合](<../../../outputs/runs/forge/nut_thread/diffusion_policy/synthetic_image100_seed42_100epochs/test/rollouts/summary.json>) |

[5,035 条逐回合统计表](<Forge_NutThread_2026-12-08/episodes.csv>)

| 结果 | 方法 | 回合数 | 占本方法全部评测的比例 |
|---|---|---:|---:|
| 成功且无力超限 | FORGE | 8 | 0.79% |
| 成功且力超限 | FORGE | 985 | 97.82% |
| 失败且无力超限 | FORGE | 0 | 0.00% |
| 失败且力超限 | FORGE | 14 | 1.39% |
| 成功且无力超限 | Lowdim-10 | 未知 | 未知 |
| 成功且力超限 | Lowdim-10 | 未知 | 未知 |
| 失败且无力超限 | Lowdim-10 | 未知 | 未知 |
| 失败且力超限 | Lowdim-10 | 未知 | 未知 |
| 成功且无力超限 | RGB-10 | 10 | 0.99% |
| 成功且力超限 | RGB-10 | 454 | 45.08% |
| 失败且无力超限 | RGB-10 | 7 | 0.70% |
| 失败且力超限 | RGB-10 | 536 | 53.23% |
| 成功且无力超限 | Lowdim-100 | 2 | 0.20% |
| 成功且力超限 | Lowdim-100 | 141 | 14.00% |
| 失败且无力超限 | Lowdim-100 | 29 | 2.88% |
| 失败且力超限 | Lowdim-100 | 835 | 82.92% |
| 成功且无力超限 | RGB-100 | 5 | 0.50% |
| 成功且力超限 | RGB-100 | 329 | 32.67% |
| 失败且无力超限 | RGB-100 | 12 | 1.19% |
| 失败且力超限 | RGB-100 | 661 | 65.64% |

![同机闭环成功率](Forge_NutThread_2026-12-08/success.png)

| 基线 → 本轮 | 成功率变化 | 差值 | 关键差异 |
|---|---|---:|---|
| FORGE → Lowdim-100 | 98.61% → 14.20% | -84.41 个百分点 | PPO 有相对螺栓的位姿，BC 使用公开低维字段、动作块 |
| FORGE → RGB-100 | 98.61% → 33.17% | -65.44 个百分点 | 专家与带双路合成图的 BC 观察和算法不同 |
| Lowdim-10 → Lowdim-100 | 15.39% → 14.20% | -1.19 个百分点 | 训练预算、学习率调度总长和选模协议不同 |
| RGB-10 → RGB-100 | 46.08% → 33.17% | -12.91 个百分点 | 训练预算、学习率调度总长和选模协议不同 |
| Lowdim-100 → RGB-100 | 14.20% → 33.17% | +18.97 个百分点 | 两路合成图、batch 和优化更新数不同 |

所有正常测试按固定时限结束，达到成功姿态仍执行到回合末。逐步记录的首次达标时间仅统计确实达标的回合。保护中止与人工介入均为 0（执行器无对应流程）。持续轴向顶压力和结构失效未记录。

| 方法 | 至少一次进入环境接合区 / 全部 | 首次成功时间中位数 | 峰值腕力中位数 | 超限累计时间中位数 |
|---|---:|---:|---:|---:|
| FORGE | 1002/1007 | 6.47 s（n=996） | 12.40 N | 4.20 s |
| Lowdim-10 | 未记录 | 未记录 | 未记录 | 未记录 |
| RGB-10 | 581/1007 | 7.20 s（n=480） | 13.84 N | 7.27 s |
| Lowdim-100 | 199/1007 | 7.07 s（n=150） | 14.24 N | 6.20 s |
| RGB-100 | 434/1007 | 7.13 s（n=353） | 14.37 N | 7.67 s |

## 3. 代表性轨迹

### FORGE

- **成功且无力超限**，seed 990005，slot 24。时限结束于 29.93 s；首次进入接合区 1.87 s，首次达到成功姿态 6.00 s。腕力峰值 8.03 N（6.80 s），回合阈值 9.19 N，力矩范数峰值 4.340 N·m。[逐步日志](<Forge_NutThread_2026-12-08/PPO-300_990005_24.csv>) · [原始轨迹](<../../../outputs/runs/forge/nut_thread/ppo_expert_epoch300/test/rollouts/seed_990005.npz>) · [回合结果](<../../../outputs/runs/forge/nut_thread/ppo_expert_epoch300/test/rollouts/summary.json>)。原始截图未记录。 完整视频未记录。
- **成功且力超限**，seed 990000，slot 0。时限结束于 29.93 s；首次进入接合区 1.13 s，首次达到成功姿态 9.00 s。腕力峰值 11.21 N（6.13 s），回合阈值 7.78 N，力矩范数峰值 6.052 N·m。[逐步日志](<Forge_NutThread_2026-12-08/PPO-300_990000_0.csv>) · [原始轨迹](<../../../outputs/runs/forge/nut_thread/ppo_expert_epoch300/test/rollouts/seed_990000.npz>) · [回合结果](<../../../outputs/runs/forge/nut_thread/ppo_expert_epoch300/test/rollouts/summary.json>)。原始截图未记录。 完整视频未记录。
- 失败且无力超限：本轮0例。
- **失败且力超限**，seed 990000，slot 7。时限结束于 29.93 s；首次进入接合区 未达到，首次达到成功姿态 未达到。腕力峰值 15.97 N（0.67 s），回合阈值 9.57 N，力矩范数峰值 9.090 N·m。[逐步日志](<Forge_NutThread_2026-12-08/PPO-300_990000_7.csv>) · [原始轨迹](<../../../outputs/runs/forge/nut_thread/ppo_expert_epoch300/test/rollouts/seed_990000.npz>) · [回合结果](<../../../outputs/runs/forge/nut_thread/ppo_expert_epoch300/test/rollouts/summary.json>)。原始截图未记录。 完整视频未记录。

### Lowdim-10

- 成功、力超限未知：seed 990000，slot 1。时间上限结束；实际逐步时长、阶段、力、原始视频及截图未记录。[回合结果](<../../../outputs/runs/forge/nut_thread/diffusion_policy/lowdim100_seed42/test/rollouts/summary.json>)
- 失败、力超限未知：seed 990000，slot 0。时间上限结束；实际逐步时长、阶段、力、原始视频及截图未记录。[回合结果](<../../../outputs/runs/forge/nut_thread/diffusion_policy/lowdim100_seed42/test/rollouts/summary.json>)

### RGB-10

- **成功且无力超限**，seed 990000，slot 22。时限结束于 29.93 s；首次进入接合区 4.07 s，首次达到成功姿态 7.53 s。腕力峰值 8.49 N（6.20 s），回合阈值 9.83 N，力矩范数峰值 5.144 N·m。[逐步日志](<Forge_NutThread_2026-12-08/RGB-10_990000_22.csv>) · [原始轨迹](<../../../outputs/runs/forge/nut_thread/diffusion_policy/synthetic_image100_seed42/test/rollouts/seed_990000.npz>) · [回合结果](<../../../outputs/runs/forge/nut_thread/diffusion_policy/synthetic_image100_seed42/test/rollouts/summary.json>) · [策略最后收到的双视角](<Forge_NutThread_2026-12-08/RGB-10_seed_990000_slot_22.png>) 完整视频未记录。
- **成功且力超限**，seed 990000，slot 30。时限结束于 29.93 s；首次进入接合区 14.73 s，首次达到成功姿态 14.73 s。腕力峰值 18.89 N（4.40 s），回合阈值 7.47 N，力矩范数峰值 11.709 N·m。[逐步日志](<Forge_NutThread_2026-12-08/RGB-10_990000_30.csv>) · [原始轨迹](<../../../outputs/runs/forge/nut_thread/diffusion_policy/synthetic_image100_seed42/test/rollouts/seed_990000.npz>) · [回合结果](<../../../outputs/runs/forge/nut_thread/diffusion_policy/synthetic_image100_seed42/test/rollouts/summary.json>) · [策略最后收到的双视角](<Forge_NutThread_2026-12-08/RGB-10_seed_990000_slot_30.png>) 完整视频未记录。
- **失败且无力超限**，seed 990002，slot 24。时限结束于 29.93 s；首次进入接合区 未达到，首次达到成功姿态 未达到。腕力峰值 8.24 N（20.33 s），回合阈值 9.67 N，力矩范数峰值 4.921 N·m。[逐步日志](<Forge_NutThread_2026-12-08/RGB-10_990002_24.csv>) · [原始轨迹](<../../../outputs/runs/forge/nut_thread/diffusion_policy/synthetic_image100_seed42/test/rollouts/seed_990002.npz>) · [回合结果](<../../../outputs/runs/forge/nut_thread/diffusion_policy/synthetic_image100_seed42/test/rollouts/summary.json>) · [策略最后收到的双视角](<Forge_NutThread_2026-12-08/RGB-10_seed_990002_slot_24.png>) 完整视频未记录。
- **失败且力超限**，seed 990000，slot 31。时限结束于 29.93 s；首次进入接合区 未达到，首次达到成功姿态 未达到。腕力峰值 13.23 N（0.33 s），回合阈值 7.31 N，力矩范数峰值 9.088 N·m。[逐步日志](<Forge_NutThread_2026-12-08/RGB-10_990000_31.csv>) · [原始轨迹](<../../../outputs/runs/forge/nut_thread/diffusion_policy/synthetic_image100_seed42/test/rollouts/seed_990000.npz>) · [回合结果](<../../../outputs/runs/forge/nut_thread/diffusion_policy/synthetic_image100_seed42/test/rollouts/summary.json>) · [策略最后收到的双视角](<Forge_NutThread_2026-12-08/RGB-10_seed_990000_slot_31.png>) 完整视频未记录。

### Lowdim-100

- **成功且无力超限**，seed 990019，slot 17。时限结束于 29.93 s；首次进入接合区 3.20 s，首次达到成功姿态 5.80 s。腕力峰值 7.80 N（3.53 s），回合阈值 9.36 N，力矩范数峰值 4.633 N·m。[逐步日志](<Forge_NutThread_2026-12-08/Lowdim-100_990019_17.csv>) · [原始轨迹](<../../../outputs/runs/forge/nut_thread/diffusion_policy/lowdim100_seed42_100epochs/test/rollouts/seed_990019.npz>) · [回合结果](<../../../outputs/runs/forge/nut_thread/diffusion_policy/lowdim100_seed42_100epochs/test/rollouts/summary.json>)。原始截图未记录。 完整视频未记录。
- **成功且力超限**，seed 990000，slot 6。时限结束于 29.93 s；首次进入接合区 0.80 s，首次达到成功姿态 6.20 s。腕力峰值 10.49 N（2.33 s），回合阈值 8.97 N，力矩范数峰值 5.276 N·m。[逐步日志](<Forge_NutThread_2026-12-08/Lowdim-100_990000_6.csv>) · [原始轨迹](<../../../outputs/runs/forge/nut_thread/diffusion_policy/lowdim100_seed42_100epochs/test/rollouts/seed_990000.npz>) · [回合结果](<../../../outputs/runs/forge/nut_thread/diffusion_policy/lowdim100_seed42_100epochs/test/rollouts/summary.json>)。原始截图未记录。 完整视频未记录。
- **失败且无力超限**，seed 990000，slot 10。时限结束于 29.93 s；首次进入接合区 未达到，首次达到成功姿态 未达到。腕力峰值 8.60 N（8.73 s），回合阈值 8.60 N，力矩范数峰值 5.046 N·m。[逐步日志](<Forge_NutThread_2026-12-08/Lowdim-100_990000_10.csv>) · [原始轨迹](<../../../outputs/runs/forge/nut_thread/diffusion_policy/lowdim100_seed42_100epochs/test/rollouts/seed_990000.npz>) · [回合结果](<../../../outputs/runs/forge/nut_thread/diffusion_policy/lowdim100_seed42_100epochs/test/rollouts/summary.json>)。原始截图未记录。 完整视频未记录。
- **失败且力超限**，seed 990000，slot 0。时限结束于 29.93 s；首次进入接合区 未达到，首次达到成功姿态 未达到。腕力峰值 14.30 N（27.60 s），回合阈值 7.78 N，力矩范数峰值 7.393 N·m。[逐步日志](<Forge_NutThread_2026-12-08/Lowdim-100_990000_0.csv>) · [原始轨迹](<../../../outputs/runs/forge/nut_thread/diffusion_policy/lowdim100_seed42_100epochs/test/rollouts/seed_990000.npz>) · [回合结果](<../../../outputs/runs/forge/nut_thread/diffusion_policy/lowdim100_seed42_100epochs/test/rollouts/summary.json>)。原始截图未记录。 完整视频未记录。

### RGB-100

- **成功且无力超限**，seed 990015，slot 21。时限结束于 29.93 s；首次进入接合区 1.20 s，首次达到成功姿态 6.20 s。腕力峰值 8.99 N（2.67 s），回合阈值 9.14 N，力矩范数峰值 5.546 N·m。[逐步日志](<Forge_NutThread_2026-12-08/RGB-100_990015_21.csv>) · [原始轨迹](<../../../outputs/runs/forge/nut_thread/diffusion_policy/synthetic_image100_seed42_100epochs/test/rollouts/seed_990015.npz>) · [回合结果](<../../../outputs/runs/forge/nut_thread/diffusion_policy/synthetic_image100_seed42_100epochs/test/rollouts/summary.json>) · [策略最后收到的双视角](<Forge_NutThread_2026-12-08/RGB-100_seed_990015_slot_21.png>) 完整视频未记录。
- **成功且力超限**，seed 990000，slot 17。时限结束于 29.93 s；首次进入接合区 21.87 s，首次达到成功姿态 27.27 s。腕力峰值 13.78 N（26.33 s），回合阈值 7.84 N，力矩范数峰值 7.730 N·m。[逐步日志](<Forge_NutThread_2026-12-08/RGB-100_990000_17.csv>) · [原始轨迹](<../../../outputs/runs/forge/nut_thread/diffusion_policy/synthetic_image100_seed42_100epochs/test/rollouts/seed_990000.npz>) · [回合结果](<../../../outputs/runs/forge/nut_thread/diffusion_policy/synthetic_image100_seed42_100epochs/test/rollouts/summary.json>) · [策略最后收到的双视角](<Forge_NutThread_2026-12-08/RGB-100_seed_990000_slot_17.png>) 完整视频未记录。
- **失败且无力超限**，seed 990001，slot 3。时限结束于 29.93 s；首次进入接合区 未达到，首次达到成功姿态 未达到。腕力峰值 8.25 N（13.20 s），回合阈值 8.48 N，力矩范数峰值 5.336 N·m。[逐步日志](<Forge_NutThread_2026-12-08/RGB-100_990001_3.csv>) · [原始轨迹](<../../../outputs/runs/forge/nut_thread/diffusion_policy/synthetic_image100_seed42_100epochs/test/rollouts/seed_990001.npz>) · [回合结果](<../../../outputs/runs/forge/nut_thread/diffusion_policy/synthetic_image100_seed42_100epochs/test/rollouts/summary.json>) · [策略最后收到的双视角](<Forge_NutThread_2026-12-08/RGB-100_seed_990001_slot_3.png>) 完整视频未记录。
- **失败且力超限**，seed 990000，slot 31。时限结束于 29.93 s；首次进入接合区 未达到，首次达到成功姿态 未达到。腕力峰值 13.29 N（6.87 s），回合阈值 7.31 N，力矩范数峰值 7.807 N·m。[逐步日志](<Forge_NutThread_2026-12-08/RGB-100_990000_31.csv>) · [原始轨迹](<../../../outputs/runs/forge/nut_thread/diffusion_policy/synthetic_image100_seed42_100epochs/test/rollouts/seed_990000.npz>) · [回合结果](<../../../outputs/runs/forge/nut_thread/diffusion_policy/synthetic_image100_seed42_100epochs/test/rollouts/summary.json>) · [策略最后收到的双视角](<Forge_NutThread_2026-12-08/RGB-100_seed_990000_slot_31.png>) 完整视频未记录。

失败回合的已知事实是最后一个控制步未通过环境成功判据。日志中的接合、腕力峰值和超限时长按观测报告；滑牙或卡死的机械原因待验证。

## 4. 本轮结论与下一步

- 同机 FORGE、入选 Lowdim-100、入选 RGB-100 的闭环成功率依次为 98.61%、14.20%、33.17%。
- Lowdim-100 在第 14 轮验证损失最低（0.05102），第 81–90 轮至 91–100 轮的训练均值 0.02109→0.02075、验证均值 0.11221→0.11965，呈现后段过拟合迹象。
- RGB-100 在第 7 轮验证损失最低（0.04868），第 81–90 轮至 91–100 轮的训练均值 0.01719→0.01666、验证均值 0.14695→0.15556，呈现后段过拟合迹象。

建议在同一批 100 条轨迹上用两个新增训练种子重复低维和双视角实验，每个入选模型各测 1,007 回合，以区分训练种子波动和方法差异。
