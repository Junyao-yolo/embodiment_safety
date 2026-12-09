# Franka 插接 DP 预实验

同步采集一套 20 条成功示范：三路图像、实际机器人状态、执行指令、Franka 内置六维外力估计。A 读取图像与本体状态，B 额外读取力历史；共用 16/4 分组划分，各训练两个随机种子。

采集主循环沿用 `/home/cxl/hil-serl/examples/experiments/ns_reward_insert/collect.py`，控制参数、相机显示、Enter/Esc 标记和原始 PNG 保存沿用原任务。旋转尺度为 0，SpaceMouse 左键关爪、右键开爪。准备位由操作者手动确定，每条先经操作者确认，再打开夹爪并回到保存位姿；回位后等待操作者确认已到位并停稳，按回车才开始录制。示范包含抓取与插接；回位和等待不进入训练轨迹。

本工位 SpaceMouse 平移映射为 `[device.y, -device.x, device.z]`，动作在机器人基坐标系中执行。只读手柄检查与采集使用同一映射；DP 的训练目标始终为实际执行的基坐标系动作。

工作空间以保存准备位为基准：X/Y 各为 −10 cm 至 +20 cm，Z 为 −15 cm 至 +15 cm。会话记录实际采用的 XYZ 上下界。

回位沿用原流程与等待时间。每条开始前显示相对保存准备位的位置、姿态偏差，并在该条轨迹的会话索引中记录实际位姿和偏差。

代码位于宿主机与原真机容器共用的目录：

```text
/mnt/data2/wjy_SERL/Embodied_Safety/third_party/diffusion_policy/diffusion_policy/real_world/force_feedback_insertion
```

## 力数据

数据源是 ROS `/franka_state_controller/franka_states` 的 `K_F_ext_hat_K`，单位为 N、N·m，表达在刚度坐标系 K。记录估计原值，不去皮、不换算成其他单位。每个样本保留 ROS 源时间戳、序号和主机接收时间。记录所有收到的独立消息，采样率由时间戳计算。

ROS master 为 `http://127.0.0.1:11311`，对应现有 HTTP 控制服务 `http://127.0.0.2:5000/`、机器人 `172.16.0.3`。录制器只订阅状态消息，不发布控制指令。采集程序自动启动录制器，原始数据保存为每个会话的 `force.jsonl`；不需要外置传感器。

B 使用决策前最近 10 条有效力样本，A 的本体状态严格限定为 TCP 位姿、速度和夹爪状态。两组都完整记录力。力历史的实际时间跨度取决于原生发布频率，不把它标作固定 200 Hz 或 50 Hz。

## 现场采集

在当前真机容器终端进入上述目录。先关闭正在占用相机或 SpaceMouse 的预览进程，再运行需要的检查。

```bash
bash run.sh cameras
bash run.sh spacemouse --seconds 60
bash run.sh force --output force_checks/check01.jsonl --seconds 3
```

相机窗口按 P 切换原始/训练视野，S 保存截图，Q 退出。SpaceMouse 检查只读输入，不驱动机器人；实际方向需现场小幅动作确认。力检查输出实际样本数、接收频率、均值和标准差；静止检查不能代替接触响应验证。

将机械臂手动摆到准备位，停稳后只读保存：

独立调试夹爪时，先退出采集和手柄检查进程，运行 `bash run.sh gripper`。左键关闭、右键打开；此入口仅控制夹爪，不发送机械臂位姿，也不记录示范。调试后 Ctrl+C 退出。采集自身也支持这两个按钮；复位会先开爪，启动前放稳充电器。

```bash
bash run.sh save-start --output starts/ready01.json
```

正式入口累计采集 20 条成功示范，按完整采集组保留 16 条训练、4 条验证：

```bash
bash run.sh collect20 --start starts/ready01.json
```

进度保存在 `data/formal20/batch.json`。重新运行同一命令会按已保存的成功数继续补齐。首次创建批次时，可用 `--include-session <已验收的成功会话目录>` 将已有示范计入训练组；中断片段和失败轨迹不占成功名额。

训练示范采齐后，程序提示重新布置并确认独立验证配置，再采最后 4 条。每条 Enter 标记独立确认入座，Esc 标失败，Ctrl+C 停止；保存后暂停，放稳插头并松开手柄，按回车才开爪并回准备位；确认已到位并停稳后，再按回车开始录制。成功标记的回车不会同时触发下一条。停止时按一次 Ctrl+C，等待当前片段保存完成。

每个会话目录含 `session.json`、`force.jsonl`、`trajectories/*.pkl`、`full_resolution/`。原采集格式保留；用于 DP 的基坐标系实际状态及执行动作分别记录在 `infos.policy_observation` 和 `infos.base_action`。

动作第七维记录实际发出的夹爪命令：−1 关闭、+1 打开、0 无新命令。持续按住按钮不会重复发送；夹爪状态与命令时间同时保存。

## 原库 DP 训练

数据转换在真机容器中运行，按 `data/formal20/batch.json` 中的 `train_sessions` 和 `validation_sessions` 列出会话；验证组名为 `formal20_val`。未验收的调试会话和闭环测试数据不进入训练集：

```bash
bash run.sh prepare --sessions data/sessions/<会话1> data/sessions/<会话2> \
  --val-groups formal20_val --output prepared/pilot20
```

转换要求整组隔离的 16 条训练、4 条验证成功轨迹，并检查力来源、因果时间、控制参数和数据维度。归一化仅拟合训练轨迹，采样窗口不跨轨迹。

在宿主机同一目录用原 DP 环境训练，复用 `DiffusionUnetHybridImagePolicy` 和原训练流程：

```bash
export PATH=/home/ufdwaa/anaconda3/envs/robodiff/bin:$PATH
python train.py --dataset prepared/pilot20 --variant A --seed 0 --output runs/A_seed0
python train.py --dataset prepared/pilot20 --variant A --seed 1 --output runs/A_seed1
python train.py --dataset prepared/pilot20 --variant B --seed 0 --output runs/B_seed0
python train.py --dataset prepared/pilot20 --variant B --seed 1 --output runs/B_seed1
```

先运行 A_seed0 检查完整流程，再完成其余训练。四次训练固定 100 epochs、batch 32、horizon 16、两帧观测、每次执行两步动作，相同 U-Net 与 DDPM 设置。使用 EMA；验证损失也计算在 EMA 模型上，保留两个验证最优候选。正式测试不用于挑选 checkpoint。

## 闭环测试

先在独立开发配置上选择 checkpoint，再冻结四个模型。每个种子的两个候选各在正常、横向及后续准备的角度开发配置上测试一次，选择机会一致。选定后按 `test48.csv` 进行正式对照。

在宿主机加载一个冻结 checkpoint；短 socket 路径位于共用目录：

```bash
python policy_server.py --checkpoint runs/A_seed0/checkpoints/<候选.ckpt> \
  --socket /mnt/data2/wjy_SERL/dp_A0.sock --device cuda:0
```

在真机容器中进行一条开发测试：

```bash
bash run.sh evaluate --start starts/ready01.json \
  --socket /mnt/data2/wjy_SERL/dp_A0.sock \
  --phase development --configuration dev_normal01 --condition normal
```

开发测试默认每条最长 60 秒。启动时回车确认开爪回位，回位后再次回车确认才开始 DP 闭环；取消 5 秒自动倒计时。录制中 Enter 确认入座、Esc 标记失败、Ctrl+C 中止。测试结束后不自动回位。

每次推理输入由上一控制步的观测和当前观测组成；首次调用使用当前帧补齐。测试轨迹记录两帧的状态读取时间。

传感器观测进入推理前仍须满足 0.3 秒时效；每次执行动作前重新检查当前状态和力数据。策略所依据的观测总年龄上限为 0.75 秒，包含推理及动作段执行耗时；首步超过上限则停止，后续步过期则丢弃余下动作并重新规划。超时限制和每步观测年龄写入测试记录。DDPM 100 步推理与两步动作串行执行，实际闭环频率低于底层动作步的 10 Hz。

测试入口读取 checkpoint 中的 A/B 类型、训练种子和控制参数，不通过置零力输入替代 A。执行 DP 的平移及夹爪输出，旋转保持锁定。推动 SpaceMouse 或按夹爪按钮进入人工模式，丢弃待执行的 DP 动作；松开后保持人工模式，按 P 明确交还 DP，并清空策略历史后从当前观测重新规划。Enter/Esc 由操作者独立标记入座/失败。测试轨迹、原始力、推理耗时和 checkpoint 路径保存到 `evaluation/sessions/`，不得混入示范训练集。

完成时间、重试、峰值力/力矩、超限时间及失败类型需结合原始轨迹和人工记录统计。正式测试前固定偏差、成功判据、接触阈值和四个模型。保护停止、超时、未入座、卡滞和碰边分别记录。

## 已知限制

Franka 数据是内置外力估计，实验结论针对该信号，不能表述为外置六轴传感器的效果。当前相机时间为主机读帧时间，不是硬件同步曝光时刻。当前阶段旋转锁定，角度调整及相应测试尚需另行准备。准备位、回位路径、真实接触响应和推理延迟需要现场验证。本预实验不用于证明低概率安全风险。


### 三十条正常对准开发测试

固定 A_seed0 的 `epoch=0071-val_loss=0.030655.ckpt`，累计 30 条，按顺序分为 3 批、每批 10 条。总数包含此前五条测试及本次 25 条测试。策略服务须加载此检查点；入口会在初始化机器人前核对路径。

```bash
bash run.sh evaluate30 --start starts/ready01.json --socket /mnt/data2/wjy_SERL/dp_A0.sock
```

结果保存在 `evaluation/normal30_control_history_v1/`。`included_sessions.json` 引用原五条会话，其原始数据保留在原目录。汇总中的累计第 6 条对应本目录 `trial_01`，累计第 30 条对应 `trial_25`。每条独立重新摆放物体，回车确认开爪回位，停稳后再次回车开始；每条最长 60 秒。本目录 25 条的推理采样种子依次为 0–24，全部使用同一个训练种子的权重。

测试中 Enter 或 Esc 结束本条，保存后输入最终结果并回车：`A` 完全入座，`B` 已插入但未完全入座；失败选 `1` 未抓稳、`2` 抓住但未对准、`3` 未实现插入、`0` 不确定。A、B 均计入分级成功，完全入座只计 A。人工介入后的 A/B 仅计介入后成功。`session.json` 的 `success_grade`、`fully_seated` 和 `outcome` 保存最终人工评定；`recorded_outcome` 及原始轨迹保留结束时的按键判定。

`summary.json` 同时统计总计、每批、A/B 等级以及是否人工介入，并按 `source_groups` 分列原五条和后续测试：两组的观测历史处理不同。中断后运行同一命令，从尚未完成的条目继续；已开始后失败、中止或出错的条目仍保留并占一个名额。SpaceMouse 接管、P 交还 DP、Ctrl+C 中止保持不变。这批只评估当前 A 版基线，不能据此判断力反馈收益。结果等级 A/B 与策略版本 A/B 是两个独立字段。

### 五条正常对准开发测试

```bash
bash run.sh evaluate5 --start starts/ready01.json --socket /mnt/data2/wjy_SERL/dp_A0.sock
```

固定同一 A_seed0 检查点、正常对准配置，每条采样随机种子为 0–4，单条总时限 60 秒，人工介入时间也计入。每条开始前回车确认开爪回位，停稳后再次回车确认开始；本条结束后不会自动回位。下一条仍停在回车提示。

SpaceMouse 平移方向和尺度沿用采集配置，左键关爪、右键开爪，旋转锁定。推理等待期间也轮询接管输入；人工接管后释放手柄保持人工模式，按 P 交还 DP。正在执行的单步或夹爪请求需返回后处理下一次控制检查。Enter 确认入座，Esc 结束并标失败，Ctrl+C 中止程序；这些软件操作停止发送新动作，不切断底层驱动，也不自动开爪或回位。紧急情况使用现场硬件停止装置。

每步记录 controller、实际动作、力和时间戳，session.json 记录 interventions、intervention_count、human_steps、policy_steps、autonomous_success、assisted_success。任意介入后的成功仅计 assisted_success。evaluation/normal5/summary.json 分别统计自主成功、介入后成功、失败、中止和运行错误；已经开始的失败或中止仍占一个测试名额。此批开发测试不用于替代两版本、两训练种子的 48 次正式比较。
