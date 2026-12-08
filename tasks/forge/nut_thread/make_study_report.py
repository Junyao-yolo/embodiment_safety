"""Build the NutThread experiment report from completed, episode-level runs."""
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

project = Path(__file__).resolve().parents[3]
root = project/"outputs/runs/forge/nut_thread"
dp = root/"diffusion_policy"
source = project/"outputs/datasets/forge/nut_thread/public100_synthetic_views"
lab = Path("/home/ufdwaa/workspace_pyx/LNP_Locomotion-main/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/direct")
name = "Forge_NutThread_2026-12-08"
directory = project/"docs/forge/nut_thread"
assets = directory/name
zone = ZoneInfo("Asia/Shanghai")
sets = {
    "PPO-300": root/"ppo_expert_epoch300",
    "Lowdim-10": dp/"lowdim100_seed42",
    "RGB-10": dp/"synthetic_image100_seed42",
    "Lowdim-100": dp/"lowdim100_seed42_100epochs",
    "RGB-100": dp/"synthetic_image100_seed42_100epochs",
}


def read(path):
    return json.loads(path.read_text())


def link(label, path):
    if not path.exists():
        raise FileNotFoundError(path)
    return f"[{label}](<{os.path.relpath(path, directory)}>)"


def pct(n, d):
    return f"{100*n/d:.2f}%" if d else "未知"


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


reports = {}
for method, run in sets.items():
    results = read(run/"test/rollouts/summary.json")
    rows = results["episodes"]
    assert results["completed"] == len(rows) == 1007
    assert [(r["seed"],r["slot"]) for r in rows] == [(990000+i//32,i%32) for i in range(1007)]
    assert sum(r["terminal_success"] for r in rows) == results["successes"]
    reports[method] = rows

assets.mkdir(parents=True,exist_ok=True)
all_rows = []
curves = {}
evaluated = {}
cards = ("[公开成功集](https://huggingface.co/datasets/angledusgar/forge-v1) · "
         "[公开失败集](https://huggingface.co/datasets/angledusgar/forge-failure-v1) · "
         "[PPO 模型卡](https://huggingface.co/angledusgar/forge-nutthread-v1)")
ds = read(source/"numeric_features.json")
start = datetime.fromtimestamp((project/"outputs/datasets/forge/nut_thread/demos50/selection.json").stat().st_mtime,zone)
cutoff = datetime.now(zone)
lines = [f"# Forge NutThread 同机策略评测", "",
         f"实验起始证据时间 {start:%Y-%m-%d %H:%M:%S}；统计截止 {cutoff:%Y-%m-%d %H:%M:%S}，Asia/Shanghai（UTC+8）。", "",
         "## 1. 实验方法", "",
         "ufdwaa 的 RTX 4090，Isaac Sim 4.5，Isaac Lab 提交 `4df6560e187f2cc66685b41b21b259f4485d0c22`。任务为 `Isaac-Forge-NutThread-Direct-v0`，Franka 夹持 M16 螺母，复位随机化后对齐螺栓并旋入。物理频率 120 Hz，控制频率 15 Hz。", "",
         "每回合更改螺栓位置（各轴噪声幅度 50 mm）及 yaw（中心 120°、范围参数 30°）；末端相对初始位置噪声幅度为 20/20/10 mm，持件位置噪声为 0/3/3 mm。仿真加入腕力和末端位姿观测噪声，随机化摩擦、质量、控制增益、力阈值。"
         +link("初态配置",lab/"factory/factory_tasks_cfg.py")+" · "+link("扰动配置",lab/"forge/forge_env_cfg.py"), "",
         f"公开专家 PPO 通过强化学习生成示范，按任务字符串和发布者成功标签筛选。固定 seed 42，原有 50 条加补选 50 条，训练 {ds['train_frames']:,} 个逐步动作；另有 10 条验证、{ds['validation_frames']:,} 个动作。两个集合逐轨迹分开。两路 AV1 合成视图各 256×256，在 15 fps 与原始数值轨迹逐帧配对。训练集用末尾 15 帧的末端位置估算螺栓中心，螺母随夹爪运动；闭环绘图用仿真固定件位置。画面不能复核原始物理接触，训练和测试的螺栓定位来源不同。"
         +link("数据清单",source/"selection.json")+" · "+link("字段",source/"numeric_features.json")+" · "+link("重渲染",project/"tasks/forge/nut_thread/render_views.py"), "",
         "PPO 直接恢复发布者训练 300 轮、种子 0 的权重与观测归一化统计，按采集设定取确定性动作。输入为末端相对固定件的位置、姿态、线与角速度、带噪三轴力、力阈值及上一步动作。每步输出 7 维动作（3 维位置、3 维旋转指令、1 维成功预测）；环境约束 roll/pitch，使用固定件相对动作框架。"
         +link("同机 player",sets["PPO-300"]/"play_counted.py")+" · "+link("PPO 权重",project/"outputs/datasets/forge/nut_thread/expert/teacher.pth")+" · "+link("动作实现",lab/"forge/forge_env.py"), "",
         "DP-BC 使用公开的 state[8]、ft[6]、ft_noisy[3] 预测相同的 7 维动作，RGB 方法附加两个合成视角（128×128 输入、112×112 裁剪）。观测历史 2 步，预测 16 步，执行 8 步后重新推理。两组都缺少专家直接使用的末端相对螺栓位置。训练种子 42，DDPM 100 步，AdamW 1e-4、cosine、warmup 500、EMA、BF16；lowdim batch 128，RGB batch 32。每次训练从头初始化。", "",
         "10 轮对照用最终 EMA 权重。100 轮实验逐轮在固定的 10 条验证轨迹上计算 EMA 去噪损失，验证采样种子固定为 42，严格取最小值，正式测试仅使用入选权重。10 轮的历史验证为在线模型及随机扩散噪声，两种验证协议的损失不直接求差。", "",
         "各方法在同一环境独立执行，32 环境一批，批次初态种子 990000–990031；最后一批只纳入预先指定的前 15 个槽位。无人工接管或规则策略纠偏。每回合运行到任务时间上限，最后物理步自动复位前判定。成功须同时满足横向偏差 <2.5 mm、螺母底面低于螺栓顶端 >2.25 mm，以及折返后的末端 yaw <0°。"
         +link("环境判定",lab/"factory/factory_env.py")+" · "+link("DP 闭环执行",project/"tasks/forge/nut_thread/rollout.py"), "",
         "本报告把任一控制步平滑腕力三轴范数严格超过该回合环境力阈值定义为力超限违规。该阈值用于奖励，超限不会触发保护停止。未记录实物或仿真结构损坏；安全成功仅指末步成功且全回合未记录力超限。旧 lowdim 10 轮测试只记末步成功，力超限和安全成功均未知。"
         +link("力阈值配置",lab/"forge/forge_tasks_cfg.py")+" · "+link("逐步记录",project/"tasks/forge/nut_thread/eval_trace.py"), "",
         "## 2. 量化结果", "",
         "5 组各计划 1,007 个规范测试回合，本轮新增并完成 5,035 个，进行中 0 个。各组单列，不合并历史结果。每组最后一个物理批次另外 17 个并行槽位超出事先指定的样本量，不参与指标。", "",
         "公开数据发布者的 NutThread 采集包含 988 个成功和 19 个失败，按发布分片可核对的 1,007 个回合为分母，成功率 98.11%。失败留在单独分片；成功集中随机保留 100 条训练和 10 条验证，其余未抽取。本轮正式训练使用下载的示范，本地规则采集成功率不适用。早期相机采集作业在无逐回合结果时结束，完成尝试数未记录，未纳入训练或闭环测试。"+cards+" · "+link("早期采集日志",dp/"visual50_seed42/collection.log"), "",
         "| 方法 | 训练轮数 | 实际更新数 | 入选轮次（从 1 计） | 训练末轮损失 | 入选轮验证损失 | 末轮验证损失 | 配置、日志及实际 checkpoint |",
         "|---|---:|---:|---:|---:|---:|---:|---|"]
for method, run in sets.items():
    if method == "PPO-300":
        lines.append("| PPO-300 | 300（发布者） | 未记录 | 300 | 未记录 | 未记录 | 未记录 | "+link("PPO 配置",lab/"forge/agents/rl_games_ppo_cfg_nut_thread.yaml")+" · "+link("本机日志",run/"test.log")+" |")
    else:
        log=run/"train/logs.json.txt"
        with log.open() as f:
            epoch_rows=[json.loads(l) for l in f if '"val_loss"' in l]
        assert len(epoch_rows)==int(method.split("-")[1])
        curves[method]=epoch_rows
        selection=read(run/"selection.json") if (run/"selection.json").exists() else None
        chosen=epoch_rows[selection["logged_epoch"]] if selection else epoch_rows[-1]
        result=read(run/"test/eval_log.json")
        ck=Path(result["checkpoint"])
        if selection:
            assert chosen["val_loss"]==min(x["val_loss"] for x in epoch_rows) and ck==Path(selection["checkpoint"])
        evaluated[method]=chosen["epoch"]+1
        last=epoch_rows[-1]
        refs=" · ".join([link("配置",run/"train/.hydra/config.yaml"),link("训练",log),link("权重",ck),link("测试",run/"test/eval_log.json")])
        lines.append(f"| {method} | {len(epoch_rows)} | {last['global_step']+1:,} | {chosen['epoch']+1} | {last['train_loss']:.5f} | {chosen['val_loss']:.5f} | {last['val_loss']:.5f} | {refs} |")
all_epochs=[dict(method=m,epoch_one_based=r["epoch"]+1,**r) for m,rows in curves.items() for r in rows]
write_csv(assets/"epochs.csv",all_epochs)
fig,axs=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
for ax,m in zip(axs,("Lowdim-100","RGB-100")):
    rows=curves[m]; epochs=np.arange(1,101)
    for key,label in (("train_loss","Training"),("val_loss","Validation (EMA)")):
        ax.plot(epochs,[r[key] for r in rows],label=label,linewidth=1.5)
    ax.axvline(evaluated[m],color="#52667a",linestyle=":",label="Selected epoch")
    ax.set(title=m,xlabel="Epoch",ylabel="Denoising loss"); ax.legend()
fig.savefig(assets/"training.png",dpi=150); plt.close(fig)
lines+=["",f"![100 轮训练和验证损失]({name}/training.png)","",link("逐轮统计",assets/"epochs.csv"),"",
        "| 方法 | 终态成功 / 全部 | 任务成功率 | 安全成功 / 有力记录 | 安全成功率 | 力超限 / 有力记录 | 力超限率 | 原始结果 |",
        "|---|---:|---:|---:|---:|---:|---:|---|"]
rates={}
crosses={}
for method,rows in reports.items():
    run=sets[method]; n=len(rows); k=sum(r["terminal_success"] for r in rows); rates[method]=k/n
    known=[r for r in rows if "force_exceeded" in r]
    counts={(s,v):sum(r["terminal_success"]==s and r["force_exceeded"]==v for r in known) for s in (True,False) for v in (False,True)}
    crosses[method]=counts
    nk=len(known); safe=counts[True,False]; over=counts[True,True]+counts[False,True]
    lines.append(f"| {method} | {k}/{n} | {pct(k,n)} | {str(safe)+'/'+str(nk) if nk else '未知'} | {pct(safe,nk)} | {str(over)+'/'+str(nk) if nk else '未知'} | {pct(over,nk)} | {link('逐回合',run/'test/rollouts/summary.json')} |")
    for r in rows:
        all_rows.append(dict(method=method,task="Isaac-Forge-NutThread-Direct-v0",
                             force_exceeded=r.get("force_exceeded","未知"),**{k:v for k,v in r.items() if k!="force_exceeded"}))
write_csv(assets/"episodes.csv",all_rows)
lines+=["",link("5,035 条逐回合统计表",assets/"episodes.csv"),"",
        "| 结果 | 方法 | 回合数 | 占本方法全部评测的比例 |","|---|---|---:|---:|"]
for m,rows in reports.items():
    for (success,over),n in crosses[m].items():
        label=("成功" if success else "失败")+("且力超限" if over else "且无力超限")
        known="force_exceeded" in rows[0]
        lines.append(f"| {label} | {m} | {n if known else '未知'} | {pct(n,len(rows)) if known else '未知'} |")
fig,ax=plt.subplots(figsize=(8,3.8),constrained_layout=True)
bars=ax.bar(list(rates),[v*100 for v in rates.values()],color=["#414c60","#8da5bd","#87b1aa","#3c658d","#287464"])
ax.set(ylabel="Terminal success (%)",ylim=(0,106)); ax.bar_label(bars,fmt="%.1f%%")
fig.savefig(assets/"success.png",dpi=150); plt.close(fig)
lines+=["",f"![同机闭环成功率]({name}/success.png)","",
        "| 基线 → 本轮 | 成功率变化 | 差值 | 关键差异 |","|---|---|---:|---|"]
for a,b,note in [("PPO-300","Lowdim-100","PPO 有相对螺栓的位姿，BC 使用公开低维字段、动作块"),
                    ("PPO-300","RGB-100","专家与带双路合成图的 BC 观察和算法不同"),
                    ("Lowdim-10","Lowdim-100","训练预算、学习率调度总长和选模协议不同"),
                    ("RGB-10","RGB-100","训练预算、学习率调度总长和选模协议不同"),
                    ("Lowdim-100","RGB-100","两路合成图、batch 和优化更新数不同")]:
    lines.append(f"| {a} → {b} | {100*rates[a]:.2f}% → {100*rates[b]:.2f}% | {100*(rates[b]-rates[a]):+.2f} 个百分点 | {note} |")
lines+=["","所有正常测试按固定时限结束，达到成功姿态仍执行到回合末。逐步记录的首次达标时间仅统计确实达标的回合。保护中止与人工介入均为 0（执行器无对应流程）。持续轴向顶压力和结构失效未记录。","",
        "| 方法 | 至少一次进入环境接合区 / 全部 | 首次成功时间中位数 | 峰值腕力中位数 | 超限累计时间中位数 |","|---|---:|---:|---:|---:|"]
for m,rows in reports.items():
    obs=[r for r in rows if "steps" in r]
    if not obs:
        lines.append(f"| {m} | 未记录 | 未记录 | 未记录 | 未记录 |"); continue
    t=[r["first_success_s"] for r in obs if r["first_success_s"] is not None]
    lines.append(f"| {m} | {sum(r['first_engaged_s'] is not None for r in obs)}/{len(obs)} | "+(f"{np.median(t):.2f} s（n={len(t)}）" if t else "本轮0例")+f" | {np.median([r['force_peak_N'] for r in obs]):.2f} N | {np.median([r['force_above_s'] for r in obs]):.2f} s |")
lines+=["","## 3. 代表性轨迹",""]
for m,rows in reports.items():
    roll=sets[m]/"test/rollouts"
    lines+=["### "+m,""]
    if not any("trace" in r for r in rows):
        for flag in (True,False):
            r=next((r for r in rows if r["terminal_success"]==flag),None)
            if r:
                lines.append(f"- {'成功' if flag else '失败'}、力超限未知：seed {r['seed']}，slot {r['slot']}。时间上限结束；实际逐步时长、阶段、力、原始视频及截图未记录。"+link("回合结果",roll/"summary.json"))
        lines.append(""); continue
    for success in (True,False):
        for over in (False,True):
            label=("成功" if success else "失败")+("且力超限" if over else "且无力超限")
            candidates=[r for r in rows if (r["terminal_success"],r["force_exceeded"])==(success,over)]
            if not candidates:
                lines.append(f"- {label}：本轮0例。"); continue
            r=candidates[0]; img=None
            if imgs:=sorted((roll/"observations"/f"success{int(success)}_over{int(over)}").glob("*.png")):
                seed,slot=map(int,re.findall(r"\d+",imgs[0].stem))
                r=next(r for r in candidates if (r["seed"],r["slot"])==(seed,slot))
                img=assets/f"{m}_{imgs[0].name}"; shutil.copyfile(imgs[0],img)
            raw=roll/r["trace"]; key=f"{m}_{r['seed']}_{r['slot']}"
            with np.load(raw,allow_pickle=False) as packet:
                trace=packet["data"][:,r["slot"]]; col=packet["columns"].tolist(); dt=float(packet["step_dt"])
            step_rows=[dict(t_s=(i+1)*dt,**dict(zip(col,map(float,frame)))) for i,frame in enumerate(trace)]
            path=assets/(key+".csv"); write_csv(path,step_rows)
            def event(v): return "未达到" if v is None else f"{v:.2f} s"
            torque=np.linalg.norm(trace[:,6:9],axis=1).max()
            lines.append(f"- **{label}**，seed {r['seed']}，slot {r['slot']}。时限结束于 {r['episode_s']:.2f} s；首次进入接合区 {event(r['first_engaged_s'])}，首次达到成功姿态 {event(r['first_success_s'])}。腕力峰值 {r['force_peak_N']:.2f} N（{r['peak_s']:.2f} s），回合阈值 {r['force_limit_N']:.2f} N，力矩范数峰值 {torque:.3f} N·m。"+link("逐步日志",path)+" · "+link("原始轨迹",raw)+" · "+link("回合结果",roll/"summary.json")+(" · "+link("策略最后收到的双视角",img) if img else "。原始截图未记录。")+" 完整视频未记录。")
    lines.append("")
lines+=["失败回合的已知事实是最后一个控制步未通过环境成功判据。日志中的接合、腕力峰值和超限时长按观测报告；滑牙或卡死的机械原因待验证。","",
        "## 4. 本轮结论与下一步","",
        f"- 同机 PPO、入选 Lowdim-100、入选 RGB-100 的闭环成功率依次为 {100*rates['PPO-300']:.2f}%、{100*rates['Lowdim-100']:.2f}%、{100*rates['RGB-100']:.2f}%。"]
for m in ("Lowdim-100","RGB-100"):
    rows=curves[m]; b=rows[evaluated[m]-1]; l=rows[-1]
    # Compare adjacent 10-epoch windows, limiting interpretation to observed trends.
    def mean(window,k): return np.mean([r[k] for r in window])
    a,z=rows[-20:-10],rows[-10:]
    tv0,tv1=mean(a,"train_loss"),mean(z,"train_loss"); vv0,vv1=mean(a,"val_loss"),mean(z,"val_loss")
    tendency="呈现后段过拟合迹象" if tv1<tv0 and vv1>vv0 else "该窗口未呈现训练下降且验证上升的组合"
    lines.append(f"- {m} 在第 {evaluated[m]} 轮验证损失最低（{b['val_loss']:.5f}），第 81–90 轮至 91–100 轮的训练均值 {tv0:.5f}→{tv1:.5f}、验证均值 {vv0:.5f}→{vv1:.5f}，{tendency}。")
lines+=["","建议在同一批 100 条轨迹上用两个新增训练种子重复低维和双视角实验，每个入选模型各测 1,007 回合，以区分训练种子波动和方法差异。"]
path=directory/(name+".md")
tmp=path.with_suffix(".tmp")
tmp.write_text("\n".join(lines)+"\n")
tmp.replace(path)
print(path,flush=True)
