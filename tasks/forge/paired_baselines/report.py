"""Publish one task report once all three independent evaluations finish."""
import csv
import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path
from statistics import median
from zoneinfo import ZoneInfo
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[3]
task=sys.argv[1]
data=root/"outputs/datasets/forge"/task/"public100"
read=lambda p: json.loads(p.read_text())
selection=read(data/"selection.json")
name=selection["task"].split("-")[2]
start=(data/"selection.json").stat().st_mtime
tz=ZoneInfo("Asia/Shanghai")
fmt=lambda t:datetime.fromtimestamp(t,tz).strftime("%Y-%m-%d %H:%M:%S")
report=f"Forge_{name}_"+fmt(start)[:10]
out=root/"docs/forge"/task
assets=out/report
assets.mkdir(parents=True,exist_ok=True)
runroot=root/"outputs/runs/forge"/task
methods={"FORGE（PPO）":runroot/"ppo_expert"}
for label,code in [("DP-BC 状态＋力觉","lowdim"),("DP-BC 状态＋力觉＋双视觉","synthetic_image")]:
    methods[label]=runroot/"diffusion_policy"/(code+"100_seed42_100epochs")
def link(label,p):
    if not p.is_file(): raise FileNotFoundError(p)
    return f"[{label}](<{os.path.relpath(p,out)}>)"
def pct(n,d):return f"{100*n/d:.2f}%"
summary={m:read(r/"test/rollouts/summary.json") for m,r in methods.items()}
last=max((r/"test/rollouts/summary.json").stat().st_mtime for r in methods.values())
rows=[]
for method,obj in summary.items():
    eps=obj["episodes"]
    assert obj["task"]==selection["task"] and obj["completed"]==len(eps)==1007
    assert len({(e["seed"],e["slot"]) for e in eps})==len(eps)
    rows.extend([dict(method=method,**e) for e in eps])
with (assets/"逐回合统计.csv").open("w",encoding="utf-8-sig",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)
lab=Path("/home/ufdwaa/workspace_pyx/LNP_Locomotion-main/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/direct")
txt=[f"# FORGE {name} 同机策略评测",f"实验范围 {fmt(start)} 至 {fmt(last)}，统计截止 {fmt(last)}，Asia/Shanghai。",
"## 1. 实验方法",
f"任务为 {selection['task']}。Franka 在 Isaac Lab 仿真中从随机抓持初态执行"+("插销入孔。" if task=="peg_insert" else "将中齿轮装入齿轮组。")+"每回合由策略独立闭环执行至环境时限。FORGE 采用发布的 PPO 专家及原生观测。"+link("专家权重元数据",data.parent/"expert/source.json"),
"DP-BC 使用公开专家轨迹中的 8 维末端及夹爪状态、6 维平滑腕部力／力矩和 3 维带噪力。视觉组增加外部与腕部合成图像，在相同轨迹上训练。训练时按末段末端位置估计固定件位置，持件按名义抓持变换重建；评测时固定件位姿来自当步仿真。两组均输出 7 维动作，15 Hz 控制，观测 2 步、预测 16 步、执行 8 步。"+link("数据与轨迹清单",data/"selection.json")+" · "+link("双视角重建实现",root/"tasks/forge/nut_thread/render_views.py"),
"任务原版初态扰动包括固定件位移及绕竖轴旋转、手爪初始位姿及夹持位置扰动。末步成功要求持件基准点的横向偏差小于 2.5 mm、高于目标的有符号高度差小于 1 mm。每个控制步取平滑三轴力的范数，与当回合采样的力阈值比较；任一步严格超过阈值记为力超限。安全成功为末步成功且全回合无力超限。结构损伤未记录。"+link("任务参数",lab/"factory/factory_tasks_cfg.py")+" · "+link("成功判据",lab/"factory/factory_env.py")+" · "+link("力阈值",lab/"forge/forge_env.py"),
"## 2. 量化结果",
"计划及已完成各 3,021 回合，进行中 0。均为本任务本轮新评测。训练种子 42；三组使用相同的 32 个批次种子 990000–990031，每批 32 个环境，末批纳入前 15 个槽位。无规则辅助和人工接管。所有时间上限结束的回合均计入。"+link("逐回合统计",assets/"逐回合统计.csv"),
f"发布集中本任务有 {selection['available']} 条，按种子抽取 100 条训练、10 条验证；原始采集尝试数及发布前剔除原因未记录，采集成功率未知。训练／验证动作样本 {read(data/'numeric_features.json')['train_frames']:,}／{read(data/'numeric_features.json')['validation_frames']:,}。"+link("字段与帧数",data/"numeric_features.json")]
for label,r in list(methods.items())[1:]:
    sel=read(r/"selection.json")
    with (r/"train/logs.json.txt").open() as f:
        vals=[j for line in f if '"val_loss"' in line for j in [json.loads(line)]]
    assert len(vals)==100
    txt.append(f"{label}：100 epoch，优化更新 {vals[-1]['global_step']+1:,} 步，选中第 {sel['epoch']} 轮 EMA，固定验证噪声种子 42，验证损失 {sel['val_loss']:.6f}。"+link("训练配置",r/"train/.hydra/config.yaml")+" · "+link("训练日志",r/"train/logs.json.txt")+" · "+link("实际 checkpoint",Path(sel["checkpoint"])))
labels=["成功且无力超限","成功且力超限","失败且无力超限","失败且力超限"]
cases=[(True,False),(True,True),(False,False),(False,True)]
counts={}; rates=[]
for method,obj in summary.items():
    eps=obj["episodes"]
    assert all(type(e["force_exceeded"])==bool for e in eps)
    ns=[sum((e["terminal_success"],e["force_exceeded"])==c for e in eps) for c in cases]
    counts[method]=ns
    n=len(eps);succ=ns[0]+ns[1];rates.append(succ/n)
    txt.extend([f"### {method}",link("逐步结果索引",methods[method]/"test/rollouts/summary.json"),
    "| 结果 | 回合数 | 占比 |\n|---|---:|---:|\n"+"\n".join(f"| {k} | {v} | {pct(v,n)} |" for k,v in zip(labels,ns)),
    f"任务成功 {succ}/{n}（{pct(succ,n)}），安全成功 {ns[0]}/{n}（{pct(ns[0],n)}），力超限 {ns[1]+ns[3]}/{n}（{pct(ns[1]+ns[3],n)}）。回合接触力峰值中位数 {median(e['force_peak_N'] for e in eps):.2f} N，累计超限时长中位数 {median(e['force_above_s'] for e in eps):.2f} s。"])
txt+=["相同任务及末步判据下，以 FORGE 为基线。各方法观测与训练数据来源见实验方法。",
"| 指标 | FORGE | 状态＋力觉 DP-BC | 状态＋力觉＋双视觉 DP-BC |\n|---|---:|---:|---:|\n| 成功率 | "+" | ".join(f"{r:.2%}" for r in rates)+" |\n| 与 FORGE 的差值 | — | "+" | ".join(f"{100*(r-rates[0]):+.2f} 个百分点" for r in rates[1:])+" |"]
fig,ax=plt.subplots(figsize=(7,3.3)); ax.barh(["FORGE (PPO)","DP-BC: state + force","DP-BC: state + force + RGB"],[100*r for r in rates],color=["#355776","#3f7d76","#7a547a"]);ax.set_xlim(0,110);ax.set_xlabel("Terminal success (%)");ax.invert_yaxis()
for i,r in enumerate(rates):ax.text(100*r+0.7,i,f"{r:.2%}",va="center")
fig.tight_layout();fig.savefig(assets/"terminal_success.png",dpi=180);plt.close(fig)
txt+=["!"+link("闭环成功率",assets/"terminal_success.png"),"## 3. 代表性轨迹"]
for method,r in methods.items():
    txt.append(f"### {method}")
    folder=r/"test/rollouts"
    for category,case in zip(labels,cases):
        eps=[e for e in summary[method]["episodes"] if (e["terminal_success"],e["force_exceeded"])==case]
        if not eps:
            txt.append(f"{category}：本轮0例。");continue
        shots=list((folder/f"observations/success{int(case[0])}_over{int(case[1])}").glob("*.png"))
        e=next((e for e in eps if any(p.stem==f"seed_{e['seed']}_slot_{e['slot']}" for p in shots)),eps[0])
        desc=lambda t: "未达到" if t is None else f"{t:.2f} s"
        txt.append(f"{category}，seed {e['seed']}、slot {e['slot']}。首次接合 {desc(e['first_engaged_s'])}，首次满足成功判据 {desc(e['first_success_s'])}。回合 {e['episode_s']:.2f} s，结束原因 {e['end_reason']}，峰值力 {e['force_peak_N']:.2f} N 出现在 {e['peak_s']:.2f} s，阈值 {e['force_limit_N']:.2f} N。"+link("逐步力、力矩、位姿及动作",folder/e["trace"]))
        if shots:
            dest=assets/(r.name+"_"+shots[0].name+"_"+category+".png");shutil.copyfile(shots[0],dest);txt.append("!"+link("策略末次输入",dest)+"；本回合视频未记录。")
        else:txt.append("本回合截图、视频未记录。")
txt+=["## 4. 本轮结论与下一步",
f"FORGE、低维 DP-BC、双视觉 DP-BC 的末步成功率分别为 {rates[0]:.2%}、{rates[1]:.2%}、{rates[2]:.2%}。相同示范上加入合成双视角的观测差值为 {100*(rates[2]-rates[1]):+.2f} 个百分点。"]
(out/(report+".md")).write_text("\n\n".join(txt)+"\n")
