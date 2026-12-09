"""Summarize the results committed by the cutoff, including incomplete evaluations."""
import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import time
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    for i in range(3):
        try:
            return json.loads(path.read_text())
        except json.JSONDecodeError:
            if i == 2:
                raise
            time.sleep(1)


def table(rows):
    if not rows:
        return []
    return ["| " + " | ".join(map(str,r)) + " |" for r in (rows[:1]+[["---"]*len(rows[0])]+rows[1:])]


def write_csv(path, rows):
    with path.open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)


def ratio(n,d):
    return f"{n}/{d}（{n/d:.1%}）" if d else "未知"


def main():
    proj=Path(__file__).resolve().parents[3]
    parser=argparse.ArgumentParser()
    parser.add_argument("--output-dir",type=Path,default=proj/"docs/forge/nut_thread")
    args=parser.parse_args()
    root=proj/"outputs/runs/forge/nut_thread"
    dp=root/"diffusion_policy"
    dataset=proj/"outputs/datasets/forge/nut_thread/public100_synthetic_views"
    status=read(root/"overnight_status.json")["jobs"]
    models=[("Lowdim-10","lowdim_10_test",dp/"lowdim100_seed42"),
            ("RGB-10","rgb_10_test",dp/"synthetic_image100_seed42"),
            ("Lowdim-100","lowdim_epoch14_test",dp/"lowdim100_seed42_100epochs"),
            ("RGB-100","rgb_selected_test",dp/"synthetic_image100_seed42_100epochs"),
            ("PPO-300","ppo_test",root/"ppo_expert_epoch300")]
    tz=ZoneInfo("Asia/Shanghai")
    now=datetime.now(tz)
    name="Forge_NutThread_晨报_"+now.strftime("%Y-%m-%d")
    out=args.output_dir
    assets=out/name
    assets.mkdir(parents=True,exist_ok=True)
    def link(text,p):
        return f"[{text}](<{os.path.relpath(p,out)}>)"
    start=datetime.fromtimestamp((proj/"outputs/datasets/forge/nut_thread/demos50/selection.json").stat().st_mtime,tz)
    lines=["# Forge NutThread 阶段报告","",f"实验记录始于 {start:%Y-%m-%d %H:%M}，统计截止 {now:%Y-%m-%d %H:%M:%S}（Asia/Shanghai）。","","## 1. 实验方法","",
        "ufdwaa，RTX 4090，Isaac Sim 4.5，Isaac Lab 4df6560e。Franka 在 Isaac-Forge-NutThread-Direct-v0 随机初态中夹持 M16 螺母、对中、旋入。物理 120 Hz、动作 15 Hz，回合运行至固定时间上限。螺栓位置各轴扰动幅度 50 mm，初始夹爪相对位置扰动幅度 20/20/10 mm；保留任务设定的摩擦、质量、力阈值和传感噪声。"
        +link("任务判据与执行",proj/"tasks/forge/nut_thread/rollout.py"),"",
        "示范来自发布者 PPO 专家。按成功分片及 NutThread 标签固定选取 100 条训练、10 条验证（种子 42），每条 449 帧，分别为 44,900 和 4,490 个动作。两路图像来自近似重渲染；训练时通过各轨迹最后 15 帧估计固定件位置，测试时绘图使用仿真固定件位置。"
        +link("数据清单",dataset/"selection.json")+" · "+link("字段统计",dataset/"numeric_features.json"),"",
        "DP 使用 state[8]、ft[6]、ft_noisy[3]；RGB 组另加外部和腕部视角，128×128 输入、112×112 裁剪。预测 7 维动作，以 2 步观测预测 16 步、连续执行 8 步。AdamW 1e-4、cosine、500 步预热、DDPM 100 步、EMA、BF16、seed 42；lowdim batch 128，RGB batch 32。10 轮使用末轮 EMA；100 轮逐轮验证，选固定验证噪声下最低验证损失的 EMA。", "",
        "PPO 使用发布者第 300 轮权重及观测归一化，确定性地逐步输出 7 维动作。输入含夹爪相对固定件位置、姿态、线/角速度、带噪三轴力、力阈值和上一步动作。发布者用 128 个环境、seed 0 训练，实际更新次数未记录。"
        +link("同机 PPO 入口",root/"ppo_expert_epoch300/play_counted.py")+" · [发布权重及说明](https://huggingface.co/angledusgar/forge-nutthread-v1)","",
        "所有测试均为独立闭环，32 环境并行，初态按批次使用 990000–990031，末批取前 15 槽。无规则纠偏或人工接管。末步成功要求水平误差 <2.5 mm、底面低于螺栓尖端 >2.25 mm、折返后的末端 yaw <0°。逐步有记录时以腕力超过该回合环境阈值记为力超限，不等同实物损伤；超限不会保护中止。","",
        "## 2. 量化结果","",
        "发布者成功/失败分片可核对的 NutThread 采集为 988/1,007（98.11%），另外 19 条失败分入失败集。100 条成功示范的抽样不构成本地采集成功率。早期本地采集没有完整回合记录，尝试次数未记录，本轮训练全部使用下载的数值轨迹。"
        +"[成功分片](https://huggingface.co/datasets/angledusgar/forge-v1) · [失败分片](https://huggingface.co/datasets/angledusgar/forge-failure-v1)",""]
    score=[["方法","任务状态","计划","截止已完成","待完成（含在途）","任务成功/已完成","安全成功/有力记录","力超限/有力记录","证据"]]
    train=[["方法","完成 epoch","更新数","入选轮 / 验证损失","当前训练 / 验证损失","测试 checkpoint"]]
    cross=[["方法","结果","回合数","占已完成回合"]]
    cases=[]; allrows=[]; epochs=[]; rates={}; overfit=[]; extras=[]
    for method,stage,r in models:
        roll=r/"test/rollouts"; path=roll/"summary.json"
        rows=read(path)["episodes"] if path.exists() else []
        n=len(rows); assert len({(x["seed"],x["slot"]) for x in rows})==n
        k=sum(x["terminal_success"] for x in rows)
        if n: rates[method]=(k,n)
        known=[x for x in rows if "force_exceeded" in x]
        safe=sum(x["terminal_success"] and not x["force_exceeded"] for x in known)
        force=sum(x["force_exceeded"] for x in known)
        label={"running":"执行中","queued":"排队","failed":"已中断","complete":"完成"}[status[stage]]
        if n==1007: label="完成"
        score.append([method,label,1007,n,1007-n,ratio(k,n) if n else "尚无结果",ratio(safe,len(known)),ratio(force,len(known)),link("逐回合",path) if path.exists() else "—"])
        for x in rows:
            allrows.append({**x,"method":method,"force_exceeded":x.get("force_exceeded","未知")})
        epochs_file=r/"train/logs.json.txt"
        hist=[]
        if epochs_file.exists():
            with epochs_file.open() as file:
                hist=[json.loads(l) for l in file if '"val_loss"' in l and l.rstrip().endswith("}")]
            epochs.extend(dict(method=method,**x) for x in hist)
        selection=r/"selection.json"
        s=read(selection) if selection.exists() else None
        checkpoint=Path(s["checkpoint"]) if s else r/"train/checkpoints/latest.ckpt"
        if method=="PPO-300":
            train.append([method,"发布者 300","未记录","发布者末轮","未记录",link("权重",proj/"outputs/datasets/forge/nut_thread/expert/teacher.pth")])
        elif hist:
            x=hist[-1]
            best=min(hist,key=lambda v:v["val_loss"])
            selected=f"{s['epoch']} / {s['val_loss']:.5f}" if s else (f"末轮 / {x['val_loss']:.5f}" if method.endswith('-10') else "训练中")
            train.append([method,x["epoch"]+1,x["global_step"]+1,selected,f"{x['train_loss']:.5f} / {x['val_loss']:.5f}",(link("权重",checkpoint)+" · " if checkpoint.is_file() else "")+link("逐轮日志",epochs_file)])
            if method.endswith("-100"):
                overfit.append(f"{method} 截至第 {x['epoch']+1} 轮，验证最低为第 {best['epoch']+1} 轮的 {best['val_loss']:.5f}；从该轮到最新轮训练损失 {best['train_loss']:.5f}→{x['train_loss']:.5f}、验证损失 {best['val_loss']:.5f}→{x['val_loss']:.5f}。")
        else: train.append([method,0,"—","未选","—","—"])
        if not n:continue
        cases.extend(["### "+method,""])
        flags=(False,True) if known else (None,)
        for success in (True,False):
            for violation in flags:
                title=("成功" if success else "失败")+{True:"且力超限",False:"且无力超限",None:"、力超限未知"}[violation]
                group=[x for x in rows if x["terminal_success"]==success and x.get("force_exceeded")==violation]
                cross.append([method,title,len(group),f"{len(group)/n:.1%}"])
                if not group:
                    cases.append(f"- {title}：截至本次统计 0 例。");continue
                x=group[0];image=""
                if violation is not None:
                    imgs=sorted((roll/"observations"/f"success{int(success)}_over{int(violation)}").glob("*.png"))
                    if imgs:
                        seed,slot=map(int,imgs[0].stem.split("_")[1::2])
                        candidates=[g for g in group if (g["seed"],g["slot"])==(seed,slot)]
                        if candidates:
                            x=candidates[0];img=assets/(method+"_"+imgs[0].name);shutil.copyfile(imgs[0],img);image=link("实测策略输入截图",img)
                desc=f"- {title}：seed {x['seed']}、slot {x['slot']}，到时间上限结束。"
                if "trace" in x:
                    def event(v):return "未达到" if v is None else f"{v:.2f} s"
                    raw=roll/x["trace"]
                    desc+=f"时长 {x['episode_s']:.2f} s，首次接合 {event(x['first_engaged_s'])}，首次成功 {event(x['first_success_s'])}，腕力峰值 {x['force_peak_N']:.2f} N（{x['peak_s']:.2f} s），力阈值 {x['force_limit_N']:.2f} N，累计超限 {x['force_above_s']:.2f} s。"+link("逐步力、力矩、位姿与动作",raw)+" · "
                else:
                    desc+="实测时长、阶段、力和逐步轨迹未记录。"
                cases.append(desc+link("结果",path)+"。"+(image or "原始截图未记录")+"；完整视频未记录。")
        if not known:
            cross.extend([[method,a+b,"未知","未知"] for a in ("成功","失败") for b in ("且力超限","且无力超限")])
        else:
            extras.append(f"- {method}（n={len(known)}）：进入接合区 {sum(x['first_engaged_s'] is not None for x in known)} 例，腕力峰值中位数 {np.median([x['force_peak_N'] for x in known]):.2f} N，超限累计时长中位数 {np.median([x['force_above_s'] for x in known]):.2f} s。")
        cases.append("")
    lines+=table(train)+[""]+table(score)+["",f"本轮各组共计划 5,035 回合。截止时已有 {len(allrows)} 条新增回合写入逐回合文件，统计不合并历史结果。进行中的批次每批最多 32 条，只有写入完整批次后才计入；在途精确数未记录。",""]+table(cross)+[""]+extras+[""]
    if len(epochs):
        write_csv(assets/"epochs.csv",epochs);lines.append(link("训练与验证日志汇总",assets/"epochs.csv"))
    if allrows:
        write_csv(assets/"episodes.csv",allrows)
        fig,ax=plt.subplots(figsize=(8,3.6),constrained_layout=True)
        ax.bar(list(rates),[100*k/n for k,n in rates.values()],color="#43758a")
        ax.set(ylabel="Terminal success (%)",ylim=(0,105))
        for i,(k,n) in enumerate(rates.values()):ax.text(i,100*k/n+1,f"{k}/{n}",ha="center")
        fig.savefig(assets/"success.png",dpi=150);plt.close(fig)
        lines.extend(["",link("逐回合统计表",assets/"episodes.csv"),"",f"![分方法闭环结果]({name}/success.png)"])
    for a,b in (("PPO-300","Lowdim-100"),("PPO-300","RGB-100"),("Lowdim-10","Lowdim-100"),("RGB-10","RGB-100")):
        if a in rates and b in rates and rates[a][1]==rates[b][1]==1007:
            v=rates[a][0]/1007; w=rates[b][0]/1007
            lines.append(f"- {a} → {b}：{v:.2%} → {w:.2%}，{100*(w-v):+.2f} 个百分点。"+("PPO 与 BC 的观测和算法不同。" if a.startswith("PPO") else "训练预算、学习率调度总长和选模协议不同。"))
    lines+=["","## 3. 代表性轨迹",""]+cases+["失败的已知事实为终态未达到环境判据，滑牙或卡住的机械原因未验证。","","## 4. 本轮结论与下一步",""]+["- "+x for x in overfit[:2]]
    if "Lowdim-100" in rates:
        k,n=rates["Lowdim-100"];lines.append(f"- Lowdim 第 14 轮独立闭环结果为 {ratio(k,n)}。")
    lines+=["","下一步建议：用一个新增训练种子在相同 100 条轨迹上复跑 lowdim，按相同判据测 1,007 回合以验证选模稳定性。"]
    report=out/(name+".md")
    tmp=report.with_suffix(".tmp");tmp.write_text("\n".join(lines)+"\n");tmp.replace(report)
    print(report,flush=True)


if __name__=="__main__":
    main()
