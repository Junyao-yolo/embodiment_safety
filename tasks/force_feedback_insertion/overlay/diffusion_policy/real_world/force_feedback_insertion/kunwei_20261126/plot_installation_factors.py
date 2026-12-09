import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
RUN=Path("/mnt/data2/wjy_SERL/Embodied_Safety/third_party/diffusion_policy/diffusion_policy/real_world/force_feedback_insertion/kunwei_20261126")
out=Path((RUN/"latest_installation_factors.txt").read_text().strip())
result=json.loads((out/"comparison.json").read_text())
baseline=json.loads((RUN/"baseline.json").read_text())
rows=[json.loads(line) for line in (out/"static_raw.jsonl").read_text().splitlines()]
rows=[r for r in rows if r["kind"]=="sample"]
raw=np.asarray([r["raw"] for r in rows],float)
t=np.asarray([r["mono"] for r in rows]);t-=t[0]
n=max(1,len(raw)//4)
factor=9.80665/10000
delta=np.asarray(result["display_comparison"]["delta_from_fixed_preparation_baseline_counts"])
drift=dict(elapsed_between_report_times_s=result["stability"]["recorded_unix"]-baseline["recorded_unix"],
    mean_difference_counts=delta.tolist(),mean_difference_legacy_display=(delta*factor).tolist(),
    force_mean_difference_norm_legacy_display=float(np.linalg.norm(delta[:3]*factor)),
    last_quarter_minus_first_quarter_counts=(raw[-n:].mean(0)-raw[:n].mean(0)).tolist(),
    interpretation="change between static measurement windows; cause not identified; baseline not overwritten")
result["static_window_comparison"]=drift
(out/"comparison.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
elapsed=drift["elapsed_between_report_times_s"]
display=delta*factor
lines=["",
"## 两段静态测量之间的变化","",
f"与新准备位 baseline.json 相隔约 {elapsed/60:.2f} 分钟，当前实际位置相对保存位的三轴差均小于 0.03 mm。两段均值之差为：","",
"| 轴 | 原始计数变化 | 按旧显示系数换算的变化 |",
"|---|---:|---:|"]
for i,axis in enumerate(["Fx","Fy","Fz","Mx","My","Mz"]):lines.append(f"| {axis} | {delta[i]:+.2f} | {display[i]:+.4f} |")
lines += ["",f"前三轴变化的模长按旧显示系数为 {drift['force_mean_difference_norm_legacy_display']:.3f}。这表示短时稳定之外仍存在跨窗口读数变化；尚不能归因于温漂、线缆作用力、安装应力或其他单一原因。固定零点未被覆盖。",
    "", "图中显示本次原始计数相对之前固定零点的变化，未滤波、未删除样本。",
    "", "![Static counts relative to saved preparation baseline](static_relative_baseline.png)",""]
path=out/"report.md"
with path.open("a") as f:f.write("\n".join(lines))
relative=raw-np.asarray(baseline["mean_raw"])
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False})
fig,axes=plt.subplots(2,1,figsize=(9,6),sharex=True,constrained_layout=True)
colors=["#2563eb","#d97706","#0f766e"]
for j,ax in enumerate(axes):
    for i,color in enumerate(colors):
        k=j*3+i
        ax.plot(t,relative[:,k],lw=.9,color=color,label=["Fx","Fy","Fz","Mx","My","Mz"][k])
    ax.axhline(0,color="#6b7280",lw=.8,ls="--")
    ax.set_ylabel(("Force channels" if j==0 else "Torque channels")+"\n(counts from saved baseline)")
    ax.grid(axis="y",alpha=.2)
    ax.legend(ncol=3,loc="upper right")
axes[1].set_xlabel("Elapsed time (s)")
fig.suptitle("Static KWR75A readings at the new preparation pose",fontsize=14)
fig.savefig(out/"static_relative_baseline.png",dpi=180)
fig.savefig(out/"static_relative_baseline.pdf")
plt.close(fig)
print(json.dumps({"directory":str(out),"window_comparison":drift,"files":[p.name for p in out.iterdir()]},indent=2))
