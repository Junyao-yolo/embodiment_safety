"""Fx, Fy, Fz in newtons from the KWR75A EtherCAT PDO, plus the force resultant."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

RUN = Path(__file__).resolve().parent
OUT = RUN / "figures" / "force_torque_concat"
OUT.mkdir(parents=True, exist_ok=True)
# Manual section 5: 0x6020:01-03 are DINT, 0.0001 kg per count.
COUNT_TO_N = 9.80665 / 10000
RATED_N = 50.0
meta = json.loads((RUN / "prepared" / "manifest.json").read_text())
baseline = json.loads((RUN / "baseline_post_return_1795679835071014934.json").read_text())
bias = np.asarray(baseline["mean_raw"], dtype=np.float64)
stored = np.load(RUN / "prepared" / "force_history.npy").astype(np.float64).reshape(-1, 10, 6)
pdo = stored + bias
force = pdo[:, :, :3] * COUNT_TO_N
resultant = np.linalg.norm(force, axis=2)
latest = force[:, -1]
latest_resultant = resultant[:, -1]
bounds = [(e["offset"], e["offset"] + e["rows"], e["split"]) for e in meta["episodes"]]
names = ["Fx", "Fy", "Fz"]
colors = ["#1f4e79", "#c47b00", "#2a6f4e"]

peak = int(np.argmax(latest_resultant))
summary = {
    "conversion": "F_N = PDO_DINT * 9.80665 / 10000",
    "pdo_index": "0x6020:01 Fx, :02 Fy, :03 Fz",
    "rated_axis_N": RATED_N,
    "baseline_counts": bias.round(1).tolist(),
    "peak_step": peak,
    "peak_pdo_counts": pdo[peak, -1].round(1).tolist(),
    "peak_force_N": latest[peak].round(3).tolist(),
    "peak_resultant_N": round(float(latest_resultant[peak]), 3),
    "force_min_N": latest.min(0).round(3).tolist(),
    "force_max_N": latest.max(0).round(3).tolist(),
    "resultant_max_N": round(float(latest_resultant.max()), 3),
    "steps_any_axis_beyond_50N": int(np.any(np.abs(latest) > RATED_N, axis=1).sum()),
    "steps": int(len(latest)),
}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))

font = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
if Path(font).exists():
    font_manager.fontManager.addfont(font)
    plt.rcParams["font.family"] = "Noto Sans CJK JP"
plt.rcParams.update({"axes.unicode_minus": False, "font.size": 9, "axes.linewidth": 0.6})

def mark(ax):
    for start, end, split in bounds:
        ax.axvspan(start, end - 1, color="#f4e7c5" if split == "val" else "#f7f7f7", zorder=0)
        ax.axvline(start, color="#bbbbbb", linewidth=0.4, zorder=1)

x = np.arange(len(latest))
fig, axes = plt.subplots(2, 1, figsize=(14.5, 7.2), sharex=True, constrained_layout=True)
fig.suptitle("20 条示范的 PDO 原值换算    F = 原始计数 × 0.000980665    虚线是 KWR75A 单轴额定 50 N", fontsize=12)
mark(axes[0])
for channel in range(3):
    axes[0].fill_between(x, force[:, :, channel].min(1), force[:, :, channel].max(1),
                         color=colors[channel], alpha=0.15, linewidth=0)
    axes[0].plot(x, latest[:, channel], color=colors[channel], linewidth=0.7, label=names[channel])
axes[0].axhline(RATED_N, color="#888888", linewidth=0.7, linestyle="--")
axes[0].axhline(-RATED_N, color="#888888", linewidth=0.7, linestyle="--")
axes[0].set_ylabel("力 / N")
axes[0].legend(ncol=3, frameon=False, loc="upper right")
axes[0].set_xlim(0, len(x) - 1)

mark(axes[1])
axes[1].fill_between(x, resultant.min(1), resultant.max(1), color="#6b4c2a", alpha=0.15, linewidth=0)
axes[1].plot(x, latest_resultant, color="#6b4c2a", linewidth=0.7, label="三轴合力")
axes[1].axhline(RATED_N, color="#888888", linewidth=0.7, linestyle="--", label="单轴额定 50 N")
axes[1].set_ylabel("合力 / N")
axes[1].set_xlabel("拼接后的控制步    浅黄为 4 条验证    色带是该步 10 个 PDO 样本")
axes[1].legend(ncol=2, frameon=False, loc="upper right")
fig.savefig(OUT / "concat_force_torque.png", dpi=140)
plt.close(fig)

episode = next(i for i, (start, end, _) in enumerate(bounds) if start <= peak < end)
start, end, split = bounds[episode]
left, right = max(start, peak - 25), min(end, peak + 25)
local = np.arange(left, right)
fig, axes = plt.subplots(2, 1, figsize=(12.5, 6.4), sharex=True, constrained_layout=True)
fig.suptitle(
    f"第 {episode + 1} 条（{split}）合力最大的一帧    "
    f"PDO Fx {pdo[peak,-1,0]:.0f}、Fy {pdo[peak,-1,1]:.0f}、Fz {pdo[peak,-1,2]:.0f}",
    fontsize=12,
)
for channel in range(3):
    for step_index in local:
        axes[0].plot(np.full(10, step_index), force[step_index, :, channel],
                     color=colors[channel], marker="o", markersize=2.2, linewidth=0.6, alpha=0.85)
    axes[0].plot([], [], color=colors[channel], label=names[channel])
axes[0].axhline(RATED_N, color="#888888", linewidth=0.7, linestyle="--")
axes[0].axhline(-RATED_N, color="#888888", linewidth=0.7, linestyle="--")
axes[0].axvline(peak, color="#999999", linewidth=0.6)
axes[0].set_ylabel("力 / N")
axes[0].legend(ncol=3, frameon=False, loc="upper right")
axes[1].plot(local, latest_resultant[left:right], color="#6b4c2a", marker="o", markersize=3, linewidth=0.8)
axes[1].axhline(RATED_N, color="#888888", linewidth=0.7, linestyle="--")
axes[1].axvline(peak, color="#999999", linewidth=0.6)
axes[1].set_ylabel("合力 / N")
axes[1].set_xlabel("控制步")
fig.savefig(OUT / "window_samples_zoom.png", dpi=140)
plt.close(fig)
