"""Overlay recorded force-colored paths on a real external-camera frame."""
from pathlib import Path
import json
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import FuncNorm
from matplotlib.collections import LineCollection
from matplotlib.cm import ScalarMappable
from matplotlib import font_manager

RUN=Path(__file__).resolve().parent
OUT=RUN/"figures/force_distribution"
data=np.load(OUT/"plot_data.npz")
xyz=data["xyz_mm"];force=data["force_reference_N"];spatial=data["spatial_mean_force_reference_N"]
episodes=json.loads((OUT/"episodes.json").read_text())
registration=json.loads((OUT/"camera_registration.json").read_text())
uv=np.c_[xyz,np.ones(len(xyz))]@np.asarray(registration["matrix"])
norm=FuncNorm((np.log1p,np.expm1),vmin=0,vmax=450);cmap=plt.get_cmap("plasma")
font_manager.fontManager.addfont(str(OUT/"fonts/NotoSerifCJKsc-Regular.otf"))
plt.rcParams.update({"font.family":"Noto Serif CJK SC","axes.unicode_minus":False,"font.size":10,"text.color":"#222222","axes.edgecolor":"#777777","axes.linewidth":.6,"pdf.fonttype":42,"ps.fonttype":42})
def frame_dir(row):
    path=Path(row["path"]);session=path.parents[1]
    meta=json.loads((session/"session.json").read_text())
    item=next(e for e in meta["episodes"] if e["path"]=="trajectories/"+path.name)
    return session/item["full_resolution"]/"side_policy"

base_dir=frame_dir(episodes[0])
background=cv2.cvtColor(cv2.imread(str(base_dir/"000000.png")),cv2.COLOR_BGR2RGB)
fig=plt.figure(figsize=(12,7),facecolor="white")
fig.text(.5,.945,"相机视角下的合力分布",ha="center",fontsize=16)
ax=fig.add_axes([.035,.205,.67,.65])
ax.imshow(background)
for row in episodes:
    a,b=row["offset"],row["offset"]+row["rows"]
    pts=uv[a:b];segments=np.stack([pts[:-1],pts[1:]],axis=1)
    lc=LineCollection(segments,cmap=cmap,norm=norm,linewidths=1.0,alpha=.9)
    lc.set_array((spatial[a:b-1]+spatial[a+1:b])/2)
    ax.add_collection(lc)
ax.set_xlim(270,1040);ax.set_ylim(560,0);ax.axis("off")
ax.set_title("(a) 轨迹投影（n = 20，近似配准）",loc="left",fontsize=11,pad=9)
for y,index,title in [(.665,20,"(b) 接近抓取"),(.43,100,"(c) 插接"),(.195,150,"(d) 结束")]:
    im=cv2.cvtColor(cv2.imread(str(base_dir/f"{index:06d}.png")),cv2.COLOR_BGR2RGB)
    panel=fig.add_axes([.745,y,.215,.19])
    panel.imshow(im);panel.set_xlim(370,870);panel.set_ylim(540,0);panel.axis("off")
    panel.set_title(title,loc="left",fontsize=11,pad=6)
cb=fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),
    cax=fig.add_axes([.20,.12,.60,.021]),orientation="horizontal")
cb.set_ticks([0,1,5,10,30,100,300,450]);cb.ax.tick_params(labelsize=9,width=.5,length=3)
cb.set_label("空间平均合力 / N（倍率未校验）",fontsize=10,labelpad=5)
for ext in ["png","pdf","svg"]:
    fig.savefig(OUT/("camera_force_overlay."+ext),dpi=300,facecolor="white",bbox_inches="tight",pad_inches=.3)
plt.close(fig)
print("FIGURE",OUT/"camera_force_overlay.png",flush=True)
