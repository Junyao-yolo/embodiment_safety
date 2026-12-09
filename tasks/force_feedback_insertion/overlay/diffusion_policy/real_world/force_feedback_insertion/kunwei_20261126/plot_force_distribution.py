"""Render force magnitude along recorded Cartesian demonstration paths."""
from pathlib import Path
import json,csv,collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import FuncNorm
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from matplotlib.cm import ScalarMappable
from matplotlib import font_manager

RUN=Path(__file__).resolve().parent
OUT=RUN/"figures/force_distribution"
OUT.mkdir(parents=True,exist_ok=True)
meta=json.loads((RUN/"prepared/manifest.json").read_text())
state=np.load(RUN/"prepared/state.npy",mmap_mode="r")
wrench=np.load(RUN/"prepared/force_history.npy",mmap_mode="r")[:,-6:].astype(float)
xyz=state[:,:3].astype(float)*1000
force=np.linalg.norm(wrench[:,:3],axis=1)*.000980665
torque=np.linalg.norm(wrench[:,3:],axis=1)*.000980665
origin=np.asarray(json.loads((RUN/"start.json").read_text())["pose"][:3])*1000
cells=np.floor((xyz-origin)/5).astype(int)
grid=collections.defaultdict(list);episodes=[];progress=np.linspace(0,1,101)
for i,row in enumerate(meta["episodes"]):
    a,b=row["offset"],row["offset"]+row["rows"]
    local=collections.defaultdict(list)
    for j in range(a,b):local[tuple(cells[j])].append(force[j])
    for key,values in local.items():grid[key].append(float(np.mean(values)))
    episodes.append(dict(id=i+1,split=row["split"],path=row["path"],offset=a,rows=b-a,
        force_mean=float(force[a:b].mean()),force_max=float(force[a:b].max())))
cellmean={k:float(np.mean(v)) for k,v in grid.items()}
spatial=np.array([cellmean[tuple(c)] for c in cells])
profiles=np.stack([np.interp(progress,np.linspace(0,1,r["rows"]),force[r["offset"]:r["offset"]+r["rows"]]) for r in episodes])
norm=FuncNorm((np.log1p,np.expm1),vmin=0,vmax=450)
cmap=plt.get_cmap("plasma")
font_manager.fontManager.addfont(str(OUT/"fonts/NotoSerifCJKsc-Regular.otf"))
plt.rcParams.update({"font.family":"Noto Serif CJK SC","axes.unicode_minus":False,
    "font.size":10,"axes.labelcolor":"#222222","text.color":"#222222",
    "axes.edgecolor":"#777777","axes.linewidth":.6,"pdf.fonttype":42,"ps.fonttype":42})
fig=plt.figure(figsize=(12,6.8),facecolor="white")
fig.text(.5,.945,"示范轨迹的合力分布（n = 20）",ha="center",fontsize=16)
ax=fig.add_axes([.005,.23,.49,.61],projection="3d",computed_zorder=False)
for row in episodes:
    a,b=row["offset"],row["offset"]+row["rows"];points=xyz[a:b]
    seg=np.stack([points[:-1],points[1:]],axis=1)
    lc=Line3DCollection(seg,cmap=cmap,norm=norm,linewidths=1.1,alpha=.9)
    lc.set_array((spatial[a:b-1]+spatial[a+1:b])/2)
    ax.add_collection3d(lc)
ax.auto_scale_xyz(xyz[:,0],xyz[:,1],xyz[:,2])
ax.set_xlabel("X / mm",labelpad=7);ax.set_ylabel("Y / mm",labelpad=7);ax.set_zlabel("Z / mm",labelpad=6)
ax.set_box_aspect(np.ptp(xyz,axis=0))
ax.view_init(elev=23,azim=-62)
for axis in [ax.xaxis,ax.yaxis,ax.zaxis]:
    axis.pane.fill=False
    axis._axinfo["grid"].update(color="#dddddd",linewidth=.4)
ax.tick_params(labelsize=8,pad=1)
fig.text(.055,.855,"(a) 空间平均合力",fontsize=12)
heat=fig.add_axes([.57,.32,.37,.50])
heat.imshow(profiles,aspect="auto",origin="upper",extent=[0,100,20.5,.5],
    cmap=cmap,norm=norm,interpolation="nearest")
fig.text(.57,.855,"(b) 各轨迹合力",fontsize=12)
heat.set_yticks([1,5,10,15,20]);heat.set_ylabel("示范编号")
heat.tick_params(axis="x",bottom=False,labelbottom=False)
avg=fig.add_axes([.57,.245,.37,.045])
avg.imshow(profiles.mean(0)[None,:],aspect="auto",extent=[0,100,0,1],
    cmap=cmap,norm=norm,interpolation="nearest")
avg.set_yticks([.5],["均值"]);avg.tick_params(axis="y",length=0)
avg.set_xticks([0,25,50,75,100]);avg.set_xlabel("归一化记录进度 / %",labelpad=6)
cb=fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),
    cax=fig.add_axes([.20,.105,.60,.022]),orientation="horizontal")
cb.set_ticks([0,1,5,10,30,100,300,450]);cb.ax.tick_params(labelsize=9,width=.5,length=3)
cb.set_label("合力 / N",fontsize=10,labelpad=5)
for ext in ["png","pdf","svg"]:
    fig.savefig(OUT/("trajectory_force_distribution."+ext),dpi=300,facecolor="white",bbox_inches="tight",pad_inches=.3)
plt.close(fig)
np.savez_compressed(OUT/"plot_data.npz",xyz_mm=xyz,force_reference_N=force,torque_reference_Nm=torque,
    spatial_mean_force_reference_N=spatial,progress=progress,profiles=profiles)
(OUT/"episodes.json").write_text(json.dumps(episodes,indent=2)+"\n")
method=dict(episodes=20,decision_points=len(xyz),spatial_bin_mm=5,aggregation="mean of per-trajectory per-cell mean force magnitudes",force="norm of latest baseline-subtracted force sample per decision; torque excluded",conversion_factor=.000980665,physical_conversion_verified=False,progress="normalized decision index",spatial_cells=len(grid),spatial_cells_multiple_trajectories=sum(len(v)>1 for v in grid.values()),trajectory_equal_weight_mean_N=float(np.mean([r["force_mean"] for r in episodes])),maximum_reference_N=float(force.max()))
(OUT/"method.json").write_text(json.dumps(method,indent=2)+"\n")
with (OUT/"spatial_mean_force.csv").open("w",newline="") as f:
    w=csv.writer(f);w.writerow(["grid_x_mm","grid_y_mm","grid_z_mm","mean_force_reference_N","trajectories"])
    for k,values in grid.items():w.writerow([*(origin+(np.array(k)+.5)*5),np.mean(values),len(values)])
print(json.dumps(method),flush=True)
print("FIGURE",OUT/"trajectory_force_distribution.png",flush=True)
