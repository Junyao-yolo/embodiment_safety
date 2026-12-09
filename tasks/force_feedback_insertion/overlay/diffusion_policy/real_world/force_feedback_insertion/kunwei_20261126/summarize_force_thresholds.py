"""Summarize recorded preparation checks against their original and final thresholds."""
from pathlib import Path
import json,csv,collections,datetime
import numpy as np

run=Path(__file__).resolve().parent
settings=json.loads((run/"settings.json").read_text())
axes=["Fx","Fy","Fz","Mx","My","Mz"];factor=.000980665
limits=np.asarray(settings["preparation_force_check"]["mean_offset_limit_counts"],float)
rows=[]
for p in (run/"data").glob("*/sessions/*/preparation_checks/check_*.json"):
    if not p.stem.split("_")[-1].isdigit():continue
    x=json.loads(p.read_text())
    if "mean_offset_counts" not in x:continue
    delta=np.asarray(x["mean_offset_counts"])
    rows.append(dict(path=str(p.relative_to(run)),unix=x["unix"],
        local_time=datetime.datetime.fromtimestamp(x["unix"],datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
        passed=x["passed"],reasons=x["reasons"],mean_offset_counts=delta.tolist(),
        original_limits_counts=x["mean_offset_limit_counts"],
        final_exceeded_axes=np.asarray(axes)[np.abs(delta)>limits].tolist(),
        final_excess_display=((np.abs(delta)-limits)*factor).tolist(),
        position_error_mm=x.get("maximum_position_error_mm"),orientation_error_deg=x.get("maximum_orientation_error_deg")))
rows.sort(key=lambda x:x["unix"])
delta=np.asarray([r["mean_offset_counts"] for r in rows]);original=np.asarray([r["original_limits_counts"] for r in rows])
reason_counts=collections.Counter(reason for r in rows for reason in r["reasons"])
summary=dict(scope="All original preparation check windows, including repeated checks; reassessed copies excluded.",
    conversion_factor=factor,conversion_verified=False,check_count=len(rows),
    originally_passed=sum(r["passed"] for r in rows),
    originally_force_offset_failed=sum(any(s.startswith("force_mean_offset:") for s in r["reasons"]) for r in rows),
    final_force_offset_failed=sum(bool(r["final_exceeded_axes"]) for r in rows),
    reason_counts=dict(reason_counts),axis_statistics=[])
for i,axis in enumerate(axes):
    mx=int(np.argmax(np.abs(delta[:,i])))
    summary["axis_statistics"].append(dict(axis=axis,unit="N" if i<3 else "N*m",
        signed_mean_display=float(delta[:,i].mean()*factor),
        mean_absolute_display=float(np.abs(delta[:,i]).mean()*factor),
        maximum_absolute_display=float(np.abs(delta[:,i]).max()*factor),
        final_limit_display=float(limits[i]*factor),
        max_minus_final_limit_display=float((np.abs(delta[:,i]).max()-limits[i])*factor),
        original_exceeded_count=int((np.abs(delta[:,i])>original[:,i]).sum()),
        final_exceeded_count=int((np.abs(delta[:,i])>limits[i]).sum()),
        maximum_check=rows[mx]["path"],
        maximum_time=rows[mx]["local_time"]))
summary["orientation_failure_count"]=sum("preparation_orientation_error" in r["reasons"] for r in rows)
summary["maximum_orientation_deg"]=max(r["orientation_error_deg"] for r in rows)
summary["position_failure_count"]=sum("preparation_position_error" in r["reasons"] for r in rows)
summary["maximum_position_error_mm"]=max(r["position_error_mm"] for r in rows)
summary["failed_final_windows"]=[r for r in rows if r["final_exceeded_axes"]]
out=run/"force_threshold_audit"
out.mkdir(exist_ok=True)
(out/"summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False)+"\n")
with (out/"checks.csv").open("w",newline="") as f:
    fields=["local_time","path","passed","reasons","final_exceeded_axes"]+[a+"_offset_count" for a in axes]+[a+"_offset_display" for a in axes]+[a+"_abs_minus_final_limit_display" for a in axes]
    w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
    for r in rows:
        row={k:r[k] for k in fields[:5]}
        row["reasons"]=";".join(row["reasons"]);row["final_exceeded_axes"]=",".join(row["final_exceeded_axes"])
        for i,a in enumerate(axes):
            row[a+"_offset_count"]=r["mean_offset_counts"][i]
            row[a+"_offset_display"]=r["mean_offset_counts"][i]*factor
            row[a+"_abs_minus_final_limit_display"]=r["final_excess_display"][i]
        w.writerow(row)
print(json.dumps({k:v for k,v in summary.items() if k!="failed_final_windows"},indent=2,ensure_ascii=False))
print("FAILED_FINAL",json.dumps([dict(time=r["local_time"],axes=r["final_exceeded_axes"],excess=r["final_excess_display"]) for r in summary["failed_final_windows"]],ensure_ascii=False))
