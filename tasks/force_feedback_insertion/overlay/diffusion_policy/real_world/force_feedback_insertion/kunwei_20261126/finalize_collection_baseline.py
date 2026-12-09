"""Establish one fixed collection baseline and verify it without robot motion."""
import json,sys,time
from pathlib import Path
import numpy as np
import requests
from scipy.spatial.transform import Rotation
RUN=Path(__file__).resolve().parent
TASK=RUN.parent
sys.path.insert(0,str(TASK))
from kunwei_session import analyze
from force_dp.force import ForceStream
from force_dp.preparation_check import measure_window
settings=json.loads((RUN/"settings.json").read_text())
start=json.loads((RUN/"start.json").read_text())
config=settings["preparation_force_check"]
repeat=Path((RUN/"latest_baseline_repeatability.txt").read_text().strip())
windows=json.loads((repeat/"windows.json").read_text())
stats=[]
all_raw=[]
for window in windows:
    path=Path(window["force_log"])
    stat=analyze(path)
    if not stat["acceptable_static_baseline"]:
        raise RuntimeError("A calibration window did not pass static signal checks")
    stats.append(stat)
    events=[json.loads(line) for line in path.read_text().splitlines()]
    all_raw.extend(r["raw"] for r in events if r["kind"]=="sample")
    for state in [window["before"]["state"],window["after"]["state"]]:
        p=np.asarray(state["pose"])
        if np.linalg.norm(p[:3]-np.asarray(start["pose"][:3]))*1000 > config["position_error_limit_mm"]:
            raise RuntimeError("Calibration position differs from preparation pose")
        angle=(Rotation.from_quat(p[3:])*Rotation.from_quat(start["pose"][3:]).inv()).magnitude()
        if np.degrees(angle)>config["orientation_error_limit_deg"]:
            raise RuntimeError("Calibration orientation differs from preparation pose")
        if abs(state["gripper_pos"]-start["state"]["gripper_pos"])*1000>config["gripper_width_error_limit_mm"]:
            raise RuntimeError("Calibration gripper state differs from preparation state")
raw=np.asarray(all_raw,float)
mean,std=raw.mean(0),raw.std(0)
means=np.asarray([r["mean_raw"] for r in stats])
limit=config["mean_sigma_multiplier"]*std
if np.any(np.abs(means-mean)>limit):
    raise RuntimeError("Static windows do not repeat within the preliminary limits")
old_path=Path(settings["force_baseline"])
old=json.loads(old_path.read_text())
stamp=time.time_ns()
candidate=RUN/f"baseline_collection_{stamp}.json"
baseline=dict(samples=len(raw),units=["count"]*6,mean_raw=mean.tolist(),std_raw=std.tolist(),
    acceptable_static_baseline=True,reference_pose=start["pose"],reference_gripper_width_m=start["state"]["gripper_pos"],
    recorded_unix=time.time(),measurement_windows=stats,window_mean_peak_to_peak_counts=np.ptp(means,axis=0).tolist(),
    baseline_update_policy="fixed throughout collection; no automatic per-episode tare",
    prior_preparation_baseline=str(old_path),difference_from_prior_counts=(mean-np.asarray(old["mean_raw"])).tolist(),
    unit_conversion_verified=False,scope="fixed-pose static offset; no full-pose gravity compensation")
candidate.write_text(json.dumps(baseline,indent=2)+"\n")
candidate_settings=dict(settings,force_baseline=str(candidate))
force=ForceStream.start(RUN/f"collection_baseline_verify_{stamp}.jsonl",candidate_settings)
session=requests.Session();session.trust_env=False
def read_robot():
    r=session.post("http://127.0.0.2:5000/getstate",timeout=5);r.raise_for_status()
    s=r.json()
    return dict(mono=time.monotonic(),pose=s["pose"],gripper_pos=s["gripper_pos"])
try:
    report=measure_window(force,read_robot,baseline,start,config)
finally:
    force.close()
report.update(candidate_baseline=str(candidate),prior_baseline=str(old_path),
    repeatability_directory=str(repeat),baseline_window_mean_peak_to_peak_counts=np.ptp(means,axis=0).tolist())
(RUN/"collection_baseline_validation.json").write_text(json.dumps(report,indent=2)+"\n")
if report["passed"]:
    (RUN/"settings.json").write_text(json.dumps(candidate_settings,indent=2)+"\n")
    report["activated"]=True
else:
    report["activated"]=False
(RUN/"collection_baseline_validation.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps({k:v for k,v in report.items() if k!="robot_states"},indent=2))
