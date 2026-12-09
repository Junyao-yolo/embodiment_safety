"""Fix the pilot tare from two return windows and validate on a third."""
import json,sys,time
from pathlib import Path
import numpy as np
import requests
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from force_dp.preparation_check import evaluate,measure_window
from force_dp.force import ForceStream
settings=json.loads((ROOT/"settings.json").read_text())
config=settings["preparation_force_check"]
start=json.loads((ROOT/"start.json").read_text())
directory=Path((ROOT/"latest_return_repeatability.txt").read_text().strip())
test=json.loads((directory/"report.json").read_text())
events=[json.loads(line) for line in (directory/"force.jsonl").read_text().splitlines()]
samples=[e for e in events if e["kind"]=="sample"]
def select(check):
    return [s for s in samples if check["started_mono"]<=s["mono"]<=check["finished_mono"]
            and s["received_mono"]<=check["finished_mono"]]
calibration=[select(c) for c in test["cycles"][:2]]
raw=np.asarray([s["raw"] for window in calibration for s in window],float)
baseline=dict(samples=len(raw),mean_raw=raw.mean(0).tolist(),std_raw=raw.std(0).tolist(),
    acceptable_static_baseline=True,reference_pose=start["pose"],units=["count"]*6,
    recorded_unix=time.time(),scope="fixed preparation offset after return; no gravity compensation",
    source=str(directory/"force.jsonl"),calibration_windows=test["cycles"][:2],
    update_policy="fixed during the entire pilot; no per-episode automatic tare",
    unit_conversion_verified=False)
third=test["cycles"][2]
validation=evaluate(select(third),third["robot_states"],baseline,start,config,third["finished_mono"])
stamp=time.time_ns()
path=ROOT/f"baseline_post_return_{stamp}.json"
path.write_text(json.dumps(baseline,indent=2)+"\n")
out={"baseline":str(path),"held_out_return_check":validation,"activated":False}
if not validation["passed"]:
    (ROOT/"post_return_baseline_validation.json").write_text(json.dumps(out,indent=2))
    raise RuntimeError("Held-out return does not pass")
candidate=dict(settings,force_baseline=str(path))
force=ForceStream.start(ROOT/f"post_return_live_verify_{stamp}.jsonl",candidate)
session=requests.Session();session.trust_env=False
def state():
    r=session.post("http://127.0.0.2:5000/getstate",timeout=5);r.raise_for_status();s=r.json()
    return dict(mono=time.monotonic(),pose=s["pose"],gripper_pos=s["gripper_pos"])
try:
    live=measure_window(force,state,baseline,start,config)
finally:
    force.close()
out["live_check"]=live
if live["passed"]:
    (ROOT/"settings.json").write_text(json.dumps(candidate,indent=2)+"\n")
    out["activated"]=True
(ROOT/"post_return_baseline_validation.json").write_text(json.dumps(out,indent=2)+"\n")
print(json.dumps({"baseline":str(path),"activated":out["activated"],
    "held_out_passed":validation["passed"],"live_passed":live["passed"],"reasons":live["reasons"],
    "live_offset_counts":live.get("mean_offset_counts"),"limits_counts":live.get("mean_offset_limit_counts")},indent=2))
