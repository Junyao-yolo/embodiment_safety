"""Three low-speed preparation return checks with one continuous force recorder."""
import json,sys,time,math
from pathlib import Path
import numpy as np
import requests
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from force_dp.force import ForceStream
from force_dp.preparation_check import measure_window
settings=json.loads((ROOT/"settings.json").read_text())
reference=json.loads(Path(settings["force_baseline"]).read_text())
start=json.loads((ROOT/"start.json").read_text())
config=settings["preparation_force_check"]
out=ROOT/("return_repeatability_"+str(time.time_ns()))
out.mkdir()
session=requests.Session();session.trust_env=False
def post(endpoint,data=None):
    r=session.post("http://127.0.0.2:5000/"+endpoint,json=data,timeout=3);r.raise_for_status()
    return r
def state():
    s=post("getstate").json()
    return dict(mono=time.monotonic(),pose=s["pose"],gripper_pos=s["gripper_pos"])
initial=state()
pose=np.asarray(initial["pose"])
if np.linalg.norm(pose[:3]-np.asarray(start["pose"][:3])) > .005:
    raise RuntimeError("Robot is not at the preparation pose")
base=np.r_[start["pose"][:3],pose[3:]]
raised=base.copy();raised[2]+=.02
record=dict(started_unix=time.time(),initial_state=initial,commanded_return_pose=base.tolist(),
    commanded_raised_pose=raised.tolist(),fixed_baseline=settings["force_baseline"],
    speed_limit_m_s=.01,cycles=[],robot_commands=[])
force=ForceStream.start(out/"force.jsonl",settings)
def save():
    (out/"report.json").write_text(json.dumps(record,indent=2)+"\n")
def move(goal):
    begin=np.asarray(state()["pose"])
    length=np.linalg.norm(goal[:3]-begin[:3])
    n=math.ceil(max(2.,1.5*length/.01)*10)
    previous=begin.copy()
    deadline=time.monotonic()
    for i in range(1,n+1):
        actual=state()
        if np.linalg.norm(np.asarray(actual["pose"][:3])-previous[:3])>.03:
            raise RuntimeError("Motion tracking error exceeds 30 mm")
        force.snapshot()
        u=i/n;b=u*u*(3-2*u)
        command=np.r_[begin[:3]+b*(goal[:3]-begin[:3]),pose[3:]]
        post("pose",{"arr":command.tolist()})
        record["robot_commands"].append(dict(mono=time.monotonic(),target_pose=command.tolist(),actual=actual))
        previous=command
        deadline+=.1
        time.sleep(max(0,deadline-time.monotonic()))
try:
    record["initial_check"]=measure_window(force,state,reference,start,config)
    save()
    print(json.dumps({"initial_check_passed":record["initial_check"]["passed"],
        "initial_reasons":record["initial_check"]["reasons"]}),flush=True)
    for i in range(3):
        print(f"Return cycle {i+1}: +20 mm then preparation XYZ",flush=True)
        move(raised)
        move(base)
        time.sleep(2)
        check=measure_window(force,state,reference,start,config)
        check["difference_from_initial_window_counts"]=(np.asarray(check["mean_raw"])-
            np.asarray(record["initial_check"]["mean_raw"])).tolist()
        record["cycles"].append(check)
        save()
        print(json.dumps({"cycle":i+1,"passed":check["passed"],"reasons":check["reasons"],
            "offset_from_fixed_baseline_counts":check["mean_offset_counts"],
            "difference_from_initial_window_counts":check["difference_from_initial_window_counts"],
            "position_error_mm":check["maximum_position_error_mm"],
            "orientation_error_deg":check["maximum_orientation_error_deg"]}),flush=True)
    record["status"]="completed"
except BaseException as exc:
    record.update(status="interrupted",error=str(exc))
    post("stopimp")
    raise
finally:
    record["finished_unix"]=time.time()
    save()
    force.close()
    (ROOT/"latest_return_repeatability.txt").write_text(str(out)+"\n")
print(out,flush=True)
