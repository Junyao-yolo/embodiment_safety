"""Restore saved preparation joints, then the Cartesian pose and impedance hold."""
import json,time,signal
from pathlib import Path
import numpy as np
import requests,rospy
from scipy.spatial.transform import Rotation,Slerp
from controller_manager_msgs.srv import LoadController,UnloadController,ListControllers,SwitchController,SwitchControllerRequest
from franka_msgs.msg import FrankaState

import argparse
parser=argparse.ArgumentParser()
parser.add_argument("--start",type=Path,required=True)
parser.add_argument("--output",type=Path,required=True)
args=parser.parse_args()
start=json.loads(args.start.read_text())
out=args.output
out.mkdir(parents=True,exist_ok=True)
http=requests.Session();http.trust_env=False
def post(endpoint,data=None):
    response=http.post(start["server_url"]+endpoint,json=data,timeout=5)
    response.raise_for_status()
    return response
def state():return post("getstate").json()
def errors(s):
    q=np.asarray(s["q"])-start["state"]["q"]
    p=np.asarray(s["pose"])
    return dict(joint_error_deg=np.degrees(q).tolist(),max_joint_error_deg=float(np.max(np.abs(np.degrees(q)))),
        position_error_mm=float(np.linalg.norm(p[:3]-start["pose"][:3])*1000),
        orientation_error_deg=float(np.degrees((Rotation.from_quat(p[3:])*Rotation.from_quat(start["pose"][3:]).inv()).magnitude())))
before=state()
assert max(abs(np.asarray(before["q"])-start["state"]["q"]))<.1,"Joint displacement exceeds local return scope"
assert np.linalg.norm(np.asarray(before["pose"][:3])-start["pose"][:3])<.02,"Outside preparation neighborhood"
result=dict(target=start,before=before,before_errors=errors(before))
(out/"before.json").write_text(json.dumps(result,indent=2))
rospy.init_node("kunwei_saved_joint_return",anonymous=True)
ls=rospy.ServiceProxy("/controller_manager/list_controllers",ListControllers)
load=rospy.ServiceProxy("/controller_manager/load_controller",LoadController)
unload=rospy.ServiceProxy("/controller_manager/unload_controller",UnloadController)
switch=rospy.ServiceProxy("/controller_manager/switch_controller",SwitchController)
old_target=rospy.get_param("/target_joint_positions",None)
active=False
def stop(signum,frame):
    raise KeyboardInterrupt("Joint return interrupted")
signal.signal(signal.SIGTERM,stop)
def swap(on,off):
    req=SwitchControllerRequest(start_controllers=[on],stop_controllers=[off],strictness=2,start_asap=False,timeout=5.0)
    if not switch(req).ok:raise RuntimeError("Controller switch failed")
try:
    assert all(c.name!="joint_position_controller" for c in ls().controller)
    rospy.set_param("/target_joint_positions",start["state"]["q"])
    assert load("joint_position_controller").ok
    print("Returning seven joints to saved preparation configuration over 10 seconds",flush=True)
    swap("joint_position_controller","cartesian_impedance_controller");active=True
    begin=time.monotonic()
    while time.monotonic()-begin<12:
        msg=rospy.wait_for_message("/franka_state_controller/franka_states",FrankaState,timeout=2)
        faults=[k for k in msg.current_errors.__slots__ if getattr(msg.current_errors,k)]
        if faults:raise RuntimeError(str(faults))
        if msg.robot_mode in (4,5):raise RuntimeError("Robot stopped during return")
        time.sleep(.1)
    joint_state=state()
    result["after_joint_control"]=joint_state
    result["after_joint_control_errors"]=errors(joint_state)
    print("Joint return",result["after_joint_control_errors"],flush=True)
    assert np.max(np.abs(np.asarray(joint_state["q"])-start["state"]["q"]))<.003
    swap("cartesian_impedance_controller","joint_position_controller");active=False
    current=np.asarray(state()["pose"]);target=np.asarray(start["pose"])
    slerp=Slerp([0,1],Rotation.from_quat([current[3:],target[3:]]))
    for u in np.linspace(0,1,61):
        pose=np.r_[(1-u)*current[:3]+u*target[:3],slerp(u).as_quat()]
        post("pose",{"arr":pose.tolist()});time.sleep(.05)
    time.sleep(4)
    result["after"]=state();result["after_errors"]=errors(result["after"])
    result["completed"]=True
    print("After impedance hold",result["after_errors"],flush=True)
except BaseException as e:
    result["error"]=repr(e);raise
finally:
    if active:
        try:swap("cartesian_impedance_controller","joint_position_controller")
        except Exception as e:result["restore_error"]=repr(e)
    try:unload("joint_position_controller")
    except Exception:pass
    if old_target is not None:rospy.set_param("/target_joint_positions",old_target)
    (out/"result.json").write_text(json.dumps(result,indent=2))
    print("REPORT",out,flush=True)
