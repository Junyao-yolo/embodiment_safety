import json,time
from pathlib import Path
import rospy
from franka_msgs.msg import FrankaState
rospy.init_node("kunwei_load_snapshot", anonymous=True, disable_signals=True)
msg=rospy.wait_for_message("/franka_state_controller/franka_states",FrankaState,timeout=8)
fields=["m_ee","m_load","m_total","F_x_Cee","F_x_Cload","F_x_Ctotal","I_ee","I_load","I_total","F_T_EE","EE_T_K","O_T_EE","robot_mode"]
data={"recorded_unix":time.time(),"source":"/franka_state_controller/franka_states"}
for field in fields:
    value=getattr(msg,field)
    data[field]=list(value) if isinstance(value,(list,tuple)) else value
p=Path("/mnt/data2/wjy_SERL/Embodied_Safety/third_party/diffusion_policy/diffusion_policy/real_world/force_feedback_insertion/kunwei_20261126/load_snapshot.json")
p.write_text(json.dumps(data,indent=2)+"\n")
print(json.dumps(data))
