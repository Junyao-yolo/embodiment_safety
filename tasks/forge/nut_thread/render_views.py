"""Re-render approximate third-person and wrist views of recorded NutThread trajectories."""
import argparse
import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import av
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT/"outputs/datasets/forge/nut_thread/public100_synthetic_views"
ASSETS = DATA.parent/"render_assets"
ROBOSUITE = ROOT/"tools/tool_hang_benchmark_v001/deps/robosuite/models/assets"
CAMERAS = ("image", "wrist_image")


def vec(values):
    return " ".join(map(str, values))


def axes(eye, target, up):
    z = np.asarray(eye)-target
    z /= np.linalg.norm(z)
    x = np.cross(up,z)
    x /= np.linalg.norm(x)
    return vec(np.r_[x,np.cross(z,x)])


def make_model():
    arm_path = ROBOSUITE/"robots/panda/robot.xml"
    hand_path = ROBOSUITE/"grippers/panda_gripper.xml"
    root = ET.parse(arm_path).getroot()
    hand = ET.parse(hand_path).getroot()
    for tree, path in ((root,arm_path),(hand,hand_path)):
        for mesh in tree.findall("asset/mesh"):
            mesh.set("file",str(path.parent/mesh.get("file")))
    ET.SubElement(root,"compiler", angle="radian")
    visual = ET.SubElement(root,"visual")
    ET.SubElement(visual,"map",znear="0.001",zfar="5")
    ET.SubElement(visual,"quality",offsamples="2",shadowsize="1024")
    assets = root.find("asset")
    assets.extend(hand.findall("asset/mesh"))
    gripper = hand.find("worldbody/body")
    root.find(".//body[@name='right_hand']").append(gripper)
    world = root.find("worldbody")
    ET.SubElement(world,"light",pos="0.45 -0.35 1.3",dir="0.05 0.2 -1",directional="true",diffuse="0.82 0.8 0.76",ambient="0.25 0.25 0.25")
    ET.SubElement(world,"geom",name="table",type="box",pos="0.3 0 -0.039",size="0.8 0.65 0.035",rgba="0.16 0.17 0.18 1",group="1")
    for part,color in (("nut","0.88 0.67 0.06 1"),("bolt","0.76 0.80 0.82 1")):
        ET.SubElement(assets,"mesh",name=part,file=str(ASSETS/f"factory_{part}_m16.obj"))
        body=ET.SubElement(world,"body",name=part,mocap="true")
        ET.SubElement(body,"geom",type="mesh",mesh=part,rgba=color,group="1")
    eye = [0.93,-0.29,0.35]
    ET.SubElement(world,"camera",name="image",pos=vec(eye),xyaxes=axes(eye,np.array([0.56,0,0.14]),[0,0,1]),fovy="42")
    eye = [0,0.075,0.046]
    ET.SubElement(gripper,"camera",name="wrist_image",pos=vec(eye),xyaxes=axes(eye,np.array([0,0,0.103]),[1,0,0]),fovy="64")
    for parent in root.iter():
        for site in list(parent.findall("site")):
            if site.get("name") == "grip_site":
                site.set("rgba","0 0 0 0")
                site.set("size","0.00001")
            else:
                parent.remove(site)
        for g in list(parent.findall("geom")):
            if g.get("group") == "0":
                parent.remove(g)
    world.find("light").set("castshadow","false")
    ET.SubElement(world,"light",pos="0.7 0.5 0.8",dir="-0.15 -0.5 -0.8",directional="true",castshadow="false",diffuse="0.48 0.5 0.53")
    return mj.MjModel.from_xml_string(ET.tostring(root,encoding="unicode"))


class Views:
    def __init__(self):
        self.m = make_model()
        self.d = mj.MjData(self.m)
        self.tip = self.m.site("grip_site").id
        self.render = mj.Renderer(self.m,height=256,width=256)
        self.opt = mj.MjvOption()
        self.opt.geomgroup[0] = 0
        self.opt.sitegroup[:] = 0

    def reset(self, bolt):
        self.d.qpos[:7] = [0,-0.1965,0,-1.976,0,1.78,0.785]
        self.d.mocap_pos[self.m.body("bolt").mocapid[0]] = bolt
        self.d.mocap_quat[self.m.body("bolt").mocapid[0]] = [0.5,0,0,0.8660254]

    def frame(self, state, first):
        pos = state[:3].astype(float)
        rot = Rotation.from_rotvec(state[3:6].astype(float))
        self.d.qpos[7:9] = state[6:8] * [1,-1]
        for _ in range(100 if first else 8):
            mj.mj_kinematics(self.m,self.d)
            mj.mj_comPos(self.m,self.d)
            actual = Rotation.from_matrix(self.d.site_xmat[self.tip].reshape(3,3))
            err = np.r_[pos-self.d.site_xpos[self.tip], (rot*actual.inv()).as_rotvec()]
            if np.linalg.norm(err[:3])<0.00006 and np.linalg.norm(err[3:])<0.001: break
            jp = np.zeros((3,self.m.nv)); jr=np.zeros_like(jp)
            mj.mj_jacSite(self.m,self.d,jp,jr,self.tip)
            jac = np.vstack([jp[:,:7],jr[:,:7]])
            step = jac.T@np.linalg.solve(jac@jac.T+np.eye(6)*0.0003,err)
            self.d.qpos[:7] += np.clip(step,-0.15,0.15)
            self.d.qpos[:7] = np.clip(self.d.qpos[:7],self.m.jnt_range[:7,0],self.m.jnt_range[:7,1])
        obj = rot*Rotation.from_euler("y",180,degrees=True)*Rotation.from_euler("z",90,degrees=True)
        n = self.m.body("nut").mocapid[0]
        self.d.mocap_pos[n] = pos-obj.apply([0,0,0.01])
        self.d.mocap_quat[n] = np.roll(obj.as_quat(),1)
        mj.mj_forward(self.m,self.d)
        xyz_error = float(np.linalg.norm(pos-self.d.site_xpos[self.tip]))
        images = []
        for camera in CAMERAS:
            self.render.update_scene(self.d,camera=camera,scene_option=self.opt)
            images.append(self.render.render().copy())
        return images, xyz_error


class Movie:
    def __init__(self,path,width,pair=False):
        path.parent.mkdir(parents=True,exist_ok=True)
        self.file = av.open(str(path),"w")
        self.stream = self.file.add_stream("libx264" if pair else "libsvtav1",rate=15)
        self.stream.width, self.stream.height, self.stream.pix_fmt = width,256,"yuv420p"
        self.stream.options = {"preset":"fast","crf":"19"} if pair else {"preset":"10","crf":"23","svtav1-params":"lp=2"}
    def write(self,rgb):
        frame=av.VideoFrame.from_ndarray(rgb,format="rgb24")
        for packet in self.stream.encode(frame): self.file.mux(packet)
    def close(self):
        for packet in self.stream.encode(): self.file.mux(packet)
        self.file.close()


def episode(views, i, pair=False):
    manifest = json.loads((DATA/"selection.json").read_text())
    ep = (manifest["train"]+manifest["validation"])[i]["episode_index"]
    state = np.load(DATA/"state.npy",mmap_mode="r")[i]
    # Fit the stationary fixture in this recorded successful episode. At evaluation
    # its transform comes from the simulator's scene, before a policy acts.
    bolt = np.median(state[-15:,:3],axis=0)-[0,0,0.032]
    views.reset(bolt)
    stem=f"episode_{ep:06d}"
    paths=[DATA/f"videos/chunk-{ep//1000:03d}"/k/(stem+".mp4") for k in CAMERAS]
    movies=[Movie(path,256) for path in paths]
    if pair: movies.append(Movie(DATA/"preview"/(stem+"_synthetic_pair.mp4"),512,True))
    errors=[]
    for t,s in enumerate(state):
        rgb,error=views.frame(s,first=t==0)
        for movie,frame in zip(movies[:2],rgb): movie.write(frame)
        if pair: movies[2].write(np.concatenate(rgb,axis=1))
        errors.append(error)
    for movie in movies: movie.close()
    dest=DATA/"render_metadata"; dest.mkdir(exist_ok=True)
    (dest/(stem+".json")).write_text(json.dumps(dict(source_episode=ep,synthetic_views=True,frames=len(state),fps=15,
        bolt_position_estimated_from_terminal_success=bolt.tolist(),max_tip_position_error_m=max(errors),
        mean_tip_position_error_m=np.mean(errors),renderer="MuJoCo",nut_bolt_mesh_source="Isaac Lab Factory M16"),indent=2))
    print(ep, len(state), "max IK error (m)",max(errors),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--start",type=int,default=0)
    p.add_argument("--stop",type=int,default=1)
    p.add_argument("--preview",action="store_true")
    a=p.parse_args()
    v=Views()
    for i in range(a.start,a.stop): episode(v,i,pair=a.preview and i==a.start)
