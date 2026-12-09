"""Produce synthetic wrist and third-person policy observations from live Forge states."""
import argparse
from multiprocessing.connection import Connection
import av
import numpy as np
from render_views import CAMERAS, Views


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--fd",type=int,required=True)
    parser.add_argument("--task-id", default="Isaac-Forge-NutThread-Direct-v0")
    args=parser.parse_args()
    views=Views(args.task_id.split("-")[2])
    joints={}
    with Connection(args.fd) as link:
        while (request:=link.recv()) is not None:
            states, (first, bolts) = request
            batch={}
            for i,(pair,bolt) in enumerate(zip(states,bolts)):
                views.reset(bolt)
                if not first:
                    views.d.qpos[:7]=joints[i]
                for t,state in enumerate(pair):
                    frames,_=views.frame(state,first=first and t==0)
                    for name,rgb in zip(CAMERAS,frames):
                        if name not in batch:
                            batch[name]=np.empty((*states.shape[:2],128,128,3),dtype=np.uint8)
                        frame=av.VideoFrame.from_ndarray(rgb,format="rgb24")
                        batch[name][i,t]=frame.reformat(128,128,format="rgb24",interpolation="BILINEAR").to_ndarray()
                joints[i]=views.d.qpos[:7].copy()
            link.send({name: (frames.shape, frames.tobytes()) for name, frames in batch.items()})


if __name__=="__main__":
    main()
