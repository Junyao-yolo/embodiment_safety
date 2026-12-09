"""Decode the paired AV1 features into a memory-mapped policy input cache."""
import sys
import json
from pathlib import Path
import av
import numpy as np

root = Path(__file__).resolve().parents[3]/"outputs/datasets/forge/nut_thread/public100_synthetic_views"
if len(sys.argv) == 2:
    root = Path(sys.argv[1])
manifest = json.loads((root/"selection.json").read_text())
rows = manifest["train"] + manifest["validation"]
for name in ("image", "wrist_image"):
    tmp = root/f"{name}_128.partial.npy"
    array = np.lib.format.open_memmap(tmp,mode="w+",dtype="u1",shape=(len(rows),rows[0]["length"],128,128,3))
    for i,row in enumerate(rows):
        ep=row["episode_index"]
        path=root/f"videos/chunk-{ep//1000:03d}"/name/f"episode_{ep:06d}.mp4"
        with av.open(str(path)) as stream:
            track=stream.streams.video[0]
            assert (track.width,track.height,track.average_rate)==(256,256,15)
            count=0
            for t,frame in enumerate(stream.decode(track)):
                array[i,t]=frame.reformat(128,128,format="rgb24",interpolation="BILINEAR").to_ndarray()
                count+=1
            if count!=row["length"]: raise ValueError(f"Frame count mismatch: {path}")
    array.flush()
    del array
    tmp.replace(root/f"{name}_128.npy")
