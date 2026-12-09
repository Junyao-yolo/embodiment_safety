"""Align the external camera against the demonstration policy view."""
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
HIL = Path("/home/cxl/hil-serl")
for name in ("examples", "serl_robot_infra", "serl_launcher"):
    sys.path.insert(0, str(HIL / name))
os.environ.setdefault("DISPLAY", ":1")
os.environ.setdefault("XAUTHORITY", "/tmp/ns_reward_manual.xauth")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import cv2
import numpy as np
from experiments.ns_reward_insert.config import EnvConfig
from franka_env.camera.rs_capture import RSCapture

def main():
    dataset = ROOT / "kunwei_20261126/prepared"
    manifest = json.loads((dataset / "manifest.json").read_text())
    offset = manifest["episodes"][0]["offset"]
    reference_rgb = np.load(dataset / "side_policy.npy", mmap_mode="r")[offset]
    reference = cv2.cvtColor(reference_rgb, cv2.COLOR_RGB2BGR)
    camera = None
    title = "External camera alignment - reference | live | overlay"
    try:
        camera = RSCapture(name="side_policy", **EnvConfig.REALSENSE_CAMERAS["side_policy"])
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(title, 1152, 430)
        cv2.moveWindow(title, 40, 80)
        count = 0
        print("Left: demonstration. Middle: live. Right: 50% overlay. Esc/Q: close. S: save.", flush=True)
        while True:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("External camera returned no frame")
            cropped = EnvConfig.IMAGE_CROP.get("side_policy", lambda x: x)(frame)
            live = cv2.resize(cv2.resize(cropped, (224, 224)), (128, 128))
            overlay = cv2.addWeighted(reference, .5, live, .5, 0)
            canvas = np.full((430, 1152, 3), 245, dtype=np.uint8)
            for i, (label, view) in enumerate(zip(
                    ["DEMO REFERENCE", "LIVE", "50% OVERLAY"],
                    [reference, live, overlay])):
                x = i * 384
                canvas[40:424, x:x+384] = cv2.resize(view, (384, 384))
                cv2.putText(canvas, label, (x+12, 26), cv2.FONT_HERSHEY_SIMPLEX,
                            .65, (20, 20, 20), 2)
            count += 1
            cv2.putText(canvas, str(count), (1060, 26),
                        cv2.FONT_HERSHEY_SIMPLEX, .5, (20, 20, 20), 1)
            cv2.imshow(title, canvas)
            if count == 1:
                print("PREVIEW_READY side_policy 013222070130", flush=True)
            key = cv2.waitKey(1) & 255
            if key in (27, ord("q")) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("s"):
                output = ROOT / "kunwei_20261126/evaluation/diagnostics"
                cv2.imwrite(str(output / "external_alignment_live.png"), live)
                cv2.imwrite(str(output / "external_alignment_reference.png"), reference)
                print("Saved external_alignment_live.png and external_alignment_reference.png", flush=True)
    finally:
        if camera is not None:
            camera.close()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
