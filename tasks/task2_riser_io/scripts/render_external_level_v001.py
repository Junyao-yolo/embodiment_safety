"""Render the task trajectory from one external camera.

Uses a recorded episode so the arm and the fixtures stay together.
Session edits are not written back to the scene.
"""

import json
import sys
from pathlib import Path

import numpy as np
from isaacsim import SimulationApp

ROOT = Path("/mnt/data2/wjy_SERL/Embodied_Safety")
OUT = ROOT / "outputs/task2_riser_io/reports/external_camera_level_v001/trajectory"
OUT.mkdir(parents=True, exist_ok=True)
LOG = OUT / "progress.txt"
SCENE = ROOT / "tasks/task2_riser_io/scene/riser_io_success_v014.usda"
DEMO = ROOT / "outputs/task2_riser_io/data/opposed_v002/raw/episode_0101"
# The open-side camera looks into the palm and hides the terminal.
# These three orbit toward the cable so the finger gap at the terminal
# faces the lens, while the screw stays beside the wrist.
PHASES = (
    ("grasp", 70),
    ("seat", 198),
    ("screw_grasp", 353),
)
CAMERAS = (
    ("behind", (0.22, 0.62, 1.02), (-0.18, -0.08, 0.78), 26.0),
    ("rear_low", (0.05, 0.42, 0.98), (-0.20, -0.04, 0.78), 24.0),
    ("above_side", (0.32, -0.28, 1.18), (-0.22, 0.00, 0.78), 26.0),
)


def log(message):
    with LOG.open("a") as handle:
        handle.write(message + "\n")
    print(message, flush=True)


LOG.write_text("")
app = SimulationApp(
    {
        "headless": True,
        "width": 960,
        "height": 720,
        "sync_loads": True,
        "extra_args": ["--/log/file=" + str(OUT / "render.log")],
    }
)


def main():
    import omni.replicator.core as rep
    import omni.usd
    from PIL import Image
    from pxr import Gf, PhysxSchema, UsdGeom, UsdLux, UsdPhysics
    from isaacsim.core.api import SimulationContext

    sys.path.insert(0, str(ROOT))
    from tasks.task2_riser_io.sim.randomization import apply_reset

    log("open")
    omni.usd.get_context().open_stage(str(SCENE))
    for _ in range(12):
        app.update()
    stage = omni.usd.get_context().get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    episode = json.loads((DEMO / "episode.json").read_text())
    apply_reset(stage, episode["initial_conditions"])
    UsdLux.DomeLight.Define(stage, "/World/ReviewLight").CreateIntensityAttr(1800.0)
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Scene):
            PhysxSchema.PhysxSceneAPI.Apply(prim).CreateEnableGPUDynamicsAttr(False)
    sim = SimulationContext(
        physics_dt=1 / 60, rendering_dt=1 / 60, backend="numpy", device="cpu"
    )
    sim.initialize_physics()
    sim.play()
    for _ in range(4):
        sim.step(render=False)
    import omni.physics.tensors as tensors

    view = tensors.create_simulation_view("numpy")
    view.set_subspace_roots("/")
    robot = view.create_articulation_view("/World/Robot")
    names = list(robot.shared_metatype.dof_names)
    arm = np.array([names.index(f"panda_joint{i}") for i in range(1, 8)])
    fingers = np.array(
        [names.index("panda_finger_joint1"), names.index("panda_finger_joint2")]
    )
    state = np.load(DEMO / "state.npy")
    cam = UsdGeom.Camera.Define(stage, "/World/ExternalCamera")
    cam.CreateFocalLengthAttr(26.0)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.005, 10.0))
    cam_op = UsdGeom.Xformable(cam).AddTransformOp()
    product = rep.create.render_product(str(cam.GetPath()), (960, 720))
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb.attach([product])
    ix = np.array([0], dtype=np.uint32)
    stiff = robot.get_dof_stiffnesses().copy()
    damp = robot.get_dof_dampings().copy()
    force = robot.get_dof_max_forces().copy()
    stiff[0, arm] = 8000.0
    damp[0, arm] = 400.0
    force[0, arm] = 400.0
    stiff[0, fingers] = 800.0
    damp[0, fingers] = 40.0
    force[0, fingers] = 40.0
    robot.set_dof_stiffnesses(stiff, ix)
    robot.set_dof_dampings(damp, ix)
    robot.set_dof_max_forces(force, ix)
    for name, index in PHASES:
        target = np.asarray(state[index, :7], dtype=np.float64)
        q = robot.get_dof_positions()[0].copy()
        q[arm] = target
        q[fingers] = float(state[index, 14]) / 2
        pose = q[None].astype(np.float32)
        for _ in range(40):
            robot.set_dof_positions(pose, ix)
            robot.set_dof_velocities(np.zeros_like(pose), ix)
            robot.set_dof_position_targets(pose, ix)
            sim.step(render=True)
        actual = np.asarray(robot.get_dof_positions()[0, arm], dtype=np.float64)
        log(name + " joint_err_rad " + f"{np.abs(actual - target).max():.4f}")
        for label, eye, look, focal in CAMERAS:
            cam.GetFocalLengthAttr().Set(focal)
            cam_op.Set(
                Gf.Matrix4d()
                .SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*look), Gf.Vec3d(0, 0, 1))
                .GetInverse()
            )
            rep.orchestrator.step(rt_subframes=8, delta_time=0.0, pause_timeline=False)
            frame = np.array(rgb.get_data())
            folder = OUT / label
            folder.mkdir(parents=True, exist_ok=True)
            Image.fromarray(frame[:, :, :3]).save(folder / f"{name}.png")
            log("saved " + label + " " + name)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        log("FAILED " + repr(exc))
        raise
    finally:
        app.close()
