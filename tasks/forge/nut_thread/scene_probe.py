from isaaclab.app import AppLauncher
app = AppLauncher(headless=True).app
import gymnasium as gym
import isaaclab_tasks
from isaaclab_tasks.utils import parse_env_cfg
task = "Isaac-Forge-NutThread-Direct-v0"
cfg = parse_env_cfg(task, device="cuda:0", num_envs=2)
cfg.seed = 42
env = gym.make(task, cfg=cfg)
obs, _ = env.reset()
print("RESET_OK", {k:v.shape for k,v in obs.items()}, flush=True)
env.close()
app.close()
