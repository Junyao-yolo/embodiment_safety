"""Select the original 50 plus 50 new training episodes and 10 independent validation episodes."""
from pathlib import Path
import json
import os
import numpy as np

base = Path(__file__).resolve().parents[3]/"outputs/datasets/forge/nut_thread"
source = base/"public200"
out = base/"public100_synthetic_views"
out.mkdir(exist_ok=True)
selection = json.loads((source/"selection.json").read_text())
rows = selection["train"][:100] + selection["validation"][:10]
assert [r["episode_index"] for r in rows[:50]] == selection["original_50"]
for row in rows:
    i = row["episode_index"]
    name = f"data/chunk-{i//1000:03d}/episode_{i:06d}.parquet"
    p = out/name
    p.parent.mkdir(parents=True,exist_ok=True)
    if not p.exists():
        os.link(source/name,p)
for key in ["state","ft","ft_noisy","actions"]:
    a = np.load(source/f"{key}.npy", mmap_mode="r")
    np.save(out/f"{key}.npy", np.concatenate([a[:100],a[200:210]]))
selection.update(train=rows[:100], validation=rows[100:], views="synthetic end-effector trajectory reconstruction", original_video=False)
(out/"selection.json").write_text(json.dumps(selection,indent=2))
report = json.loads((source/"numeric_features.json").read_text())
report.update(train_episodes=100,validation_episodes=10,train_frames=44900,validation_frames=4490,added_train=50,train_ids=[r["episode_index"] for r in rows[:100]],validation_ids=[r["episode_index"] for r in rows[100:]])
(out/"numeric_features.json").write_text(json.dumps(report,indent=2))
print("100 training episodes, 10 validation episodes")
