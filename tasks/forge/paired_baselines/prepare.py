"""Download the selected public FORGE trajectories and pack the numeric features."""
import argparse
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tasks/forge/nut_thread"))
import download

TASKS = {"peg_insert": (0, "PegInsert"), "gear_mesh": (1, "GearMesh")}
REVISION = "0ebe4ff65ade3da8d2011d66cce0259870c95f78"

def main(task):
    index, name = TASKS[task]
    root = ROOT / "outputs/datasets/forge" / task / "public100"
    root.mkdir(parents=True, exist_ok=True)
    download.root = root
    meta = ROOT / "outputs/datasets/forge/nut_thread/public200/meta"
    info = json.loads((meta / "info.json").read_text())
    prompts = [json.loads(line) for line in (meta / "tasks.jsonl").read_text().splitlines()]
    prompt = next(row["task"] for row in prompts if row["task_index"] == index)
    episodes = [json.loads(line) for line in (meta / "episodes.jsonl").read_text().splitlines()]
    eligible = [row for row in episodes if row["tasks"] == [prompt]]
    rows = random.Random(42).sample(eligible, 110)
    task_id = f"Isaac-Forge-{name}-Direct-v0"
    manifest = dict(source=download.repo, revision=REVISION, task=task_id, task_index=index,
                    prompt=prompt, available=len(eligible), seed=42, train=rows[:100], validation=rows[100:])
    (root / "selection.json").write_text(json.dumps(manifest, indent=2))
    ids = [row["episode_index"] for row in rows]
    paths = [info["data_path"].format(episode_index=i, episode_chunk=i//info["chunks_size"]) for i in ids]
    features = {k:v for k,v in info["features"].items() if v["dtype"] != "video"}
    packed = {k:[] for k in ("state", "ft", "ft_noisy", "actions")}
    with ThreadPoolExecutor(6) as pool:
        for row, path in zip(rows, pool.map(download.fetch, paths)):
            table = pq.read_table(path)
            size, i = row["length"], row["episode_index"]
            assert table.num_rows == size and set(table.column_names) == set(features)
            assert np.all(table["episode_index"].to_numpy() == i) and np.all(table["task_index"].to_numpy() == index)
            np.testing.assert_array_equal(table["frame_index"].to_numpy(), np.arange(size))
            np.testing.assert_allclose(table["timestamp"].to_numpy(), np.arange(size)/info["fps"], rtol=0, atol=2e-6)
            for key in table.column_names:
                col = table[key].combine_chunks()
                assert col.null_count == 0
                if key in packed:
                    dim = features[key]["shape"][0]
                    assert col.type == pa.list_(pa.float32(), dim) and col.values.null_count == 0
                    a = col.values.to_numpy().reshape(size, dim)
                    assert np.isfinite(a).all()
                    packed[key].append(a)
                else:
                    assert col.type == pa.from_numpy_dtype(features[key]["dtype"])
    for key, arrays in packed.items():
        np.save(root / (key+".npy"), np.stack(arrays))
    report = dict(task=task_id, revision=REVISION, task_index=index, fps=info["fps"], features=features,
                  train_episodes=100, validation_episodes=10, train_ids=ids[:100], validation_ids=ids[100:],
                  train_frames=sum(r["length"] for r in rows[:100]), validation_frames=sum(r["length"] for r in rows[100:]))
    (root / "numeric_features.json").write_text(json.dumps(report, indent=2))
    print(task, report["train_frames"], report["validation_frames"], flush=True)

if __name__ == "__main__":
    main(sys.argv[1])
