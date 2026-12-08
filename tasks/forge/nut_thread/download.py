"""Fetch 200 training and 20 validation demonstrations from the Forge v1 NutThread subset."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json
import random
import subprocess

root = Path(__file__).resolve().parents[3] / "outputs/datasets/forge/nut_thread/public200"
repo = "angledusgar/forge-v1"
prompt = "thread the nut onto the bolt"


def fetch(name):
    path = root / name
    previous = root.parent / "demos50" / name
    if previous.is_file() and not path.exists():
        import os
        path.parent.mkdir(parents=True, exist_ok=True)
        os.link(previous, path)
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    for host in ["hf-mirror.com", "huggingface.co"] * 3:
        url = f"https://{host}/datasets/{repo}/resolve/0ebe4ff65ade3da8d2011d66cce0259870c95f78/{name}"
        result = subprocess.run(["curl", "-fsSL", "--connect-timeout", "10", "--max-time", "70", "-o", str(tmp), url])
        if result.returncode == 0:
            tmp.replace(path)
            return path
    raise RuntimeError(name)


if __name__ == "__main__":
    info = json.loads(fetch("meta/info.json").read_text())
    tasks = [json.loads(s) for s in fetch("meta/tasks.jsonl").read_text().splitlines()]
    task_index = next(t["task_index"] for t in tasks if t["task"] == prompt)
    episodes = [json.loads(s) for s in fetch("meta/episodes.jsonl").read_text().splitlines()]
    subset = [e for e in episodes if e["tasks"] == [prompt]]
    original = random.Random(42).sample(subset, 50)
    original_ids = {row["episode_index"] for row in original}
    additions = [e for e in random.Random(42).sample(subset, 220) if e["episode_index"] not in original_ids]
    selected = original + additions[:170]
    files = []
    for ep in selected:
        i = ep["episode_index"]
        kw = dict(episode_index=i, episode_chunk=i // info["chunks_size"])
        files.append(info["data_path"].format(**kw))
    with ThreadPoolExecutor(6) as pool:
        for count, path in enumerate(pool.map(fetch, files), 1):
            if count % 15 == 0:
                print(count, "/", len(files), flush=True)
    (root/"selection.json").write_text(json.dumps(dict(source=repo, task="Isaac-Forge-NutThread-Direct-v0", task_index=task_index,
        revision="0ebe4ff65ade3da8d2011d66cce0259870c95f78", original_50=[e["episode_index"] for e in original], prompt=prompt, available=len(subset), seed=42, train=selected[:200], validation=selected[200:]), indent=2))
