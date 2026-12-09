"""Render both policy views for the selected public demonstrations."""
import json
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/"tasks/forge/nut_thread"))
from render_views import Views, episode

def render_batch(args):
    directory, task, batch = args
    views = Views(task)
    for i, ep in batch:
        if not (directory/"render_metadata"/f"episode_{ep:06d}.json").exists():
            episode(views, i, pair=(i==0), directory=directory)

if __name__ == "__main__":
    directory = ROOT/"outputs/datasets/forge"/sys.argv[1]/"public100"
    manifest = json.loads((directory/"selection.json").read_text())
    rows = manifest["train"] + manifest["validation"]
    assert len(rows) == 110
    indexes = [(i,r["episode_index"]) for i,r in enumerate(rows)]
    task = manifest["task"].split("-")[2]
    with ProcessPoolExecutor(2, mp_context=get_context("spawn")) as pool:
        list(pool.map(render_batch, [(directory,task,indexes[k::2]) for k in range(2)]))
