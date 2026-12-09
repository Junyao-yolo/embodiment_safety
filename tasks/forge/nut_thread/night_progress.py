"""Append a server-side progress sample to the NutThread overnight log."""
from datetime import datetime
import json
from pathlib import Path
import time

base=Path(__file__).resolve().parents[3]/"outputs/runs/forge/nut_thread"
state=json.loads((base/"overnight_status.json").read_text())
record={"time":datetime.now().astimezone().isoformat(timespec="seconds"),
        "scheduler_alive":Path(f"/proc/{state['pid']}").exists(),
        "jobs":state["jobs"],"errors":state["errors"],"tests":{}}
for run in [*sorted((base/"diffusion_policy").glob("*100_seed42*")),base/"ppo_expert_epoch300"]:
    p=run/"test/rollouts/summary.json"
    if p.is_file():
        for _ in range(3):
            try:
                s=json.loads(p.read_text())
                break
            except json.JSONDecodeError:
                time.sleep(1)
        else:
            record["tests"][run.name]={"summary":"cannot read"}; continue
        record["tests"][run.name]={"completed":s["completed"],"successes":s["successes"],
                                 "last_batch":datetime.fromtimestamp(p.stat().st_mtime).astimezone().isoformat(timespec="seconds")}
print(json.dumps(record,ensure_ascii=False))
