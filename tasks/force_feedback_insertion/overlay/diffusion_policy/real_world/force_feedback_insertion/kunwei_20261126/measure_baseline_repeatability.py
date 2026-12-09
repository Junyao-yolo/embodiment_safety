"""Compare three read-only static windows across EtherCAT recorder restarts."""
import json,time,subprocess,sys
from pathlib import Path
import requests
ROOT=Path(__file__).resolve().parent
session=requests.Session();session.trust_env=False
def state():
    r=session.post("http://127.0.0.2:5000/getstate",timeout=5);r.raise_for_status()
    return {"unix":time.time(),"state":r.json()}
out=ROOT/("baseline_repeatability_"+str(time.time_ns()))
out.mkdir()
records=[]
for i in range(3):
    before=state()
    raw=out/f"window_{i+1}.jsonl"
    subprocess.run([sys.executable,str(ROOT.parent/"record_kunwei.py"),"--output",str(raw),"--seconds","10","--raw-unit","counts"],check=True)
    record={"index":i+1,"before":before,"after":state(),"force_log":str(raw)}
    records.append(record)
    (out/"windows.json").write_text(json.dumps(records,indent=2))
    print("Finished static window",i+1,flush=True)
(ROOT/"latest_baseline_repeatability.txt").write_text(str(out)+"\n")
print(out,flush=True)
