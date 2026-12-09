"""Export traceable camera frames from completed insertion trials."""
import argparse
import json
import pickle
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument('--trials',type=int,nargs='+',default=[23,10,20,19])
p.add_argument('--subdir',default='')
args=p.parse_args()
OUT = ROOT/'figures/force_comparison'/args.subdir
OUT.mkdir(parents=True, exist_ok=True)
summary = json.loads((ROOT/'evaluation/normal30_control_history_v1/summary.json').read_text())
(OUT/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
selected = args.trials
records, sheet_rows = [], []
for number in selected:
    trial = next(t for t in summary['trials'] if t['trial'] == number)
    folder = Path(trial['session_path'])
    meta = json.loads((folder/'session.json').read_text())
    with (folder/meta['episodes'][-1]['path']).open('rb') as f:
        trajectory = pickle.load(f)
    info = trajectory[-1]['infos']
    refs = info['full_resolution']['next_observations']
    panels = []
    record = dict(trial=number, session_id=trial['session_id'], stage=trial['operator_stage'],
                  grade=trial['success_grade'], frame_index=refs['frame_index'],
                  elapsed_s=info['elapsed_s'], images={})
    for camera in ['wrist_1','wrist_2','side_policy']:
        source = folder/refs['images'][camera]
        picture = cv2.imread(str(source))
        if picture is None:
            raise RuntimeError(str(source))
        dest=OUT/f'trial_{number:02d}_{camera}.jpg'
        cv2.imwrite(str(dest),cv2.resize(picture,(640,360)),[cv2.IMWRITE_JPEG_QUALITY,82])
        record['images'][camera] = dict(file=dest.name, source=str(source))
        thumb=cv2.resize(picture,(320,180))
        label=np.full((28,320,3),255,np.uint8)
        cv2.putText(label,f'T{number:02d} / {camera}',(6,20),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,0),1)
        panels.append(np.vstack([label,thumb]))
    sheet_rows.append(np.hstack(panels))
    records.append(record)
cv2.imwrite(str(OUT/'contact_sheet.jpg'),np.vstack(sheet_rows),[cv2.IMWRITE_JPEG_QUALITY,55])
(OUT/'frames.json').write_text(json.dumps(records,ensure_ascii=False,indent=2))
print(json.dumps(dict(output=str(OUT),trials=selected,files={p.name:p.stat().st_size for p in OUT.iterdir()})))
