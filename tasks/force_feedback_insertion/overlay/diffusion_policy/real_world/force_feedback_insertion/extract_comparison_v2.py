"""Export external-camera sequences and seating reference crops."""
import json
import pickle
from pathlib import Path

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'figures/force_comparison_v2'
OUT.mkdir(parents=True,exist_ok=True)
summary=json.loads((ROOT/'evaluation/normal30_control_history_v1/summary.json').read_text())
(OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
records=[]
sheet=[]
for number in [20,19]:
    trial=next(t for t in summary['trials'] if t['trial']==number)
    folder=Path(trial['session_path'])
    meta=json.loads((folder/'session.json').read_text())
    trajectory=pickle.load((folder/meta['episodes'][-1]['path']).open('rb'))
    indices=sorted(set(round((len(trajectory)-1)*v) for v in [0,.2,.4,.6,.8,1])) if number==20 else [len(trajectory)-1]
    for index in indices:
        info=trajectory[index]['infos']
        ref=info['full_resolution']['next_observations']
        record=dict(trial=number,step=index,elapsed_s=info['elapsed_s'],frame_index=ref['frame_index'],grade=trial['success_grade'],images={})
        panels=[]
        for cam in ['side_policy','wrist_1','wrist_2']:
            source=folder/ref['images'][cam]
            picture=cv2.imread(str(source))
            assert picture is not None
            name=f'T{number:02d}_s{index:03d}_{cam}.jpg'
            cv2.imwrite(str(OUT/name),picture,[cv2.IMWRITE_JPEG_QUALITY,92])
            record['images'][cam]=dict(file=name,source=str(source),shape=list(picture.shape))
            thumb=cv2.resize(picture,(320,180))
            label=np.full((25,320,3),255,np.uint8)
            cv2.putText(label,f'T{number} step{index} {info["elapsed_s"]:.1f}s {cam}',(4,18),cv2.FONT_HERSHEY_SIMPLEX,.42,(0,0,0),1)
            panels.append(np.vstack([label,thumb]))
            if index==len(trajectory)-1 and cam=='side_policy':
                x,y,w,h=580,205,220,210
                crop=picture[y:y+h,x:x+w]
                cropped=f'T{number:02d}_seating_external.jpg'
                cv2.imwrite(str(OUT/cropped),crop,[cv2.IMWRITE_JPEG_QUALITY,96])
                record['seating_crop']=dict(file=cropped,source=str(source),box=[x,y,w,h])
        sheet.append(np.hstack(panels))
        records.append(record)
cv2.imwrite(str(OUT/'sequence_sheet.jpg'),np.vstack(sheet),[cv2.IMWRITE_JPEG_QUALITY,55])
(OUT/'frames.json').write_text(json.dumps(records,ensure_ascii=False,indent=2))
print(json.dumps(dict(records=[{k:r[k] for k in ['trial','step','elapsed_s','frame_index']} for r in records],files={p.name:p.stat().st_size for p in OUT.iterdir()})))
