"""Summarize the completed five-trial development batch against its demonstrations."""
import json
from pathlib import Path
import pickle

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'analysis/normal5_initial'
OUT.mkdir(parents=True, exist_ok=True)
prepared = ROOT/'prepared/pilot20'
manifest = json.loads((prepared/'manifest.json').read_text())
actions = np.load(prepared/'action.npy', mmap_mode='r')
training_ids = np.concatenate([np.arange(r['offset'], r['offset']+r['rows'])
                               for r in manifest['episodes'] if r['split'] == 'train'])
train_actions = actions[training_ids]
ready = np.array(json.loads((ROOT/'starts/ready01.json').read_text())['pose'])
cameras = manifest['cameras']
first = manifest['episodes'][0]['offset']
panels = [('demo_start', {key: np.load(prepared/(key+'.npy'), mmap_mode='r')[first] for key in cameras})]
rows = []
curves = []
for trial in sorted((ROOT/'evaluation/normal5').glob('trial_*')):
    sessions = sorted(trial.glob('sessions/*/session.json'))
    for path in sessions:
        meta = json.loads(path.read_text())
        if meta['status'] != 'completed':
            continue
        episode = meta['episodes'][-1]
        with (path.parent/episode['path']).open('rb') as stream:
            trajectory = pickle.load(stream)
        infos = [step['infos'] for step in trajectory]
        times = np.array([i['decision_mono'] for i in infos])
        poses = np.array([i['policy_observation']['state']['tcp_pose'] for i in infos])
        widths = np.array([np.asarray(i['policy_observation']['state']['gripper_pose']).item() for i in infos])
        actual = np.array([i['base_action'] for i in infos])
        predicted = np.array([i['predicted_action'] for i in infos])
        forces = np.array([i['force_history']['values'][-1] for i in infos])
        conditioning = np.array([i['conditioning_mono'] for i in infos])
        chunk_times = conditioning[np.r_[True, np.diff(conditioning) != 0]]
        gripper_events = [dict(step=n, time_s=float(times[n]-times[0]), command=float(actual[n, 6]),
                              width_mm=float(widths[n]*1000), xyz_m=poses[n,:3].tolist())
                          for n in range(len(infos)) if actual[n,6] != 0]
        row = dict(trial=trial.name, steps=len(infos), duration_s=float(times[-1]-times[0]),
                   termination_reason=infos[-1].get('termination_reason'),
                   start_error_mm=float(np.linalg.norm(poses[0,:3]-ready[:3])*1000),
                   xyz_min_m=poses[:,:3].min(axis=0).tolist(), xyz_max_m=poses[:,:3].max(axis=0).tolist(),
                   predicted_gripper_range=[float(predicted[:,6].min()), float(predicted[:,6].max())],
                   predicted_close_steps=int((predicted[:,6] <= -.5).sum()),
                   predicted_open_steps=int((predicted[:,6] >= .5).sum()),
                   gripper_width_range_mm=[float(widths.min()*1000), float(widths.max()*1000)],
                   gripper_commands=gripper_events,
                   action_interval_median_s=float(np.median(np.diff(times))),
                   policy_observation_interval_median_s=float(np.median(np.diff(chunk_times))),
                   inference_median_s=float(np.median([i['inference_s'] for i in infos])),
                   force_peak_norm_N=float(np.linalg.norm(forces[:,:3],axis=1).max()),
                   torque_peak_norm_Nm=float(np.linalg.norm(forces[:,3:],axis=1).max()))
        rows.append(row)
        panels.append((trial.name+'_start', infos[0]['policy_observation']['images']))
        panels.append((trial.name+'_end', infos[-1]['policy_observation']['images']))
        curves.append((trial.name,times-times[0],poses[:,:3],widths,actual,forces))
report = dict(successes=0, trials=len(rows),
    demonstration_step_interval_median_s=manifest['decision_period_median_s'],
    training_gripper_counts={str(v):int((train_actions[:,6]==v).sum()) for v in (-1.,0.,1.)},
    training_xyz_min_m=np.load(prepared/'state.npy',mmap_mode='r')[training_ids,:3].min(axis=0).tolist(),
    training_xyz_max_m=np.load(prepared/'state.npy',mmap_mode='r')[training_ids,:3].max(axis=0).tolist(),
    results=rows)
(OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
fig, axes = plt.subplots(len(panels),3,figsize=(9,2.6*len(panels)))
for row,(name,images) in enumerate(panels):
    for col,key in enumerate(cameras):
        img=cv2.resize(images[key],(128,128))
        axes[row,col].imshow(img)
        axes[row,col].add_patch(Rectangle((8,8),112,112,fill=False,edgecolor='red',linewidth=1))
        axes[row,col].set_title(name+' / '+key,fontsize=8)
        axes[row,col].axis('off')
fig.tight_layout()
fig.savefig(OUT/'observations.png',dpi=110)
plt.close(fig)
fig,axes=plt.subplots(5,3,figsize=(13,14))
for row,(name,t,xyz,widths,actual,forces) in enumerate(curves):
    axes[row,0].plot(t,xyz); axes[row,0].set_ylabel(name+' / position (m)')
    axes[row,1].plot(t,widths*1000,label='width (mm)'); axes[row,1].legend()
    axes[row,2].plot(t,np.linalg.norm(forces[:,:3],axis=1)); axes[row,2].set_ylabel('force norm (N)')
    for ax in axes[row]: ax.set_xlabel('time (s)'); ax.grid(alpha=.3)
fig.tight_layout();fig.savefig(OUT/'motion_force.png',dpi=120);plt.close(fig)
print(json.dumps(report,indent=2))
