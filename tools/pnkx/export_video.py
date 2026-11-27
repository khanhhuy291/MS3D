"""Render paired BEV panels and evaluate predictions mapped to PNKX classes."""
import argparse
import json
from itertools import groupby
from pathlib import Path
import subprocess
from contextlib import nullcontext

import numpy as np
from PIL import Image, ImageDraw, ImageFont

parser = argparse.ArgumentParser()
parser.add_argument('--score', type=float, default=0.3)
parser.add_argument("--merged", action="store_true", help="Use merged five-LiDAR scans")
parser.add_argument('--prediction-dir',type=Path,help='Run directory with manifest.json and predictions/')
parser.add_argument('--merged-dir',type=Path,help='Source of the current ego XYZ clouds')
parser.add_argument('--data-root',type=Path,help='PNKX directory containing label/')
parser.add_argument('--metrics-only', action='store_true', help='Skip loading point clouds and encoding video')
parser.add_argument('--frame-list', type=Path, help='Subset manifest for comparisons on identical frames')
args = parser.parse_args()
if not 0 <= args.score <= 1:
    parser.error('--score must be between 0 and 1')
root = Path(__file__).resolve().parents[2]
out = root / ('runs/pnkx_lyft_val_5lidar' if args.merged else 'runs/pnkx_lyft_val')
out = args.prediction_dir or out
point_root = args.merged_dir or out
data_root = args.data_root or root/'Data-PNKX/PNKX'
run_info = out/'run.json'
model_title = json.loads(run_info.read_text())['model'] if run_info.exists() else ('Lyft 5 LiDAR' if args.merged else 'Lyft top')
video_name = model_title.replace(' ','_').lower() if run_info.exists() else ('lyft_5lidar' if args.merged else 'lyft_top')
from pnkx_metrics import CenterDistanceAP

class_mapping = {'car': 'car', 'truck': 'car', 'bus': 'car',
                 'motorcycle': 'rider', 'bicycle': 'rider', 'pedestrian': 'pedestrian'}
colors = {'car': '#ffad32', 'rider': '#ef4444', 'pedestrian': '#2563c4'}
try:
    font = None if args.metrics_only else ImageFont.truetype('DejaVuSans.ttf', 17)
except OSError:
    font = ImageFont.load_default()
side = 768
scale = side / 150.4
classes = ('car', 'rider', 'pedestrian')
evaluator = CenterDistanceAP(classes)

def eval_entry(boxes, names, scores=None):
    centers = boxes[:, :3]
    keep = ((centers >= [-75.2,-75.2,-2]) & (centers < [75.2,75.2,4])).all(axis=1)
    keep &= np.isin(names, classes)
    entry = dict(centers=centers[keep], labels=np.array([classes.index(n) for n in names[keep]],dtype=int))
    if scores is not None:
        entry['scores'] = scores[keep]
    return entry

def panel(base, boxes, names, title):
    image = Image.fromarray(base.copy())
    pen = ImageDraw.Draw(image)
    for box, name in zip(boxes, names):
        x,y,_,length,width,_,yaw = box[:7]
        c,s = np.cos(yaw),np.sin(yaw)
        corners = []
        for u,v in [(length/2,width/2),(length/2,-width/2),(-length/2,-width/2),(-length/2,width/2)]:
            corners.append((side/2-scale*(y+s*u+c*v), side/2-scale*(x+c*u-s*v)))
        pen.line(corners+corners[:1], fill=colors.get(name, "white"), width=2)
    pen.rectangle((0,0,side,26), fill='#10151c')
    pen.text((9,2), title, fill='white', font=font)
    return image

all_keys = json.loads((out/'manifest.json').read_text())
selected = json.loads(args.frame_list.read_text()) if args.frame_list else all_keys
if not selected or len(set(selected)) != len(selected) or not set(selected).issubset(all_keys):
    raise ValueError('Frame list must be nonempty, unique, and covered by predictions')
keys = sorted(map(Path, selected))
for chunk, group in groupby(keys, key=lambda k:k.parent):
    frames = list(group)
    times = np.array([int(k.name.replace('-','')) for k in frames],dtype=np.int64)
    fps = round(1e9/np.median(np.diff(times)),2) if len(times)>1 else 5
    dest = out/'video'/chunk/f'{video_name}_pnkx_classes_score{args.score:g}.mp4'
    if not args.metrics_only:
        dest.parent.mkdir(parents=True,exist_ok=True)
    cmd = ['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1536x832',
           '-r',str(fps),'-i','-','-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(dest.with_suffix('.partial.mp4'))]
    with (nullcontext() if args.metrics_only else subprocess.Popen(cmd,stdin=subprocess.PIPE)) as encoder:
        for i,key in enumerate(frames,1):
            label = (data_root/'label'/key).with_suffix('.txt')
            rows = [r.split() for r in label.read_text().splitlines() if r.strip()]
            gt = np.array([r[:7] for r in rows], dtype=float).reshape(-1,7)
            names = np.array([r[7].lower() for r in rows],dtype=str)
            with np.load((out/'predictions'/key).with_suffix('.npz')) as pred:
                boxes, scores, labels = pred['boxes'], pred['scores'], pred['names']
            labels = np.array([class_mapping.get(str(name).lower(), str(name).lower()) for name in labels])
            if not np.isfinite(boxes).all() or not np.isfinite(scores).all():
                raise ValueError(key)
            evaluator.update(eval_entry(gt,names), eval_entry(boxes,labels,scores))
            if args.metrics_only:
                continue
            xyz = np.fromfile((point_root/'points'/key).with_suffix('.bin'),dtype='f4').reshape(-1,3)
            pix = np.floor(side/2 - xyz[:,[1,0]]*scale).astype(int)
            pix = pix[((pix>=0)&(pix<side)).all(axis=1)]
            base = np.full((side,side,3), [16,21,28], dtype=np.uint8)
            base[pix[:,1],pix[:,0]] = [142,154,163]
            mask = scores >= args.score
            image = Image.new('RGB',(1536,832),'#10151c')
            image.paste(panel(base,gt,names, f'PNKX GT   |   {len(gt)} boxes'), (0,0))
            image.paste(panel(base,boxes[mask],labels[mask],f'{model_title}   |   score >= {args.score:g}   |   {mask.sum()} boxes'),(side,0))
            pen = ImageDraw.Draw(image)
            pen.line((side,0,side,side), fill='#62707d')
            pen.text((10,771), f'{key}    |    {i}/{len(frames)}    |    X forward (up), Y left    |    +/-75.2 m',font=font)
            for j,(name,color) in enumerate(colors.items()):
                pen.text((10+j*155,801),name,fill=color,font=font)
            encoder.stdin.write(image.tobytes())
        if encoder is not None:
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError('ffmpeg failed')
            dest.with_suffix('.partial.mp4').replace(dest)
            print(dest)
metrics = evaluator.compute()
(out/('subset_center_ap_pnkx_classes.json' if args.frame_list else 'center_ap_pnkx_classes.json')).write_text(json.dumps(metrics,indent=2))
print(json.dumps(metrics,indent=2))
