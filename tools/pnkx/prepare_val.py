"""Convert each labelled LIDAR_TOP sweep to XYZ in the PNKX ego frame."""
import argparse
import json
from pathlib import Path

import laspy
import numpy as np

root = Path(__file__).resolve().parents[2]
from pnkx_io import calibration, read_split, timestamp_ns

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--data-root', type=Path, default=root/'Data-PNKX/PNKX')
parser.add_argument('--split', type=Path)
parser.add_argument('--calib-dir', type=Path)
parser.add_argument('--output', type=Path, default=root/'runs/pnkx_lyft_val')
args = parser.parse_args()
data, out = args.data_root, args.output
frames = []
seen = set()
for sequence in read_split(args.split or data/'split/val.txt', data):
    extrinsics = calibration(args.calib_dir or data.parent / 'calibs', sequence, ['LIDAR_TOP'])
    transform = np.array(extrinsics['LIDAR_TOP'])
    labels = list((data / 'label' / sequence).glob('*/*.txt'))
    if not labels:
        raise ValueError(f'No labels for {sequence}')
    for label in sorted(labels, key=lambda p: (p.parent.name, timestamp_ns(p))):
        key = label.relative_to(data / 'label').with_suffix('')
        if key in seen:
            raise ValueError(f'Duplicate frame {key}')
        seen.add(key)
        scan = data / 'data' / key.parent / 'LIDAR/LIDAR_TOP' / (key.name + '.laz')
        cloud = laspy.read(scan)
        xyz = np.column_stack((cloud.x, cloud.y, cloud.z)) @ transform[:3,:3].T + transform[:3,3]
        if not np.isfinite(xyz).all():
            raise ValueError(scan)
        points = (out / 'points' / key).with_suffix('.bin')
        points.parent.mkdir(parents=True, exist_ok=True)
        xyz.astype('f4').tofile(points.with_suffix('.tmp'))
        points.with_suffix('.tmp').replace(points)
        frames.append(str(key))
(out / 'manifest.json').write_text(json.dumps(frames, indent=2))
print(f'{len(frames)} labelled sweeps converted')
