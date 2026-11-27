"""Run a public nuScenes PV-RCNN++ checkpoint on motion-aligned, merged PNKX scans."""
import argparse
import json

from functools import lru_cache
from pathlib import Path

import numpy as np


from detection import cached, detector, digest, finish, predict, signature


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--architecture', choices=['pv_rcnn_plusplus_resnet', 'voxel_rcnn'], default='pv_rcnn_plusplus_resnet')
    parser.add_argument('--head', choices=['anchorhead','centerhead'], required=True)
    parser.add_argument('--merged-dir', type=Path, required=True)
    parser.add_argument('--sweep-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--points-per-sweep', type=int, default=32768,
                        help='Deterministic uniform sample per merged scan; 0 uses every point')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.points_per_sweep < 0:
        parser.error('points-per-sweep must be nonnegative')
    merged = args.merged_dir.resolve()
    sweep_dir = args.sweep_dir.resolve()
    out = args.output.resolve()
    model, dataset, classes, info = detector('nuscenes', args.head, 10, args.checkpoint, args.architecture)
    info.update(model=f'nuScenes {args.architecture} {args.head} 10-sweep', points_per_sweep=args.points_per_sweep,
                script=digest(Path(__file__)))

    @lru_cache(maxsize=10)
    def read_points(key, current):
        xyz = np.fromfile((merged/'points'/key).with_suffix('.bin'), dtype='f4').reshape(-1,3)
        radius = 1.5 if current else 1.
        xyz = xyz[(np.abs(xyz[:,:2]) >= radius).any(axis=1)]
        limit = args.points_per_sweep
        if limit and len(xyz) > limit:
            seed = int(Path(key).name.replace('-',''))
            indices = np.random.default_rng(seed).choice(len(xyz), limit, replace=False)
            xyz = xyz[indices]
        return xyz

    frames = []
    out.mkdir(parents=True, exist_ok=True)
    with (sweep_dir/'windows.jsonl').open() as stream:
        for line in stream:
            window = json.loads(line)
            key = window['key']
            dest = (out/'predictions'/key).with_suffix('.npz')
            sources = [digest((merged/'points'/s['key']).with_suffix('.bin')) for s in window['sweeps']]
            fingerprint = signature([info,window,sources])
            if args.resume and cached(dest, fingerprint):
                frames.append(key)
                continue
            parts = []
            for sweep in window['sweeps']:
                current = sweep['key'] == key
                xyz = read_points(sweep['key'],current)
                T = np.array(sweep['transform'], dtype='f4')
                xyzt = np.empty((len(xyz),4), dtype='f4')
                xyzt[:,:3] = xyz @ T[:3,:3].T + T[:3,3]
                xyzt[:,3] = sweep['lag']
                parts.append(xyzt)
            predict(model, dataset, classes, np.concatenate(parts), key, dest, fingerprint)
            frames.append(key)
            if len(frames)%20 == 0:
                print(len(frames),key,flush=True)
    finish(out,frames,info)
    print(f'{len(frames)} frames completed')


if __name__ == '__main__':
    main()
