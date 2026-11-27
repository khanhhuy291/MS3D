"""Run the one-sweep Lyft checkpoint on prepared PNKX XYZ files."""
import argparse
import json
from pathlib import Path

import numpy as np
from detection import ROOT, cached, detector, digest, finish, predict, signature


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--merged', action='store_true', help='Five-LiDAR input and legacy default directory')
    parser.add_argument('--input-dir', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--architecture', choices=['pv_rcnn_plusplus_resnet', 'voxel_rcnn'], default='pv_rcnn_plusplus_resnet')
    parser.add_argument('--head', choices=['anchorhead', 'centerhead'], default='centerhead')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    source = args.input_dir or ROOT/('runs/pnkx_lyft_val_5lidar' if args.merged else 'runs/pnkx_lyft_val')
    out = args.output or source
    out.mkdir(parents=True, exist_ok=True)
    keys = json.loads((source/'manifest.json').read_text())
    model, dataset, classes, info = detector('lyft', args.head, 1, args.checkpoint, args.architecture)
    info.update(model=f"Lyft {args.architecture} {args.head} " + ('5 LiDAR' if args.merged else 'top'),
                script=digest(Path(__file__)))
    for index, key in enumerate(keys, 1):
        path = (source/'points'/key).with_suffix('.bin')
        dest = (out/'predictions'/key).with_suffix('.npz')
        fingerprint = signature([info,key,digest(path)])
        if not (args.resume and cached(dest,fingerprint)):
            predict(model,dataset,classes,np.fromfile(path,dtype='f4').reshape(-1,3),key,dest,fingerprint)
        if index % 100 == 0:
            print(f'{index}/{len(keys)}', flush=True)
    finish(out, keys, info)
    print(f'{len(keys)} frames completed')


if __name__ == '__main__':
    main()
