"""Merge five near-synchronous PNKX LiDAR scans into float32 ego XYZ."""
import argparse
import json
from pathlib import Path

import laspy
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
from pnkx_io import calibration, nearest, read_split, sensor_index, timestamp_ns

SENSORS = ('LIDAR_TOP', 'LIDAR_E_F', 'LIDAR_E_B', 'LIDAR_E_L', 'LIDAR_E_R')
DATA = ROOT / 'Data-PNKX/PNKX'
OUT = ROOT / 'runs/pnkx_lyft_val_5lidar'
MAX_DELTA_MS = 10


def merge_chunk(sequence, chunk, transforms, audit, data, out):
    indices = {s: sensor_index(chunk / 'LIDAR' / s, '.laz') for s in SENSORS}
    labels = {p.stem for p in (data / 'label' / sequence / chunk.name).glob('*.txt')}
    top_files = indices['LIDAR_TOP'][1]
    missing = labels.difference(p.stem for p in top_files)
    if missing:
        raise ValueError(f'{chunk}: {len(missing)} labelled frames lack a top scan')

    labelled_keys = []
    previous = {}
    for top in top_files:
        key = Path(sequence, chunk.name, top.stem)
        dest = (out / 'points' / key).with_suffix('.bin')
        dest.parent.mkdir(parents=True, exist_ok=True)
        inputs = {}
        with dest.with_suffix('.tmp').open('wb') as stream:
            for sensor in SENSORS:
                scan, _ = nearest(indices[sensor], timestamp_ns(top), MAX_DELTA_MS)
                if scan == previous.get(sensor):
                    raise ValueError(f'{key}: reused {scan}')
                previous[sensor] = scan
                cloud = laspy.read(scan)
                xyz = np.column_stack((cloud.x, cloud.y, cloud.z))
                transform = transforms[sensor]
                ego = (xyz @ transform[:3, :3].T + transform[:3, 3]).astype('float32')
                if not len(ego) or not np.isfinite(ego).all():
                    raise ValueError(f'Empty or nonfinite points in {scan}')
                ego.tofile(stream)
                inputs[sensor] = dict(timestamp=scan.stem, points=len(ego),
                                      delta_ns=timestamp_ns(scan) - timestamp_ns(top))
        dest.with_suffix('.tmp').replace(dest)
        audit.write(json.dumps(dict(frame=str(key), inputs=inputs)) + '\n')
        if top.stem in labels:
            labelled_keys.append(str(key))
    return labelled_keys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=DATA)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--split', type=Path, help='Split file (default data-root/split/val.txt)')
    parser.add_argument('--calib-dir', type=Path, help='Defaults to calibs next to data-root')
    args = parser.parse_args()
    data, out = args.data_root, args.output
    out.mkdir(parents=True, exist_ok=True)
    labelled = []
    audit_path = out / 'merge_manifest.jsonl'
    with audit_path.with_suffix('.tmp').open('w') as audit:
        for sequence in read_split(args.split or data / 'split/val.txt', data):
            extrinsics = calibration(args.calib_dir or data.parent / 'calibs', sequence, SENSORS)
            transforms = {s: np.asarray(extrinsics[s]) for s in SENSORS}
            chunks = {p.name for p in (data / 'data' / sequence).iterdir() if p.is_dir()}
            labelled_chunks = {p.parent.name for p in (data / 'label' / sequence).glob('*/*.txt')}
            if not labelled_chunks or not labelled_chunks <= chunks:
                raise ValueError(f'Check label and scan directories for {sequence}')
            for chunk in sorted(chunks):
                labelled.extend(merge_chunk(sequence, data / 'data' / sequence / chunk, transforms, audit, data, out))
    audit_path.with_suffix('.tmp').replace(audit_path)
    manifest = out / 'manifest.json'
    manifest.with_suffix('.tmp').write_text(json.dumps(labelled, indent=2))
    manifest.with_suffix('.tmp').replace(manifest)
    print(f'{len(labelled)} labelled frames; all merged scans in {out / "points"}')


if __name__ == '__main__':
    main()
