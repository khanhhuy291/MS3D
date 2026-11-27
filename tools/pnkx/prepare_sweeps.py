"""Estimate ego motion from adjacent top scans, then index valid 10-sweep windows."""
import argparse
import json
from itertools import groupby
from pathlib import Path

import numpy as np
import open3d as o3d


def timestamp(key):
    sec, ns = Path(key).name.split('-')
    return int(sec) * 10**9 + int(ns)


def cloud(path, count):
    xyz = np.fromfile(path, dtype=np.float32, count=3*count).reshape(-1, 3)
    if len(xyz) != count:
        raise ValueError(f'Truncated scan: {path}')
    radius = np.hypot(xyz[:, 0], xyz[:, 1])
    xyz = xyz[(radius > 4) & (radius < 65) & (xyz[:, 2] > -1) & (xyz[:, 2] < 7)]
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz))
    pcd = pcd.voxel_down_sample(0.45)
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=1.4, max_nn=24))
    return pcd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--merged-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-gap', type=float, default=0.16, help='Maximum gap between adjacent scans in seconds')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    targets = set(json.loads((args.merged_dir/'manifest.json').read_text()))
    remaining = targets.copy()
    window_count, excluded = 0, {}
    dest = args.output/"windows.jsonl"
    reg = o3d.pipelines.registration
    seen_chunks = set()
    with (args.merged_dir/'merge_manifest.jsonl').open() as stream, dest.with_suffix('.tmp').open('w') as writer:
        for chunk, group in groupby(map(json.loads, stream), lambda row: Path(row['frame']).parent):
            if chunk in seen_chunks:
                raise ValueError(f'Non-contiguous chunk {chunk}')
            seen_chunks.add(chunk)
            previous = None
            segment = []
            records = []
            previous_stamp = 0
            for row in group:
                key = row['frame']
                stamp = timestamp(key)
                if previous is not None and stamp <= previous_stamp:
                    raise ValueError(f'Unsorted frame {key}')
                count = row['inputs']['LIDAR_TOP']['points']
                current = cloud((args.merged_dir/'points'/key).with_suffix('.bin'), count)
                valid = False
                quality = {}
                if previous is not None and (stamp-previous_stamp)*1e-9 <= args.max_gap and len(current.points) >= 100 and len(previous.points) >= 100:
                    # Register the newer ego frame into the previous ego frame.
                    result = reg.registration_icp(current, previous, 1.0, guess,
                        reg.TransformationEstimationPointToPlane(),
                        reg.ICPConvergenceCriteria(max_iteration=25))
                    step = result.transformation
                    valid = (result.fitness >= 0.65 and result.inlier_rmse <= 0.45 and
                             np.isfinite(step).all() and np.linalg.norm(step[:3,3]) <= 5)
                    quality = dict(fitness=result.fitness, rmse=result.inlier_rmse)
                if valid:
                    pose = pose @ step
                    guess = step.copy()
                else:
                    segment = []
                    pose = np.eye(4)
                    guess = np.eye(4)
                segment.append(dict(key=key, stamp=stamp, pose=pose.tolist()))
                segment = segment[-10:]
                records.append(dict(key=key, segment_start=not valid, pose=pose.tolist(), **quality))
                if key in targets:
                    remaining.remove(key)
                    if len(segment) == 10:
                        current_from_world = np.linalg.inv(pose)
                        writer.write(json.dumps(dict(key=key, sweeps=[
                            dict(key=v['key'], lag=(stamp-v['stamp'])*1e-9,
                                 transform=(current_from_world @ v['pose']).tolist()) for v in reversed(segment)])) + "\n")
                        window_count += 1
                    else:
                        excluded[key] = 'insufficient consecutive registered scans'
                previous, previous_stamp = current, stamp
            pose_file = (args.output/'poses'/chunk/'odometry.json')
            pose_file.parent.mkdir(parents=True, exist_ok=True)
            pose_file.write_text(json.dumps(records))
            print(chunk, len(records), 'scans', flush=True)
    if remaining:
        raise ValueError(f'{len(remaining)} labelled frames missing from merge manifest')
    (args.output/'excluded.json').write_text(json.dumps(excluded, indent=2))
    dest.with_suffix('.tmp').replace(dest)
    print(f'{window_count} windows, {len(excluded)} excluded', flush=True)


if __name__ == '__main__':
    main()
