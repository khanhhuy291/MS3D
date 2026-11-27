"""PNKX recording, LiDAR calibration and timestamp conventions."""
import bisect
import datetime as dt
import json
from pathlib import Path

import numpy as np


def timestamp_ns(path):
    seconds, nanos = Path(path).stem.split('-')
    if not (seconds.isdigit() and nanos.isdigit() and len(nanos) == 9):
        raise ValueError('Expected seconds-nanoseconds with 9 fractional digits: {}'.format(path))
    return int(seconds) * 10**9 + int(nanos)


def read_split(path, root):
    """Accept recording names or historic paths ending in data/<recording>."""
    recordings = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        recording = Path(line.replace('\\', '/')).name
        if not (root / 'data' / recording).is_dir():
            raise FileNotFoundError('Recording missing under data root: {}'.format(recording))
        if recording in recordings:
            raise ValueError('Duplicate recording in {}: {}'.format(path, recording))
        recordings.append(recording)
    if not recordings:
        raise ValueError('Empty split: {}'.format(path))
    return recordings


def calibration(root, recording, sensors):
    parts = recording.split('_')
    vehicle = '_'.join(parts[2:4])
    date = dt.datetime.strptime(parts[0], '%Y%m%d').date().isoformat()
    dated = root / '{}_Extrinsics_By_Dates.json'.format(vehicle)
    if dated.exists():
        periods = json.loads(dated.read_text())['periods']
        matches = [p for p in periods if p['valid_from'] <= date < p['valid_to']]
        if len(matches) != 1:
            raise ValueError('Expected exactly one calibration period for {} ({})'.format(recording, date))
        extrinsics = matches[0]['extrinsics']
    else:
        extrinsics = json.loads((root / '{}_Extrinsics.json'.format(vehicle)).read_text())
    for sensor in sensors:
        if sensor not in extrinsics:
            raise ValueError('Missing calibration {} in {}'.format(sensor, recording))
        matrix = np.asarray(extrinsics[sensor], dtype=np.float64)
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
            raise ValueError('Invalid extrinsics for {}'.format(sensor))
        if not np.allclose(matrix[3], [0, 0, 0, 1]) or not np.allclose(
                matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-4) or not np.isclose(np.linalg.det(matrix[:3, :3]), 1, atol=1e-4):
            raise ValueError('Invalid rigid transform for {}'.format(sensor))
    return extrinsics


def sensor_index(folder, suffix):
    files = sorted(folder.glob('*' + suffix), key=timestamp_ns)
    if not files:
        raise FileNotFoundError('No {} files in {}'.format(suffix, folder))
    return [timestamp_ns(f) for f in files], files


def nearest(index, timestamp, max_delta_ms):
    times, files = index
    i = bisect.bisect_left(times, timestamp)
    j = min((j for j in (i - 1, i) if 0 <= j < len(times)),
            key=lambda j: (abs(times[j] - timestamp), times[j]))
    delta = abs(times[j] - timestamp) / 1e6
    if delta > max_delta_ms:
        raise ValueError('Nearest sensor file {} is {:.3f} ms away (limit {})'.format(
            files[j], delta, max_delta_ms))
    return files[j], delta


