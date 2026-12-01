"""Read the single-frame PNKX data contract without modifying its files."""

import pickle
from pathlib import Path

import numpy as np


def load_infos(path, load_interval=1):
    path = Path(path)
    if load_interval < 1:
        raise ValueError('LOAD_INTERVAL must be at least 1')
    with path.open('rb') as stream:
        payload = pickle.load(stream)
    if not isinstance(payload, dict) or not isinstance(payload.get('infos'), list):
        raise ValueError(f'{path}: expected a dictionary containing an infos list')
    infos = payload['infos']
    seen = set()
    for index, info in enumerate(infos):
        if not isinstance(info, dict):
            raise ValueError(f'{path}: info {index} is not a dictionary')
        for key in ('token', 'timestamp', 'lidar_path'):
            if key not in info:
                raise ValueError(f'{path}: info {index} is missing {key}')
        token = info['token']
        if not isinstance(token, str) or not token:
            raise ValueError(f'{path}: info {index} has an invalid token')
        if token in seen:
            raise ValueError(f'{path}: duplicate token {token!r}')
        seen.add(token)
        if not np.isfinite(info['timestamp']):
            raise ValueError(f'{path}: non-finite timestamp for {token!r}')
    return sorted(infos, key=lambda info: info['timestamp'])[::load_interval]


def resolve_lidar_path(root, lidar_path):
    path = Path(lidar_path).expanduser()
    return path if path.is_absolute() else Path(root) / path


def read_points(path, feature_names):
    """Convert XYZ/intensity/lidar-code BIN into configured model source features."""
    path = Path(path)
    size = path.stat().st_size
    if size % (5 * np.dtype(np.float32).itemsize):
        raise ValueError(f'{path}: byte count {size} is not divisible by 20')
    raw = np.fromfile(path, dtype=np.float32).reshape(-1, 5)
    if not np.isfinite(raw).all():
        raise ValueError(f'{path}: point cloud contains NaN or infinity')
    columns = {'x': raw[:, 0], 'y': raw[:, 1], 'z': raw[:, 2],
               'intensity': raw[:, 3], 'lidar_code': raw[:, 4],
               'timestamp': np.zeros(len(raw), dtype=np.float32)}
    if list(feature_names[:3]) != ['x', 'y', 'z']:
        raise ValueError('The first three source features must be x, y, z')
    unknown = set(feature_names) - columns.keys()
    if unknown:
        raise ValueError(f'Unsupported PNKX point features: {sorted(unknown)}')
    return np.column_stack([columns[name] for name in feature_names]).astype(np.float32, copy=False)
