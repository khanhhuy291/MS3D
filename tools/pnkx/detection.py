"""Shared model initialization, input identity, and atomic per-frame results."""
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets.dataset import DatasetTemplate
from pcdet.models import build_network, load_data_to_gpu
from pcdet.utils.common_utils import create_logger

ROOT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=32)
def digest(path):
    hasher = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            hasher.update(block)
    return hasher.hexdigest()


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def detector(source, head, sweeps, checkpoint=None, architecture="pv_rcnn_plusplus_resnet"):
    stem = f'uda_{architecture}_{head}'
    features = ['x', 'y', 'z']
    if sweeps == 10:
        features.append('timestamp')
    suffix = '1xyz' if sweeps == 1 else '10xyzt'
    path = (checkpoint or ROOT/'checkpoints'/f'{source}_{stem}_{suffix}_allcls.pth').resolve()
    # The repo YAML loader resolves inherited configs relative to tools/.
    cwd = Path.cwd()
    try:
        os.chdir(ROOT/'tools')
        cfg_from_yaml_file(f'cfgs/{source}_models/{stem}.yaml', cfg)
    finally:
        os.chdir(cwd)
    config = cfg.DATA_CONFIG
    config.MAX_SWEEPS = sweeps
    config.POINT_FEATURE_ENCODING.src_feature_list = features
    config.POINT_FEATURE_ENCODING.used_feature_list = features
    config.SHIFT_COOR = [0.,0.,0.]
    dataset = DatasetTemplate(config, cfg.CLASS_NAMES, training=False, root_path=ROOT, logger=create_logger())
    model = build_network(cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=dataset)
    torch.serialization.add_safe_globals([np.core.multiarray.scalar, np.dtype,
        type(np.dtype('float64')), type(np.dtype('float32')), type(np.dtype('int64'))])
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['model_state'],strict=True)
    model.cuda().eval()
    identity = dict(checkpoint=path.name, sha256=digest(path), config=signature([config,cfg.MODEL,cfg.CLASS_NAMES]),
                    torch=str(torch.__version__), runner=digest(Path(__file__)))
    return model, dataset, np.asarray(cfg.CLASS_NAMES), identity


def cached(path, fingerprint):
    if not path.exists():
        return False
    from zipfile import BadZipFile
    try:
        with np.load(path, allow_pickle=False) as data:
            return ('fingerprint' in data and str(data['fingerprint']) == fingerprint
                    and len(data['boxes']) == len(data['scores']) == len(data['names']))
    except (ValueError, OSError, EOFError, BadZipFile, KeyError):
        return False


def predict(model, dataset, classes, points, key, dest, fingerprint):
    sample = dataset.prepare_data(dict(points=points, frame_id=key))
    batch = dataset.collate_batch([sample])
    load_data_to_gpu(batch)
    with torch.inference_mode():
        predictions, _ = model(batch)
    pred = predictions[0]
    boxes = pred['pred_boxes'].cpu().numpy()
    scores = pred['pred_scores'].cpu().numpy()
    if not np.isfinite(boxes).all() or not np.isfinite(scores).all():
        raise ValueError(f'Nonfinite prediction: {key}')
    names = classes[pred['pred_labels'].cpu().numpy()-1]
    dest.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=dest.parent, delete=False) as stream:
        temp = Path(stream.name)
        np.savez(stream, boxes=boxes, scores=scores, names=names, fingerprint=fingerprint)
    temp.replace(dest)


def finish(out, keys, metadata):
    if not keys:
        raise ValueError('No eligible input frames')
    for name, value in [('run.json', dict(metadata, frames=len(keys))), ('manifest.json', keys)]:
        path = out/name
        path.with_suffix('.tmp').write_text(json.dumps(value, indent=2))
        path.with_suffix('.tmp').replace(path)
