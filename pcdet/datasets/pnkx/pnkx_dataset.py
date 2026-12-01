"""Single-frame inference over BEVFusion-format PNKX metadata."""

from pathlib import Path

from ..dataset import DatasetTemplate
from .pnkx_utils import load_infos, read_points, resolve_lidar_path


class PNKXDataset(DatasetTemplate):
    def __init__(self, dataset_cfg, class_names, training=True, root_path=None, logger=None):
        if training:
            raise NotImplementedError('PNKXDataset currently supports inference only')
        if dataset_cfg.get('MAX_SWEEPS', 1) != 1:
            raise NotImplementedError('PNKXDataset currently supports exactly one keyframe')
        super().__init__(dataset_cfg, class_names, training, root_path, logger)
        info_path = Path(dataset_cfg.INFO_PATH).expanduser()
        if not info_path.is_absolute():
            info_path = self.root_path / info_path
        self.infos = load_infos(info_path, dataset_cfg.get('LOAD_INTERVAL', 1))
        self.frameid_to_idx = {info['token']: index for index, info in enumerate(self.infos)}
        if self.logger:
            self.logger.info('Loaded %d PNKX samples from %s', len(self.infos), info_path)

    def __len__(self):
        return len(self.infos) * self.total_epochs if self._merge_all_iters_to_one_epoch else len(self.infos)

    def get_lidar(self, lidar_path):
        path = resolve_lidar_path(self.root_path, lidar_path)
        return read_points(path, self.dataset_cfg.POINT_FEATURE_ENCODING.src_feature_list)

    def __getitem__(self, index):
        if self._merge_all_iters_to_one_epoch:
            index %= len(self.infos)
        info = self.infos[index]
        points = self.get_lidar(info['lidar_path'])
        if self.dataset_cfg.get('SHIFT_COOR', None):
            points[:, :3] += self.dataset_cfg.SHIFT_COOR
        data = {'points': points, 'frame_id': info['token']}
        if self.dataset_cfg.get('USE_TTA', False):
            import numpy as np
            data.update(gt_boxes=np.empty((0, 7), dtype=np.float32), gt_names=np.empty((0,), dtype=str))
        return self.prepare_data(data)

    def evaluation(self, det_annos, class_names, **kwargs):
        if self.logger:
            self.logger.info('PNKX evaluation is not integrated; predictions were saved without AP metrics.')
        return None, {}
