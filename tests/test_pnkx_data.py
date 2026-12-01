"""CPU-only checks for the PNKX single-frame data contract."""

import importlib.util
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np


MODULE = Path(__file__).resolve().parents[1] / 'pcdet/datasets/pnkx/pnkx_utils.py'
spec = importlib.util.spec_from_file_location('pnkx_utils', MODULE)
utils = importlib.util.module_from_spec(spec)
spec.loader.exec_module(utils)


class PNKXDataTest(unittest.TestCase):
    def test_point_features_and_timestamp(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'points.bin'
            np.array([[1, 2, 3, 42, 512], [4, 5, 6, 7, 128]], dtype=np.float32).tofile(path)
            result = utils.read_points(path, ['x', 'y', 'z', 'intensity', 'timestamp'])
            np.testing.assert_array_equal(result, [[1, 2, 3, 42, 0], [4, 5, 6, 7, 0]])
            self.assertEqual(utils.resolve_lidar_path(directory, 'points.bin'), path)

    def test_invalid_binary_and_duplicate_tokens_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'bad.bin').write_bytes(b'abc')
            with self.assertRaisesRegex(ValueError, 'divisible by 20'):
                utils.read_points(root / 'bad.bin', ['x', 'y', 'z'])
            info = {'token': 'a', 'timestamp': 1, 'lidar_path': 'x.bin'}
            with (root / 'infos.pkl').open('wb') as stream:
                pickle.dump({'infos': [info, info]}, stream)
            with self.assertRaisesRegex(ValueError, 'duplicate token'):
                utils.load_infos(root / 'infos.pkl')

    def test_timestamp_sort_is_stable_and_sampling_follows_sort(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'infos.pkl'
            infos = [{'token': token, 'timestamp': timestamp, 'lidar_path': 'x.bin'}
                     for token, timestamp in [('late', 2), ('first', 1), ('tie', 1)]]
            with path.open('wb') as stream:
                pickle.dump({'infos': infos}, stream)
            self.assertEqual([x['token'] for x in utils.load_infos(path)], ['first', 'tie', 'late'])
            self.assertEqual([x['token'] for x in utils.load_infos(path, 2)], ['first', 'late'])


if __name__ == '__main__':
    unittest.main()
