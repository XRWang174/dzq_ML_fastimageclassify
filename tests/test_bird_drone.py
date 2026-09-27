"""从 notebook 提取定义，测试物理方向、单位、配对及模型接口；不下载、不训练全量数据。"""
import ast
import json
import math
import re
from pathlib import Path
import tempfile
import unittest
import warnings
import hashlib
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, TensorDataset
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
scope = dict(globals(), CLASS_NAMES=['bird', 'drone'])
notebook = json.loads((ROOT / 'bird-drone-classify.ipynb').read_text(encoding='utf-8'))
for cell in notebook['cells']:
    if cell['cell_type'] == 'code':
        tree = ast.parse(''.join(cell['source']))
        definitions = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
        exec(compile(ast.Module(body=definitions, type_ignores=[]), '<notebook>', 'exec'), scope)


class ResponseTests(unittest.TestCase):
    def test_right_motion_leaves_trail_to_left_and_keeps_input(self):
        image = torch.zeros(1, 1, 1, 9)
        image[..., 5] = 1
        before = image.clone()
        output = scope['apply_motion_response'](image, torch.tensor([0.25, 0.75]))
        self.assertAlmostEqual(output[0, 0, 0, 4].item(), 0.75)
        self.assertAlmostEqual(output[0, 0, 0, 5].item(), 0.25)
        self.assertEqual(output[0, 0, 0, 6].item(), 0)
        self.assertTrue(torch.equal(image, before))

    def test_uniform_image_and_rgb_channels_are_preserved(self):
        image = torch.tensor([0.2, 0.5, 0.9]).view(1, 3, 1, 1).expand(2, 3, 4, 8)
        output = scope['apply_motion_response'](image, torch.ones(25) / 25)
        torch.testing.assert_close(output, image)

    def test_full_support_and_pixel_bin_integration(self):
        response = {'t_ms': np.array([0., 100.]), 'h_per_ms': np.ones(2), 'area': 100.}
        kernel = scope['build_spatial_kernel'](response, 50, 50)
        self.assertEqual(len(kernel), 101)
        self.assertAlmostEqual(kernel[0].item(), 0.005)
        self.assertAlmostEqual(kernel[-1].item(), 0.005)
        self.assertAlmostEqual(kernel.sum().item(), 1., places=6)

    def test_microsecond_units_and_unresolved_fast_response(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'response.csv'
            pd.DataFrame({'t_us': [0., 10., 20.], 'h_nA_per_us': [0., 1., 0.]}).to_csv(path, index=False)
            response = scope['load_response'](path, 't_us', 'h_nA_per_us', 1e-3)
            self.assertAlmostEqual(response['t_ms'][-1], 0.02)
            self.assertAlmostEqual(response['area'], 10.)
            kernel = scope['build_spatial_kernel'](response, 128, 50)
            torch.testing.assert_close(kernel, torch.ones(1))

    def test_zero_response_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'response.csv'
            pd.DataFrame({'t': [0., 1.], 'h': [0., 0.]}).to_csv(path, index=False)
            with self.assertRaises(ValueError):
                scope['load_response'](path, 't', 'h', 1.)


class DataModelTests(unittest.TestCase):
    def test_configurable_depth_preserves_output_and_reduces_parameters(self):
        original = scope['build_model']({'channels': 1})
        for widths, hidden in [([8, 16], 32), ([8, 16, 32], 64)]:
            model = scope['build_model']({'channels': 1, 'model_widths': widths,
                                         'hidden_dim': hidden, 'dropout': 0.2})
            self.assertEqual(sum(isinstance(m, nn.Conv2d) for m in model.modules()), len(widths))
            self.assertLess(sum(p.numel() for p in model.parameters()),
                            sum(p.numel() for p in original.parameters()))
            self.assertEqual(tuple(model(torch.rand(2, 1, 32, 48)).shape), (2, 2))

    def test_documented_filename_restores_both_classes(self):
        for name in ('BTR (1).jpg', 'BV (99).jpg', 'BT (100).jpg'):
            self.assertEqual(scope['documented_image_label'](name), 0)
        for name in ('DTR (1).jpg', 'DV (99).jpg', 'DT (100).jpg'):
            self.assertEqual(scope['documented_image_label'](name), 1)
        with self.assertRaises(ValueError):
            scope['documented_image_label']('unknown.jpg')

    def test_cached_crop_is_independent_of_returned_tensor(self):
        with tempfile.TemporaryDirectory() as folder:
            Image.new('RGB', (40, 20), color=(255, 255, 255)).save(Path(folder) / 'image.png')
            rows = pd.DataFrame([{'image': 'image.png', 'sample_id': 'image#0', 'label': 1,
                                  'x0': 0., 'y0': 0., 'x1': 1., 'y1': 1.}])
            dataset = scope['BirdDroneDataset'](rows, folder, image_size=32)
            image, label, sid = dataset[0]
            image.zero_()
            restored, _, _ = dataset[0]
            self.assertEqual(tuple(restored.shape), (1, 32, 32))
            self.assertEqual(restored.min().item(), 1.)
            self.assertEqual((label, sid), (1, 'image#0'))

    def test_split_filter_removes_duplicates_conflicts_and_known_source_leakage(self):
        records = []
        for split in ('train', 'val', 'test'):
            for label in (0, 1):
                name = f'{split}-{label}'
                records.append({'image': name, 'split': split, 'pixel_sha256': name,
                                'dhash': name, 'objects': [{'label': label,
                                'box': [0.1, 0.1, 0.9, 0.9], 'kind': 'box'}]})
        duplicate = dict(records[-1], image='duplicate-in-train', split='train')
        conflict1 = dict(records[0], image='conflict-a', pixel_sha256='conflict')
        conflict2 = dict(records[-1], image='conflict-b', pixel_sha256='conflict')
        source_copy = dict(records[0], image='same-video-train', pixel_sha256='new-pixels')
        with tempfile.TemporaryDirectory() as folder:
            scope['RUN_DIR'] = scope['DATA_DIR'] = Path(folder)
            scope['CONFIG'] = {'split_policy': 'official_deduplicated'}
            pd.DataFrame({'image': ['same-video-train', 'test-0'],
                          'source_group': ['video-1', 'video-1']}).to_csv(
                              Path(folder) / 'source_groups.csv', index=False)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                result = scope['prepare_splits'](pd.DataFrame(
                    records + [duplicate, conflict1, conflict2, source_copy]))
            self.assertEqual(set(result.image), {r['image'] for r in records})
            self.assertEqual(result.groupby('source_group')['split'].nunique().max(), 1)
            self.assertTrue((Path(folder) / 'split_audit.json').exists())

    def test_mixed_annotations_and_class_mapping(self):
        parsed = scope['parse_yolo']('0 0.5 0.5 0.2 0.4\n1 0.1 0.2 0.8 0.2 0.8 0.9', {0: 1, 1: 0})
        self.assertEqual([p['label'] for p in parsed], [1, 0])
        np.testing.assert_allclose(parsed[0]['box'], [0.4, 0.3, 0.6, 0.7])
        np.testing.assert_allclose(parsed[1]['box'], [0.1, 0.2, 0.8, 0.9])

    def test_model_updates_and_paired_evaluation_with_identity(self):
        torch.manual_seed(1)
        torch.set_num_threads(2)
        model = scope['BirdDroneCNN'](in_channels=1)
        x, y = torch.rand(4, 1, 32, 48), torch.tensor([0, 1, 0, 1])
        loader = DataLoader(TensorDataset(x, y, torch.arange(4)), batch_size=2)
        before = next(model.parameters()).detach().clone()
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        scope['train_one_epoch'](model, loader, optimizer, criterion, 'cpu')
        self.assertFalse(torch.equal(before, next(model.parameters())))
        paired = scope['evaluate_paired_test'](model, loader, criterion, 'cpu', torch.ones(1))
        self.assertEqual(paired['test1'], paired['test2'])
        metrics, predictions = scope['evaluate'](model, loader, criterion, 'cpu', collect_predictions=True)
        self.assertEqual(len(predictions), 4)
        self.assertTrue(np.isfinite(metrics['loss']))
        self.assertEqual(tuple(model(torch.rand(2, 1, 64, 64)).shape), (2, 2))


if __name__ == '__main__':
    unittest.main()
