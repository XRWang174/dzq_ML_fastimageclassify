"""固定样本、预处理和随机种子，比较较小 CNN 的真实收敛过程。

探索阶段只评估 train/val；--select 在选定配置后才补充两组 test。
模型、数据预处理及评估函数直接复用主 notebook 的定义。
"""
from pathlib import Path
from datetime import datetime
from collections import OrderedDict
import argparse
import ast
import csv
import hashlib
import json
import math
import random
import shutil

import torch  # 本机先加载 torch，再加载 NumPy 等数值库。
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
if __name__ == '__main__':
    matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
BASE = ROOT / 'data/bird_drone_v5/runs/20260927_173327_367668'
CLASS_NAMES = ['bird', 'drone']


def notebook_functions():
    scope = dict(globals())
    notebook = json.loads((ROOT / 'bird-drone-classify.ipynb').read_text(encoding='utf-8'))
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            tree = ast.parse(''.join(cell['source']))
            definitions = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
            exec(compile(ast.Module(body=definitions, type_ignores=[]), '<notebook>', 'exec'), scope)
    return scope


class TensorBatches:
    """批量读取同一预处理得到的 uint8 张量，不抽样、不增强、不改标签。"""
    def __init__(self, images, labels, sample_ids, batch_size, shuffle=False, seed=42):
        self.images, self.labels, self.sample_ids = images, labels, sample_ids
        self.batch_size, self.shuffle = batch_size, shuffle
        self.generator = torch.Generator().manual_seed(seed)

    def __len__(self):
        return math.ceil(len(self.labels) / self.batch_size)

    def __iter__(self):
        n = len(self.labels)
        order = torch.randperm(n, generator=self.generator) if self.shuffle else torch.arange(n)
        for start in range(0, n, self.batch_size):
            cpu_ids = order[start:start + self.batch_size]
            ids = cpu_ids.to(self.images.device)
            yield (self.images[ids].to(torch.float32).div_(255), self.labels[ids],
                   [self.sample_ids[i] for i in cpu_ids.tolist()])


def digest_file(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def prepare_tensors(scope, manifest, config, split, manifest_hash, device):
    rows = manifest[manifest.split == split].reset_index(drop=True)
    signature = json.dumps({k: config[k] for k in ('image_size', 'channels', 'crop_margin')}, sort_keys=True)
    key = hashlib.sha256((manifest_hash + signature + split).encode()).hexdigest()[:20]
    cache_dir = ROOT / 'data/bird_drone_v5/tensor_cache'
    cache_dir.mkdir(exist_ok=True)
    path = cache_dir / f'{split}_{key}.pt'
    if path.exists():
        cached = torch.load(path, map_location='cpu', weights_only=True)
        if cached['manifest_sha256'] != manifest_hash or cached['sample_ids'] != rows.sample_id.tolist():
            raise ValueError('Tensor cache does not match the fixed manifest')
        images, labels = cached['images'], cached['labels']
    else:
        dataset = scope['BirdDroneDataset'](rows, ROOT / 'data/bird_drone_v5/raw',
                    config['image_size'], config['channels'], config['crop_margin'], cache_limit_mb=16)
        images = torch.empty(len(rows), config['channels'], config['image_size'], config['image_size'],
                             dtype=torch.uint8)
        for i in range(len(rows)):
            dataset[i]
            images[i].copy_(dataset.cache[i])
            if (i + 1) % 10000 == 0:
                print(f'Cache {split}: {i + 1}/{len(rows)}', flush=True)
        labels = torch.tensor(rows.label.to_numpy(), dtype=torch.long)
        torch.save({'images': images, 'labels': labels, 'sample_ids': rows.sample_id.tolist(),
                    'manifest_sha256': manifest_hash}, path)
    # 与既有清单、像素预处理保持一致；缓存只是减少重复 JPEG 解码。
    if not torch.equal(labels, torch.tensor(rows.label.to_numpy(), dtype=torch.long)):
        raise ValueError('Cached labels changed')
    print(f'{split}: {len(rows)} targets ready', flush=True)
    return images.to(device), labels.to(device), rows.sample_id.tolist()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_plot(history, path, test=False):
    frame = pd.DataFrame(history)
    specs = [('accuracy_train_val.png', 'Accuracy', [('train_acc', 'Train'), ('val_acc', 'Validation')]),
             ('loss_train_val.png', 'Cross-entropy loss', [('train_loss', 'Train'), ('val_loss', 'Validation')])]
    if test:
        specs.append(('accuracy_test1_test2.png', 'Accuracy', [('test1_acc', 'Test1: ms response'),
                      ('test2_acc', 'Test2: raw / us approximation')]))
    for filename, ylabel, series in specs:
        fig, ax = plt.subplots(figsize=(8, 5))
        for column, label in series:
            ax.plot(frame.epoch, frame[column], marker='o', markersize=4, label=label)
        ax.set(xlabel='Epoch (0 = before training)', ylabel=ylabel)
        if ylabel == 'Accuracy':
            ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(path / filename, dpi=160)
        plt.close(fig)


def explore(scope, base_config, manifest, manifest_hash, device, destination, trial=None):
    train = prepare_tensors(scope, manifest, base_config, 'train', manifest_hash, device)
    val = prepare_tensors(scope, manifest, base_config, 'val', manifest_hash, device)
    # 候选列表在训练开始前固定；全部保留，不依据 test 选择。
    candidates = [
        ('two_layer_lr1e-4', [8, 16], 32, 1e-4),
        ('two_layer_lr3e-5', [8, 16], 32, 3e-5),
        ('three_layer_lr3e-5', [8, 16, 32], 64, 3e-5),
    ]
    if trial is not None:
        extra = ('three_layer_medium_lr1e-4', [16, 32, 64], 64, 1e-4)
        choices = {item[0]: item for item in candidates + [extra]}
        if trial not in choices:
            raise ValueError(f'Unknown trial: {trial}; choices: {list(choices)}')
        candidates = [choices[trial]]
    (destination / 'trial_plan.json').write_text(json.dumps(candidates, indent=2), encoding='utf-8')
    summary = []
    for name, widths, hidden, lr in candidates:
        config = dict(base_config, model_widths=widths, hidden_dim=hidden, dropout=0.2,
                      batch_size=128, learning_rate=lr, epochs=16, prepared_run=str(BASE),
                      batch_backend='uint8_tensor_batches')
        path = destination / name
        path.mkdir(exist_ok=False)
        (path / 'checkpoints').mkdir()
        (path / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
        seed_everything(config['seed'])
        model = scope['build_model'](config).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()
        train_loader = TensorBatches(*train, 128, shuffle=True, seed=config['seed'])
        train_eval = TensorBatches(*train, 256)
        val_loader = TensorBatches(*val, 256)
        history = []
        best_loss = float('inf')
        print(f'TRIAL {name}: {sum(p.numel() for p in model.parameters())} parameters', flush=True)
        for epoch in range(config['epochs'] + 1):
            if epoch:
                scope['train_one_epoch'](model, train_loader, optimizer, criterion, device)
            train_metrics = scope['evaluate'](model, train_eval, criterion, device)
            val_metrics = scope['evaluate'](model, val_loader, criterion, device)
            row = {'epoch': epoch, 'train_loss': train_metrics['loss'], 'train_acc': train_metrics['acc'],
                   'val_loss': val_metrics['loss'], 'val_acc': val_metrics['acc']}
            history.append(row)
            pd.DataFrame(history).to_csv(path / 'history_train_val.csv', index=False)
            state = {'epoch': epoch, 'config': config, 'model_state': model.state_dict(),
                     'class_names': CLASS_NAMES, 'metrics': row, 'manifest_sha256': manifest_hash}
            torch.save(state, path / 'checkpoints' / f'epoch_{epoch:03d}.pt')
            if epoch and row['val_loss'] < best_loss:
                best_loss = row['val_loss']
                torch.save(state, path / 'checkpoints' / 'best_val.pt')
            print(f"{name} epoch {epoch:02d}/{config['epochs']}: "
                  f"train={row['train_acc']:.4f} val={row['val_acc']:.4f} "
                  f"val_loss={row['val_loss']:.4f}", flush=True)
        save_plot(history, path)
        frame = pd.DataFrame(history)
        tail = frame.tail(4)
        summary.append({'name': name, 'parameters': sum(p.numel() for p in model.parameters()),
                        'epoch1_train_acc': history[1]['train_acc'], 'epoch4_train_acc': history[4]['train_acc'],
                        'last4_train_range': float(tail.train_acc.max() - tail.train_acc.min()),
                        'last4_val_mean': float(tail.val_acc.mean()), 'best_val_loss': best_loss})
        pd.DataFrame(summary).to_csv(destination / 'trial_summary.csv', index=False)
        del model, optimizer
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for item in summary:
        frame = pd.read_csv(destination / item['name'] / 'history_train_val.csv')
        for ax, column in zip(axes, ['train_acc', 'val_acc']):
            ax.plot(frame.epoch, frame[column], marker='.', label=item['name'])
            ax.set(xlabel='Epoch (0 = before training)', ylabel=column, ylim=(0, 1))
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(destination / 'comparison.png', dpi=160); plt.close(fig)


def select_trial(scope, manifest, manifest_hash, device, destination, selected):
    path = destination / selected
    config = json.loads((path / 'config.json').read_text())
    test = prepare_tensors(scope, manifest, config, 'test', manifest_hash, device)
    loader = TensorBatches(*test, config['batch_size'])
    response = scope['load_response'](ROOT / 'h_ms.csv', 't_ms', 'h_pA_per_ms', 1.)
    kernel = scope['build_spatial_kernel'](response, config['image_size'], config['total_move_time_ms'])
    frame = pd.read_csv(path / 'history_train_val.csv')
    model = scope['build_model'](config).to(device)
    for i, row in frame.iterrows():
        checkpoint = torch.load(path / 'checkpoints' / f'epoch_{int(row.epoch):03d}.pt',
                                map_location=device, weights_only=True)
        if checkpoint['manifest_sha256'] != manifest_hash:
            raise ValueError('Checkpoint manifest mismatch')
        model.load_state_dict(checkpoint['model_state'])
        metrics = scope['evaluate_paired_test'](model, loader, nn.CrossEntropyLoss(), device, kernel)
        for name, values in metrics.items():
            for key, value in values.items():
                frame.loc[i, f'{name}_{key}'] = value
    frame.to_csv(path / 'history.csv', index=False)
    save_plot(frame.to_dict('records'), path, test=True)
    (destination / 'selected.json').write_text(json.dumps({'selected': selected,
        'selection_data': 'train/val only; tests evaluated after configuration selection',
        'manifest_sha256': manifest_hash}, indent=2), encoding='utf-8')
    print('Selected trial test curves saved:', path, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path)
    parser.add_argument('--select')
    parser.add_argument('--trial', help='Run one named candidate, including three_layer_medium_lr1e-4')
    args = parser.parse_args()
    if args.select and (args.output is None or args.trial is not None):
        parser.error('--select requires --output and cannot be combined with --trial')
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    scope = notebook_functions()
    scope['warnings'] = __import__('warnings')
    config = json.loads((BASE / 'config.json').read_text())
    manifest = pd.read_csv(BASE / 'manifest.csv')
    manifest_hash = digest_file(BASE / 'manifest.csv')
    input_hashes = {str(p): digest_file(p) for p in [BASE / 'manifest.csv', ROOT / 'h_ms.csv', ROOT / 'h_us.csv']}
    destination = args.output or ROOT / 'data/bird_drone_v5/tuning' / datetime.now().strftime('%Y%m%d_%H%M%S')
    destination.mkdir(parents=True, exist_ok=bool(args.select))
    print('Output:', destination, '| Device:', device, flush=True)
    if args.select:
        select_trial(scope, manifest, manifest_hash, device, destination, args.select)
    else:
        (destination / 'fixed_inputs.json').write_text(json.dumps(input_hashes, indent=2), encoding='utf-8')
        explore(scope, config, manifest, manifest_hash, device, destination, args.trial)
    assert all(digest_file(p) == digest for p, digest in input_hashes.items()), 'Fixed inputs changed'
    print('Fixed inputs unchanged; complete.', flush=True)


if __name__ == '__main__':
    main()
