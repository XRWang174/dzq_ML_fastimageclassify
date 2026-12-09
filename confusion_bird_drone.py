"""从既有实验权重导出指定轮次的 test1/test2 混淆矩阵，不重新训练。"""
from pathlib import Path
import argparse
import ast
import json

import torch  # 本机需先加载 torch。
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tune_bird_drone as shared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path,
                        default=Path('data/bird_drone_v5/runs/20260927_194803_871711'))
    parser.add_argument('--epochs', nargs='+', type=int, default=[1, 10, 61])
    parser.add_argument('--notebook', type=Path, help='该实验对应的模型和预处理定义；默认使用运行目录中的唯一 notebook，排除恢复前备份')
    args = parser.parse_args()
    run = args.run.resolve()
    if args.notebook:
        notebook_path = args.notebook.resolve()
    else:
        notebooks = [p for p in run.glob('*.ipynb') if not p.name.startswith('main-before-restore-')]
        if len(notebooks) != 1:
            parser.error('运行目录中没有唯一的实验 notebook，请用 --notebook 指定。')
        notebook_path = notebooks[0]

    # 使用本次实验留存的定义，避免主 notebook 后续改模型时影响旧权重评估。
    scope = dict(vars(shared))
    notebook = json.loads(notebook_path.read_text(encoding='utf-8'))
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            nodes = ast.parse(''.join(cell['source'])).body
            definitions = [n for n in nodes if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
            exec(compile(ast.Module(body=definitions, type_ignores=[]), str(notebook_path), 'exec'), scope)

    config = json.loads((run / 'config.json').read_text(encoding='utf-8'))
    manifest = pd.read_csv(run / 'manifest.csv')
    manifest_hash = shared.digest_file(run / 'manifest.csv')
    history = pd.read_csv(run / 'history.csv').set_index('epoch')
    checkpoints = [run / 'checkpoints' / f'epoch_{epoch:03d}.pt' for epoch in args.epochs]
    for epoch, path in zip(args.epochs, checkpoints):
        if epoch not in history.index or not path.is_file():
            parser.error(f'缺少 epoch {epoch} 的权重或指标。')
    protected = [run / name for name in ('manifest.csv', 'history.csv', 'config.json',
                 'response_kernels.npz', 'h_ms.csv', 'h_us.csv')] + checkpoints
    hashes = {str(p): shared.digest_file(p) for p in protected}
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    payload = shared.prepare_tensors(scope, manifest, config, 'test', manifest_hash, device)
    loader = shared.TensorBatches(*payload, config['batch_size'])
    with np.load(run / 'response_kernels.npz') as kernels:
        kernel = torch.from_numpy(kernels['ms'].copy())
    model = scope['build_model'](config).to(device)
    labels = ['bird', 'drone']
    expected = manifest.loc[manifest.split == 'test', ['sample_id', 'label']].reset_index(drop=True)
    summary = []

    for epoch, path in zip(args.epochs, checkpoints):
        state = torch.load(path, map_location=device, weights_only=True)
        if state['manifest_sha256'] != manifest_hash or state['class_names'] != labels:
            raise ValueError('权重的数据清单或类别顺序与实验不一致。')
        if state['epoch'] != epoch or state['config'] != config:
            raise ValueError('权重轮次或实验配置不一致。')
        model.load_state_dict(state['model_state'])
        results = []
        for name, response in [('test1', kernel), ('test2', None)]:
            metrics, predictions = scope['evaluate'](
                model, loader, torch.nn.CrossEntropyLoss(), device,
                kernel=response, collect_predictions=True)
            assert predictions.sample_id.tolist() == expected.sample_id.tolist()
            assert predictions.label.tolist() == expected.label.tolist()
            matrix = np.zeros((2, 2), dtype=np.int64)
            np.add.at(matrix, (predictions.label.to_numpy(), predictions.prediction.to_numpy()), 1)
            assert matrix.sum() == len(expected)
            assert np.array_equal(matrix.sum(axis=1), np.bincount(expected.label, minlength=2))
            assert abs(matrix.trace() / matrix.sum() - history.loc[epoch, f'{name}_acc']) < 1e-12
            assert abs(metrics['loss'] - history.loc[epoch, f'{name}_loss']) < 1e-6
            results.append((name, matrix, metrics))

        fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout='constrained')
        for ax, (name, matrix, metrics) in zip(axes, results):
            row_percent = matrix / matrix.sum(axis=1, keepdims=True) * 100
            im = ax.imshow(row_percent, cmap='Blues', vmin=0, vmax=100)
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f'{matrix[i, j]}\n({row_percent[i, j]:.1f}%)',
                            ha='center', va='center', fontsize=13,
                            color='white' if row_percent[i, j] > 55 else 'black')
            title = 'Test1: ms response' if name == 'test1' else 'Test2: raw'
            ax.set(title=f'{title}\nAccuracy: {metrics["acc"]:.2%}',
                   xlabel='Predicted class', ylabel='True class',
                   xticks=[0, 1], yticks=[0, 1], xticklabels=labels, yticklabels=labels)
            table = pd.DataFrame(matrix, index=labels, columns=['pred_bird', 'pred_drone'])
            table.to_csv(run / f'confusion_epoch_{epoch:03d}_{name}.csv', index_label='true_class')
            summary.append({'epoch': epoch, 'dataset': name, 'accuracy': metrics['acc'],
                            'loss': metrics['loss'], 'counts': matrix.tolist()})
            print(f'Epoch {epoch:03d} {name}: {matrix.tolist()}, accuracy={metrics["acc"]:.6f}', flush=True)
        fig.suptitle(f'Epoch {epoch} | Confusion matrices (count and row percentage)')
        fig.colorbar(im, ax=axes, label='Percentage within true class (%)', shrink=0.85)
        fig.savefig(run / f'confusion_epoch_{epoch:03d}.png', dpi=180)
        plt.close(fig)

    assert all(shared.digest_file(p) == digest for p, digest in hashes.items())
    (run / 'confusion_summary.json').write_text(json.dumps({
        'rows': 'true class', 'columns': 'predicted class', 'class_order': labels,
        'notebook': str(notebook_path), 'input_sha256': hashes, 'results': summary,
        'validation': 'All sample IDs, labels, class totals and historical metrics matched.'
    }, indent=2), encoding='utf-8')
    print('Saved confusion matrices:', run, flush=True)


if __name__ == '__main__':
    main()
