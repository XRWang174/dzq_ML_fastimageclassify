"""固定既有模型，扫描 test1 平移一个输入画幅所需时间，不训练或改动样本。"""
from pathlib import Path
import argparse
import ast
import json
import warnings

import torch  # Windows 下先加载 torch，再加载其他数值库。
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
import tune_bird_drone as shared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path,
                        default=Path('data/bird_drone_v5/runs/20260927_194803_871711'))
    parser.add_argument('--epoch', type=int, default=61)
    parser.add_argument('--times-ms', nargs='+', type=float, default=list(range(100, 49, -5)))
    parser.add_argument('--notebook', type=Path)
    parser.add_argument('--output-stem', help='输出文件名（不含扩展名），用于保留不同扫描范围的结果')
    parser.add_argument('--by-class', action='store_true', help='同图显示鸟召回率、无人机召回率和总体准确率')
    args = parser.parse_args()
    if not args.times_ms or any(not np.isfinite(t) or t <= 0 for t in args.times_ms):
        parser.error('运动总耗时必须为有限正数。')
    if len(set(args.times_ms)) != len(args.times_ms):
        parser.error('运动总耗时不能重复。')
    if args.output_stem and (Path(args.output_stem).name != args.output_stem or
                             args.output_stem in ('.', '..')):
        parser.error('--output-stem 必须是文件名，不能包含目录。')
    run = args.run.resolve()
    if args.notebook:
        notebook_path = args.notebook.resolve()
    else:
        candidates = [p for p in run.glob('*.ipynb') if not p.name.startswith('main-before-restore-')]
        if len(candidates) != 1:
            parser.error('请用 --notebook 指定本次实验的模型定义。')
        notebook_path = candidates[0]
    checkpoint_path = run / 'checkpoints' / f'epoch_{args.epoch:03d}.pt'
    protected = [run / name for name in ('config.json', 'manifest.csv', 'history.csv',
                 'h_ms.csv', 'h_us.csv', 'response_kernels.npz')] + [checkpoint_path, notebook_path]
    hashes = {str(p): shared.digest_file(p) for p in protected}
    config = json.loads((run / 'config.json').read_text(encoding='utf-8'))
    scope = dict(vars(shared), warnings=warnings)
    notebook = json.loads(notebook_path.read_text(encoding='utf-8'))
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            nodes = ast.parse(''.join(cell['source'])).body
            definitions = [n for n in nodes if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
            exec(compile(ast.Module(body=definitions, type_ignores=[]), str(notebook_path), 'exec'), scope)

    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    manifest_hash = hashes[str(run / 'manifest.csv')]
    if (state['epoch'] != args.epoch or state['config'] != config or
            state['manifest_sha256'] != manifest_hash or state['class_names'] != ['bird', 'drone']):
        raise ValueError('模型权重与实验配置、类别或数据清单不一致。')
    manifest = pd.read_csv(run / 'manifest.csv')
    expected = manifest.loc[manifest.split == 'test', ['sample_id', 'label']].reset_index(drop=True)
    payload = shared.prepare_tensors(scope, manifest, config, 'test', manifest_hash, device)
    loader = shared.TensorBatches(*payload, config['batch_size'])
    model = scope['build_model'](config).to(device)
    model.load_state_dict(state['model_state'])
    response = scope['load_response'](run / 'h_ms.csv', 't_ms', 'h_pA_per_ms', 1.0)
    history = pd.read_csv(run / 'history.csv').set_index('epoch')
    baseline = history.loc[args.epoch]
    with np.load(run / 'response_kernels.npz') as saved:
        baseline_kernel = torch.from_numpy(saved['ms'].copy())
    rebuilt = scope['build_spatial_kernel'](response, config['image_size'], config['total_move_time_ms'])
    assert torch.equal(rebuilt, baseline_kernel), '旧运动条件的响应核未能复现'
    rows = []
    for total_ms in args.times_ms:
        # 每个时间都从同一批原始图像独立退化，绝不在已模糊图片上追加模糊。
        kernel = scope['build_spatial_kernel'](response, config['image_size'], total_ms)
        assert torch.isfinite(kernel).all() and (kernel >= 0).all()
        assert abs(kernel.sum().item() - 1) < 1e-6
        metrics, predictions = scope['evaluate'](
            model, loader, torch.nn.CrossEntropyLoss(), device,
            kernel=kernel, collect_predictions=True)
        assert predictions.sample_id.tolist() == expected.sample_id.tolist()
        assert predictions.label.tolist() == expected.label.tolist()
        correct = int((predictions.prediction == predictions.label).sum())
        assert correct / len(expected) == metrics['acc']
        class_metrics = {}
        for label, name in enumerate(state['class_names']):
            subset = predictions.loc[predictions.label == label]
            if subset.empty:
                raise ValueError(f'测试集缺少 {name} 样本')
            class_correct = int((subset.prediction == label).sum())
            class_metrics.update({f'{name}_recall': class_correct / len(subset),
                                  f'{name}_correct': class_correct, f'{name}_total': len(subset)})
        assert class_metrics['bird_correct'] + class_metrics['drone_correct'] == correct
        assert class_metrics['bird_total'] + class_metrics['drone_total'] == len(expected)
        if total_ms == config['total_move_time_ms']:
            assert abs(metrics['acc'] - baseline.test1_acc) < 1e-12
            assert abs(metrics['loss'] - baseline.test1_loss) < 1e-6
        rows.append({'epoch': args.epoch, 'total_move_time_ms': total_ms,
                     'speed_px_per_ms': config['image_size'] / total_ms,
                     'test1_acc': metrics['acc'], 'test1_loss': metrics['loss'],
                     'correct': correct, 'total': len(expected), 'kernel_length': len(kernel),
                     **class_metrics})
        print(f'{total_ms:g} ms: overall={metrics["acc"]:.4%}, '
              f'bird={class_metrics["bird_recall"]:.4%}, drone={class_metrics["drone_recall"]:.4%}', flush=True)

    assert all(torch.equal(value, state['model_state'][key]) for key, value in model.state_dict().items())
    assert all(shared.digest_file(p) == digest for p, digest in hashes.items())
    stem = args.output_stem or (f'motion_time_accuracy_epoch_{args.epoch:03d}' +
                               ('_by_class' if args.by_class else ''))
    frame = pd.DataFrame(rows)
    frame.to_csv(run / f'{stem}.csv', index=False)
    plotted = frame.sort_values('total_move_time_ms')
    fig, ax = plt.subplots(figsize=(max(9, len(rows) * 0.6), 5.5), layout='constrained')
    ax.plot(plotted.total_move_time_ms, plotted.test1_acc, marker='o', color='#2463a6', linewidth=2,
            label=f'Overall accuracy (n={len(expected)})')
    if args.by_class:
        ax.plot(plotted.total_move_time_ms, plotted.bird_recall, marker='^', color='#d87818',
                linewidth=2, label=f'Bird recall (n={int(frame.bird_total.iloc[0])})')
        ax.plot(plotted.total_move_time_ms, plotted.drone_recall, marker='s', color='#18866a',
                linewidth=2, label=f'Drone recall (n={int(frame.drone_total.iloc[0])})')
        ax.legend(loc='best')
    else:
        for row in plotted.itertuples():
            ax.annotate(f'{row.test1_acc:.2%}', (row.total_move_time_ms, row.test1_acc),
                        xytext=(0, 10), textcoords='offset points', ha='center', fontsize=9)
    ax.set(title=f'Test1 accuracy vs. motion time | Epoch {args.epoch}',
           xlabel=f'Time to move one image width ({config["image_size"]} px), ms',
           ylabel='Recognition rate' if args.by_class else 'Test1 accuracy',
           ylim=(0, 1), xticks=plotted.total_move_time_ms)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    if len(rows) > 12:
        ax.tick_params(axis='x', labelsize=9, rotation=45)
    ax.grid(alpha=0.25)
    fig.savefig(run / f'{stem}.png', dpi=180)
    plt.close(fig)
    metadata = {'epoch': args.epoch, 'times_ms': args.times_ms,
                'definition': 'Uniform rightward motion across one final input image width; longer time means slower motion.',
                'response': 'Run-local h_ms.csv; full measured support, unit-sum spatial kernel, right replicate padding.',
                'response_support_end_ms': float(response['t_ms'][-1]),
                'response_beyond_support': 'Zero impulse response; this cutoff is a delay, not the total motion duration.',
                'class_metric': 'Recall: correctly predicted class samples / true samples of that class.',
                'overall_metric': 'Sample-weighted accuracy, not the unweighted mean of class recalls.',
                'by_class_plot': args.by_class,
                'test2': 'Unchanged; not rescanned.', 'input_sha256': hashes,
                'baseline_total_move_time_ms': config['total_move_time_ms'],
                'baseline_test1_acc': float(baseline.test1_acc),
                'baseline_evaluated': config['total_move_time_ms'] in args.times_ms,
                'verification': 'Sample IDs, labels, weights and input files unchanged; baseline kernel reproduced.',
                'results': rows}
    (run / f'{stem}.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    # 回读导出文件，验证行序、样本总数和正确数，浮点按 round-trip 精度读取。
    restored = pd.read_csv(run / f'{stem}.csv', float_precision='round_trip')
    assert restored.total_move_time_ms.tolist() == args.times_ms
    assert np.array_equal(restored.test1_acc.to_numpy(), frame.test1_acc.to_numpy())
    assert np.array_equal(restored.correct.to_numpy(), frame.correct.to_numpy())
    for name in state['class_names']:
        assert np.array_equal(restored[f'{name}_recall'].to_numpy(), frame[f'{name}_recall'].to_numpy())
    weighted = (frame.bird_recall * frame.bird_total + frame.drone_recall * frame.drone_total) / frame.total
    assert np.allclose(weighted, frame.test1_acc, rtol=0, atol=1e-15)
    print('Saved:', run / f'{stem}.png', flush=True)


if __name__ == '__main__':
    main()
