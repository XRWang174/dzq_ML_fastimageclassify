"""导出鸟和无人机原图、分类输入及不同运动耗时的响应模糊样图。"""
from pathlib import Path
import argparse
import ast
import json
import shutil
import warnings

import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import tune_bird_drone as shared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path,
                        default=Path('data/bird_drone_v5/runs/20260927_194803_871711'))
    parser.add_argument('--bird-id', default='Dataset/test/images/BT (210).jpg#0')
    parser.add_argument('--drone-id', default='Dataset/test/images/DT (374).jpg#0')
    parser.add_argument('--times-ms', nargs='+', type=float, default=list(range(50, 1001, 50)))
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    if not args.times_ms or len(set(args.times_ms)) != len(args.times_ms) or any(
            not np.isfinite(t) or t <= 0 for t in args.times_ms):
        parser.error('耗时必须是互不重复的有限正数。')
    run = args.run.resolve()
    out = args.output_dir or run / 'motion_examples_50_1000ms'
    out.mkdir(parents=True, exist_ok=True)
    notebooks = [p for p in run.glob('*.ipynb') if not p.name.startswith('main-before-restore-')]
    if len(notebooks) != 1:
        parser.error('运行目录中必须保留唯一的实验 notebook。')
    scope = dict(vars(shared), warnings=warnings)
    notebook = json.loads(notebooks[0].read_text(encoding='utf-8'))
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            defs = [n for n in ast.parse(''.join(cell['source'])).body
                    if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
            exec(compile(ast.Module(body=defs, type_ignores=[]), str(notebooks[0]), 'exec'), scope)
    config = json.loads((run / 'config.json').read_text(encoding='utf-8'))
    manifest = pd.read_csv(run / 'manifest.csv')
    selected = manifest.set_index('sample_id', drop=False).loc[[args.bird_id, args.drone_id]].reset_index(drop=True)
    assert selected.split.tolist() == ['test', 'test']
    assert selected.label.tolist() == [0, 1]
    sources = [shared.ROOT / 'data/bird_drone_v5/raw' / relative for relative in selected.image]
    protected = sources + [run / name for name in ('manifest.csv', 'h_ms.csv', 'config.json', 'response_kernels.npz')]
    hashes = {str(p): shared.digest_file(p) for p in protected}
    torch.set_num_threads(4)
    dataset = scope['BirdDroneDataset'](selected, shared.ROOT / 'data/bird_drone_v5/raw',
                config['image_size'], config['channels'], config['crop_margin'])
    raw = torch.stack([dataset[i][0] for i in range(2)])
    before = raw.clone()
    response = scope['load_response'](run / 'h_ms.csv', 't_ms', 'h_pA_per_ms', 1.)
    assert abs(response['t_ms'][-1] - 100) < 1e-9
    with np.load(run / 'response_kernels.npz') as saved:
        assert torch.equal(scope['build_spatial_kernel'](response, config['image_size'], 50.),
                           torch.from_numpy(saved['ms'].copy()))
    variants = [raw]
    for total_ms in args.times_ms:
        kernel = scope['build_spatial_kernel'](response, config['image_size'], total_ms)
        with torch.no_grad():
            blurred = scope['apply_motion_response'](raw, kernel)
        assert torch.isfinite(blurred).all()
        assert blurred.min() >= -1e-6 and blurred.max() <= 1 + 1e-6
        variants.append(blurred)
    assert torch.equal(raw, before)
    labels = ['Original input'] + [f'{t:g} ms' for t in args.times_ms]
    provenance = []
    for i, name in enumerate(['bird', 'drone']):
        shutil.copy2(sources[i], out / f'{name}_source_original.jpg')
        assert shared.digest_file(out / f'{name}_source_original.jpg') == hashes[str(sources[i])]
        columns = min(7, len(variants))
        rows = (len(variants) + columns - 1) // columns
        fig, axes = plt.subplots(rows, columns, figsize=(2.1 * columns, 2.3 * rows), squeeze=False,
                                 layout='constrained')
        filenames = []
        for j, ax in enumerate(axes.flat):
            ax.axis('off')
            if j >= len(variants):
                continue
            array = variants[j][i, 0].cpu().numpy()
            pixels = np.rint(np.clip(array, 0, 1) * 255).astype(np.uint8)
            filename = (f'{name}_input_original.png' if j == 0 else
                        f'{name}_blur_{args.times_ms[j - 1]:g}ms.png')
            Image.fromarray(pixels).save(out / filename)
            with Image.open(out / filename) as check:
                assert check.size == (config['image_size'], config['image_size'])
                assert np.array_equal(np.asarray(check), pixels)
            ax.imshow(pixels, cmap='gray', vmin=0, vmax=255, interpolation='nearest')
            ax.set_title(labels[j], fontsize=12, fontweight='bold' if j == 0 else 'normal')
            filenames.append(filename)
        fig.suptitle(f'{name.capitalize()} | {sources[i].name} | Original input and ms-response blur\n'
                     'Rightward motion; response = 0 after 100 ms delay; fixed grayscale display', fontsize=14)
        fig.savefig(out / f'{name}_motion_comparison.png', dpi=160)
        plt.close(fig)
        provenance.append({'class': name, 'sample_id': selected.iloc[i].sample_id,
                           'source_image': selected.iloc[i].image,
                           'source_original': f'{name}_source_original.jpg', 'panel_images': filenames})
    assert all(shared.digest_file(path) == digest for path, digest in hashes.items())
    (out / 'examples_metadata.json').write_text(json.dumps({
        'times_ms': args.times_ms, 'samples': provenance, 'input_sha256': hashes,
        'selection': 'Visually identifiable flying targets selected from test; not selected by prediction accuracy.',
        'preprocessing': {k: config[k] for k in ('image_size', 'channels', 'crop_margin')},
        'response_cutoff_ms': 100, 'motion': 'Uniform rightward motion across one final input width.',
        'display': 'Fixed grayscale 0..255; nearest display; PNGs quantized from float to uint8 by rounding.',
        'source_original': 'Unmodified source JPEG copied byte for byte.',
        'input_original': 'Target crop, grayscale, resize and replicate padding, without added detector blur.',
        'model': 'No model inference or training needed; identical response transform to the accuracy sweep.'
    }, indent=2), encoding='utf-8')
    print('Saved:', out, flush=True)


if __name__ == '__main__':
    main()
