"""테스트셋 평가. 실험별·시드별 지표, Bicubic 기준, 파라미터 수, 추론 시간을 CSV로 저장한다.
예) python eval.py --exps baseline sobel fft_naive fft_weighted combined"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from src.data import load_eval_set
from src.metrics import evaluate_pair, to_numpy
from src.model import SRCNN, count_params


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--exps', nargs='+', required=True)
    p.add_argument('--seeds', nargs='+', type=int, default=[42, 123, 777])
    p.add_argument('--runs', default='/content/drive/MyDrive/SR_project/runs')
    p.add_argument('--tests', nargs='+', default=['/content/data/Set5', '/content/data/Set14'])
    p.add_argument('--out', default='results')
    p.add_argument('--scale', type=int, default=4)
    p.add_argument('--save_seed', type=int, default=42, help='이 시드의 SR 영상을 PNG로 저장')
    return p.parse_args()


def save_png(t, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray((to_numpy(t) * 255).round().astype(np.uint8)).save(path)


@torch.no_grad()
def infer_ms(model, lr, device, n=100):
    lr = lr[None].to(device)
    for _ in range(10):
        model(lr)
    if device == 'cuda':
        torch.cuda.synchronize()
    t = time.time()
    for _ in range(n):
        model(lr)
    if device == 'cuda':
        torch.cuda.synchronize()
    return (time.time() - t) / n * 1000


@torch.no_grad()
def main():
    a = get_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tests = {os.path.basename(d.rstrip('/')): load_eval_set(d, a.scale) for d in a.tests}
    rows, cost = [], []
    for tname, items in tests.items():           # Bicubic 기준
        for name, lr, hr in items:
            sr = F.interpolate(lr[None], scale_factor=a.scale, mode='bicubic', align_corners=False)[0]
            rows.append({'set': tname, 'image': name, 'exp': 'bicubic', 'seed': 0,
                         **evaluate_pair(sr, hr, a.scale)})
            save_png(sr, f'{a.out}/sr/{tname}/bicubic/{name}.png')
            save_png(hr, f'{a.out}/sr/{tname}/hr/{name}.png')
    for exp in a.exps:
        for seed in a.seeds:
            ckpt = os.path.join(a.runs, exp, f'seed{seed}', 'best.pth')
            if not os.path.exists(ckpt):
                print(f'[warn] 없음: {ckpt}')
                continue
            model = SRCNN(a.scale).to(device).eval()
            model.load_state_dict(torch.load(ckpt, map_location=device))
            for tname, items in tests.items():
                for name, lr, hr in items:
                    sr = model(lr[None].to(device))[0].clamp(0, 1).cpu()
                    rows.append({'set': tname, 'image': name, 'exp': exp, 'seed': seed,
                                 **evaluate_pair(sr, hr, a.scale)})
                    if seed == a.save_seed:
                        save_png(sr, f'{a.out}/sr/{tname}/{exp}/{name}.png')
            first_lr = next(iter(tests.values()))[0][1]
            summ = json.load(open(os.path.join(a.runs, exp, f'seed{seed}', 'summary.json')))
            cost.append({'exp': exp, 'seed': seed, 'params': count_params(model),
                         'infer_ms': infer_ms(model, first_lr, device), 'train_min': summ['minutes']})
            print(f'[eval] {exp} seed{seed} 완료')

    os.makedirs(a.out, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(f'{a.out}/per_image.csv', index=False)
    metrics = [c for c in df.columns if c not in ('set', 'image', 'exp', 'seed')]
    per_seed = df.groupby(['set', 'exp', 'seed'])[metrics].mean().reset_index()
    summary = per_seed.groupby(['set', 'exp'])[metrics].agg(['mean', 'std']).round(4)
    summary.to_csv(f'{a.out}/summary.csv')
    per_seed.to_csv(f'{a.out}/per_seed.csv', index=False)
    pd.DataFrame(cost).to_csv(f'{a.out}/cost.csv', index=False)
    with pd.option_context('display.width', 200, 'display.max_columns', 20):
        print(summary[['psnr', 'ssim', 'edge_psnr']])


if __name__ == '__main__':
    main()
