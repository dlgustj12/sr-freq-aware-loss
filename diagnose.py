"""Phase 0 진단: 베이스라인이 에지·고주파에서 실패하는지 데이터로 확인한다.
예) python diagnose.py --ckpt /content/drive/MyDrive/SR_project/runs/baseline/seed42/best.pth"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.data import load_eval_set
from src.losses import naive_fft_loss, freq_loss
from src.metrics import (band_stats, edge_mask, evaluate_pair, radial_profile, rgb_to_y, shave,
                         to_numpy)
from src.model import SRCNN


def parseval_check(pairs):
    """D5: 픽셀 MSE = 복소 FFT MSE(alpha=0), 크기 FFT MSE <= 픽셀 MSE 인지 확인."""
    rows = []
    for name, sr, hr in pairs:
        rows.append({'case': name,
                     'pixel_mse': F.mse_loss(sr, hr).item(),
                     'fft_mse_alpha0': freq_loss(sr, hr, alpha=0.0).item(),
                     'magnitude_fft_mse': naive_fft_loss(sr, hr).item()})
    return pd.DataFrame(rows)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--data', default='/content/data/DIV2K_val10')
    p.add_argument('--out', default='results/diagnosis')
    p.add_argument('--scale', type=int, default=4)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = SRCNN(a.scale).to(device).eval()
    model.load_state_dict(torch.load(a.ckpt, map_location=device))
    items = load_eval_set(a.data, a.scale)

    rows, profiles, pairs = [], {'HR': [], 'Bicubic': [], 'SRCNN': []}, []
    grid = np.linspace(0.01, 0.7, 60)
    for i, (name, lr, hr) in enumerate(items):
        bic = F.interpolate(lr[None], scale_factor=a.scale, mode='bicubic', align_corners=False)[0]
        sr = model(lr[None].to(device))[0].clamp(0, 1).cpu()
        if i < 3:
            pairs.append((f'{name}_srcnn', sr[None], hr[None]))
        for method, img in (('Bicubic', bic), ('SRCNN', sr)):
            m = evaluate_pair(img, hr, a.scale)
            m['edge_flat_mse_ratio'] = 10 ** ((m['flat_psnr'] - m['edge_psnr']) / 10)
            rows.append({'image': name, 'method': method, **m})
        for key, img in (('HR', hr), ('Bicubic', bic), ('SRCNN', sr)):
            f, pw = radial_profile(shave(rgb_to_y(to_numpy(img)), a.scale))
            profiles[key].append(np.interp(grid, f, pw))
        if i == 0:   # D1: 오차 맵 + 에지 겹치기 (가운데 384x384)
            hy, sy = rgb_to_y(to_numpy(hr)), rgb_to_y(to_numpy(sr))
            h, w = hy.shape
            cy, cx = h // 2 - 192, w // 2 - 192
            crop = lambda z: z[cy:cy + 384, cx:cx + 384]
            err, mask = crop(np.abs(sy - hy)), crop(edge_mask(hy))
            fig, ax = plt.subplots(1, 3, figsize=(13, 4.5))
            ax[0].imshow(crop(to_numpy(hr))); ax[0].set_title('HR')
            im = ax[1].imshow(err, cmap='inferno', vmin=0, vmax=40); ax[1].set_title('|SRCNN - HR| (Y)')
            plt.colorbar(im, ax=ax[1], fraction=0.046)
            ax[2].imshow(err, cmap='gray', vmin=0, vmax=40)
            ax[2].imshow(np.ma.masked_where(~mask, mask), cmap='autumn', alpha=0.5)
            ax[2].set_title('error + Canny edges (orange)')
            for x in ax: x.axis('off')
            plt.tight_layout(); plt.savefig(f'{a.out}/d1_error_map.png', dpi=150); plt.close()

    df = pd.DataFrame(rows)
    df.to_csv(f'{a.out}/diagnosis.csv', index=False)
    mean = df.groupby('method').mean(numeric_only=True)
    print(mean[['psnr', 'edge_psnr', 'flat_psnr', 'edge_flat_mse_ratio']].round(3))

    # D3: 방사형 파워 스펙트럼
    plt.figure(figsize=(6, 4.2))
    for key, style in (('HR', 'k-'), ('Bicubic', 'b--'), ('SRCNN', 'r-')):
        plt.semilogy(grid, np.mean(profiles[key], axis=0), style, label=key)
    plt.xlabel('spatial frequency (cycles/pixel)'); plt.ylabel('mean power (log)')
    plt.title('Radial power spectrum'); plt.legend(); plt.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(f'{a.out}/d3_spectrum.png', dpi=150); plt.close()

    # D4: 대역별 오차 — 절대 비중 vs 상대 오차
    s = mean.loc['SRCNN']
    bands = ['low', 'mid', 'high']
    x = np.arange(3)
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.bar(x - 0.2, [s[f'errshare_{b}'] for b in bands], 0.4, label='share of total MSE')
    ax.bar(x + 0.2, [s[f'relerr_{b}'] for b in bands], 0.4, label='relative error (err / HR energy)')
    ax.set_xticks(x); ax.set_xticklabels(['low', 'mid', 'high']); ax.set_ylim(0, 1)
    ax.set_title('SRCNN error by frequency band'); ax.legend()
    plt.tight_layout(); plt.savefig(f'{a.out}/d4_bands.png', dpi=150); plt.close()

    # D5: Parseval 검증
    torch.manual_seed(0)
    pairs.append(('random_tensor', torch.rand(2, 3, 96, 96), torch.rand(2, 3, 96, 96)))
    pv = parseval_check(pairs)
    pv.to_csv(f'{a.out}/d5_parseval.csv', index=False)
    print(pv.to_string(index=False))


if __name__ == '__main__':
    main()
