"""보고서용 그림 생성. eval.py가 저장한 results/sr/ 의 PNG와 runs/ 의 로그를 읽는다.
하위 명령: compare, errmap, spectrum, cases, curves, sweep, weights (python visualize.py -h)"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.metrics import edge_mask, psnr, radial_profile, rgb_to_y, shave

LABEL = {'bicubic': 'Bicubic', 'baseline': 'Baseline', 'sobel': 'Sobel', 'fft_naive': 'Naive FFT',
         'fft_weighted': 'Weighted FFT', 'combined': 'Proposed', 'hr': 'HR',
         'sobel_l10': 'Sobel λ1=10 (post-hoc)'}   # 사후 탐색은 본 Ablation과 구분 표기 (#8)


def load(root, set_, method, image):
    return np.asarray(Image.open(f'{root}/sr/{set_}/{method}/{image}.png').convert('RGB')) / 255.0


def compare(a):
    """같은 위치를 확대한 Before/After 비교 그림."""
    x, y, s = a.box
    n = len(a.methods)
    fig, ax = plt.subplots(2, n, figsize=(2.6 * n, 5.6))
    hr_y = rgb_to_y(load(a.root, a.set, 'hr', a.image))
    for i, m in enumerate(a.methods):
        img = load(a.root, a.set, m, a.image)
        title = LABEL.get(m, m)
        if m != 'hr':
            title += f'\n{psnr(shave(rgb_to_y(img), 4), shave(hr_y, 4)):.2f} dB'
        ax[0, i].imshow(img); ax[0, i].set_title(title, fontsize=10)
        ax[0, i].add_patch(plt.Rectangle((x, y), s, s, fill=False, ec='red', lw=1.5))
        ax[1, i].imshow(img[y:y + s, x:x + s], interpolation='nearest')
        for r in (0, 1):
            ax[r, i].axis('off')
    plt.tight_layout(); plt.savefig(a.save, dpi=170); plt.close()


def errmap(a):
    """두 방법의 오차 맵을 같은 색 범위로 나란히.
    --diff: 첫 방법(기준)의 오차 맵 + 나머지 방법의 오차 변화(방법 오차 - 기준 오차) 맵.
    파랑 = 오차 감소(개선), 빨강 = 오차 증가. 제목에 에지/평탄 영역의 평균 변화를 적는다."""
    hr_y = rgb_to_y(load(a.root, a.set, 'hr', a.image))
    errs = [np.abs(rgb_to_y(load(a.root, a.set, m, a.image)) - hr_y) for m in a.methods]
    fig, ax = plt.subplots(1, len(a.methods), figsize=(5 * len(a.methods), 4.6))
    if not a.diff:
        for i, (m, e) in enumerate(zip(a.methods, errs)):
            im = ax[i].imshow(e, cmap='inferno', vmin=0, vmax=a.vmax)
            ax[i].set_title(f'|{LABEL.get(m, m)} - HR|'); ax[i].axis('off')
        plt.colorbar(im, ax=ax, fraction=0.03)
    else:
        base = LABEL.get(a.methods[0], a.methods[0])
        mask = edge_mask(hr_y)
        im0 = ax[0].imshow(errs[0], cmap='inferno', vmin=0, vmax=a.vmax)
        ax[0].set_title(f'|{base} - HR|'); ax[0].axis('off')
        plt.colorbar(im0, ax=ax[0], fraction=0.046)
        for i in range(1, len(a.methods)):
            d = errs[i] - errs[0]
            im = ax[i].imshow(d, cmap='RdBu_r', vmin=-a.dmax, vmax=a.dmax)
            ax[i].set_title(f'{LABEL.get(a.methods[i], a.methods[i])} - {base} (error change)\n'
                            f'mean: edge {d[mask].mean():+.3f}, flat {d[~mask].mean():+.3f}',
                            fontsize=10)
            ax[i].axis('off')
        plt.colorbar(im, ax=list(ax[1:]), fraction=0.03, label='blue = less error')
    plt.savefig(a.save, dpi=150, bbox_inches='tight'); plt.close()


def spectrum(a):
    """방법별 방사형 파워 스펙트럼(세트 평균)."""
    grid = np.linspace(0.01, 0.7, 60)
    images = sorted(os.path.splitext(os.path.basename(f))[0]
                    for f in glob.glob(f'{a.root}/sr/{a.set}/hr/*.png'))
    plt.figure(figsize=(6.4, 4.4))
    for m in a.methods:
        prof = []
        for im in images:
            f, pw = radial_profile(shave(rgb_to_y(load(a.root, a.set, m, im)), 4))
            prof.append(np.interp(grid, f, pw))
        plt.semilogy(grid, np.mean(prof, axis=0), label=LABEL.get(m, m),
                     color='k' if m == 'hr' else None, lw=2 if m in ('hr', 'combined') else 1.2)
    plt.xlabel('spatial frequency (cycles/pixel)'); plt.ylabel('mean power (log)')
    plt.title(f'Radial power spectrum ({a.set})'); plt.legend(); plt.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(a.save, dpi=150); plt.close()


def cases(a):
    """타일 단위로 Proposed - Baseline PSNR 차이를 계산해 성공 3개, 실패 3개를 기준에 따라 고른다."""
    t = a.tile
    found = []
    for set_ in a.sets:
        for f in sorted(glob.glob(f'{a.root}/sr/{set_}/hr/*.png')):
            im = os.path.splitext(os.path.basename(f))[0]
            hr = load(a.root, set_, 'hr', im)
            b, p = load(a.root, set_, a.base, im), load(a.root, set_, a.prop, im)
            hy, by, py = rgb_to_y(hr), rgb_to_y(b), rgb_to_y(p)
            for yy in range(4, hy.shape[0] - t - 4, t):
                for xx in range(4, hy.shape[1] - t - 4, t):
                    sl = (slice(yy, yy + t), slice(xx, xx + t))
                    if hy[sl].std() < a.min_std:    # 평탄한 타일은 제외 (평탄하면 작은 밝기 차이도 dB가 크게 흔들림)
                        continue
                    found.append((psnr(py[sl], hy[sl]) - psnr(by[sl], hy[sl]), set_, im, yy, xx))
    found.sort()

    def pick(cands, n=3):
        """앞에서부터 n개를 고르되, 한 영상에서는 최대 per_image개까지만(0 = 제한 없음)."""
        out, count = [], {}
        for c in cands:
            key = (c[1], c[2])
            if a.per_image and count.get(key, 0) >= a.per_image:
                continue
            count[key] = count.get(key, 0) + 1
            out.append(c)
            if len(out) == n:
                break
        return out

    picks = [('failure', c) for c in pick(found)] + [('success', c) for c in pick(found[::-1])]
    print(f'[cases] 후보 타일 {len(found)}개 (std >= {a.min_std})')
    fig, ax = plt.subplots(len(picks), 3, figsize=(7.5, 2.6 * len(picks)))
    for r, (kind, (d, set_, im, yy, xx)) in enumerate(picks):
        for c, m in enumerate(('hr', a.base, a.prop)):
            ax[r, c].imshow(load(a.root, set_, m, im)[yy:yy + t, xx:xx + t], interpolation='nearest')
            ax[r, c].axis('off')
            if r == 0:
                ax[r, c].set_title(LABEL.get(m, m))
        ax[r, 0].text(-4, t / 2, f'{kind}\n{set_}/{im}\n{d:+.2f} dB', ha='right', va='center',
                      fontsize=8)
    plt.tight_layout(); plt.savefig(a.save, dpi=150, bbox_inches='tight'); plt.close()
    pd.DataFrame([{'kind': k, 'delta_db': c[0], 'set': c[1], 'image': c[2], 'y': c[3], 'x': c[4]}
                  for k, c in picks]).to_csv(os.path.splitext(a.save)[0] + '.csv', index=False)


def _run_info(runs, exp, seed):
    d = f'{runs}/{exp}/seed{seed}'
    args = json.load(open(f'{d}/args.json'))
    log = pd.read_csv(f'{d}/log.csv').dropna(subset=['val_psnr'])
    best = log.loc[log['val_psnr'].idxmax()]
    return args, log, best


def curves(a):
    """실험별 검증 PSNR 학습 곡선."""
    plt.figure(figsize=(6.4, 4.4))
    for exp in a.exps:
        _, log, _ = _run_info(a.runs, exp, a.seed)
        plt.plot(log['epoch'], log['val_psnr'], marker='o', ms=3, label=LABEL.get(exp, exp))
    plt.xlabel('epoch'); plt.ylabel('validation PSNR (dB)'); plt.legend(); plt.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(a.save, dpi=150); plt.close()


def sweep(a):
    """Phase 1 탐색 결과 표 + trade-off 곡선. 선택 규칙: Baseline 대비 PSNR 하락 0.05 dB 이내 중 에지 PSNR 최대."""
    _, _, base = _run_info(a.runs, a.base, a.seed)
    rows = []
    for exp in a.exps:
        args, _, best = _run_info(a.runs, exp, a.seed)
        rows.append({'exp': exp, a.param: args[a.param], 'val_psnr': best['val_psnr'],
                     'val_edge_psnr': best['val_edge_psnr'],
                     'd_psnr': best['val_psnr'] - base['val_psnr'],
                     'd_edge': best['val_edge_psnr'] - base['val_edge_psnr']})
    df = pd.DataFrame(rows).sort_values(a.param).reset_index(drop=True)
    ok = df[df['d_psnr'] >= -0.05]
    df['selected'] = df.index == (ok['val_edge_psnr'].idxmax() if len(ok) else df['val_psnr'].idxmax())
    print(df.round(4).to_string(index=False))
    df.to_csv(os.path.splitext(a.save)[0] + '.csv', index=False)
    fig, ax1 = plt.subplots(figsize=(6.4, 4.4))
    xs = np.arange(len(df))
    ax1.plot(xs, df['d_psnr'], 'o-', color='tab:blue', label='PSNR change')
    ax1.set_ylabel('PSNR change vs baseline (dB)', color='tab:blue')
    ax2 = ax1.twinx()
    ax2.plot(xs, df['d_edge'], 's--', color='tab:red', label='edge PSNR change')
    ax2.set_ylabel('edge PSNR change vs baseline (dB)', color='tab:red')
    ax1.axhline(0, color='gray', lw=0.8)
    ax1.set_xticks(xs); ax1.set_xticklabels([f'{v:g}' for v in df[a.param]]); ax1.set_xlabel(a.param)
    plt.title(f'Trade-off over {a.param}'); fig.tight_layout(); plt.savefig(a.save, dpi=150); plt.close()


def weights(a):
    """Sobel 손실과 가중 FFT 손실이 각 주파수에 주는 가중치 비교(3.3절 그림)."""
    n = 256
    kx = np.zeros((n, n)); kx[:3, :3] = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
    hx = np.abs(np.fft.fft2(kx)) ** 2
    hy = np.abs(np.fft.fft2(kx.T)) ** 2
    fy = np.fft.fftfreq(n)[:, None]; fx = np.fft.fftfreq(n)[None, :]
    r = np.sqrt(fx ** 2 + fy ** 2) / (0.5 * np.sqrt(2))     # 0 ~ 1 (모서리)
    bins = np.linspace(0, 1, 41); c = (bins[:-1] + bins[1:]) / 2
    idx = np.clip(np.digitize(r.ravel(), bins) - 1, 0, 39)
    sob = np.bincount(idx, (hx + hy).ravel(), 40) / np.bincount(idx, minlength=40)
    f = c * 0.5 * np.sqrt(2)                                  # cycles/pixel (모서리 = 0.707)
    plt.figure(figsize=(6.4, 4.4))
    plt.axvspan(0.125, 0.25, color='gray', alpha=0.08, lw=0)  # 중대역
    for x in (0.125, 0.25):
        plt.axvline(x, color='gray', ls=':', lw=1)
    plt.plot(f, sob / sob.max(), 'k-', lw=2, label='Sobel (radial mean, normalized)')
    for al in a.alphas:
        plt.plot(f, c ** al, '--', label=f'weighted FFT  r^{al:g}')
    for x, t in ((0.0625, 'low'), (0.1875, 'mid'), (0.45, 'high')):
        plt.text(x, -0.1, t, ha='center', va='top', fontsize=9, color='gray')
    plt.ylim(-0.17, 1.05)
    plt.legend(loc='lower right', bbox_to_anchor=(1.0, 0.1), fontsize=9)
    plt.xlabel('spatial frequency (cycles/pixel)  ·  dotted: LR Nyquist 0.125, mid/high 0.25')
    plt.ylabel('relative weight')
    plt.title('Which frequencies each loss emphasizes'); plt.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(a.save, dpi=150); plt.close()


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--root', default='results')
    common.add_argument('--save', required=True)
    s = sub.add_parser('compare', parents=[common]); s.add_argument('--set', required=True)
    s.add_argument('--image', required=True); s.add_argument('--box', nargs=3, type=int, required=True)
    s.add_argument('--methods', nargs='+', default=['bicubic', 'baseline', 'sobel', 'fft_weighted', 'combined', 'hr'])
    s = sub.add_parser('errmap', parents=[common]); s.add_argument('--set', required=True)
    s.add_argument('--image', required=True); s.add_argument('--vmax', type=float, default=40)
    s.add_argument('--methods', nargs='+', default=['baseline', 'combined'])
    s.add_argument('--diff', action='store_true', help='첫 방법 대비 오차 변화 맵으로 그린다')
    s.add_argument('--dmax', type=float, default=5, help='--diff 색 범위 (±dmax)')
    s = sub.add_parser('spectrum', parents=[common]); s.add_argument('--set', required=True)
    s.add_argument('--methods', nargs='+', default=['hr', 'bicubic', 'baseline', 'sobel', 'fft_weighted', 'combined'])
    s = sub.add_parser('cases', parents=[common]); s.add_argument('--sets', nargs='+', default=['Set5', 'Set14'])
    s.add_argument('--base', default='baseline'); s.add_argument('--prop', default='combined')
    s.add_argument('--tile', type=int, default=64)
    s.add_argument('--min_std', type=float, default=10, help='HR 타일의 Y 표준편차 하한 (에지가 많은 타일만)')
    s.add_argument('--per_image', type=int, default=0, help='성공·실패 각각 영상당 최대 타일 수 (0 = 제한 없음)')
    for name in ('curves', 'sweep'):
        s = sub.add_parser(name, parents=[common])
        s.add_argument('--runs', default='/content/drive/MyDrive/SR_project/runs')
        s.add_argument('--exps', nargs='+', required=True); s.add_argument('--seed', type=int, default=42)
        if name == 'sweep':
            s.add_argument('--base', required=True); s.add_argument('--param', required=True)
    s = sub.add_parser('weights', parents=[common]); s.add_argument('--alphas', nargs='+', type=float, default=[1, 2])
    a = p.parse_args()
    # 저장 폴더가 없으면 한 단계만 만든다. 그 위 폴더까지 없으면 경로가 잘못된 것(예: Drive 미연결,
    # SR_project 바로가기 없음)이므로 엉뚱한 곳에 폴더를 만들지 않고 멈춘다.
    out_dir = os.path.dirname(os.path.abspath(a.save))
    if not os.path.isdir(out_dir):
        if not os.path.isdir(os.path.dirname(out_dir)):
            raise SystemExit(f'[error] 저장 경로의 상위 폴더가 없습니다: {os.path.dirname(out_dir)}\n'
                             '        Drive 연결과 SR_project 바로가기를 확인하세요.')
        os.makedirs(out_dir)
    {'compare': compare, 'errmap': errmap, 'spectrum': spectrum, 'cases': cases,
     'curves': curves, 'sweep': sweep, 'weights': weights}[a.cmd](a)
    print('[saved]', a.save)


if __name__ == '__main__':
    main()
