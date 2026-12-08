"""2×2 사후 실험 분석. 시드 단위(4개 테스트셋 평균)로 Sobel·FFT 효과, 결합 vs 각 단독, 상호작용을 검정한다.
사용: R2=<results_2x2 경로> python scripts/analyze_2x2.py"""
import os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import stats

R = os.environ.get('R2', '/content/drive/MyDrive/SR_project/results_2x2')
ps = pd.read_csv(f'{R}/per_seed.csv')
ps = ps[ps.exp != 'bicubic']
SEEDS = [42, 123, 777, 2026, 3407]
CELL = {'B': 'baseline', 'S': 'sobel_l10', 'F': 'fft_weighted', 'C': 'combined_l10'}
METRICS = ['psnr', 'edge_psnr', 'ssim', 'relerr_mid', 'relerr_high']

# 같은 시드의 4개 테스트셋은 독립이 아니므로, 시드 단위(4세트 평균)로 묶어서 검정한다
seed_mean = ps.groupby(['exp', 'seed'])[METRICS].mean()
def vec(key, m):
    v = seed_mean.loc[CELL[key]].reindex(SEEDS)[m].values
    assert not np.isnan(v).any(), f'{CELL[key]}의 시드가 빠져 있습니다'
    return v

rows = []
for m in METRICS:
    B, S, F, C = (vec(k, m) for k in 'BSFC')
    comps = {'Sobel 효과 (S-B)': S - B, 'FFT 효과 (F-B)': F - B, '결합 (C-B)': C - B,
             '결합 vs Sobel (C-S)': C - S, '결합 vs FFT (C-F)': C - F,
             '상호작용 (C-F)-(S-B)': (C - F) - (S - B)}
    for name, d in comps.items():
        t, p = stats.ttest_1samp(d, 0)
        rows.append({'metric': m, 'comparison': name, 'mean': d.mean(), 'sd': d.std(ddof=1),
                     't': t, 'p': p, 'positive': f'{(d > 0).sum()}/5'})
res = pd.DataFrame(rows)
res.to_csv(f'{R}/analysis_2x2.csv', index=False)
with pd.option_context('display.width', 200):
    print(res.round(4).to_string(index=False))
    print('\n세트별 평균 ± 표준편차 (시드 5개)')
    print(ps.groupby(['set', 'exp'])[['psnr', 'edge_psnr', 'ssim']].agg(['mean', 'std']).round(4).to_string())

# 그림: Baseline 대비 시드 단위 변화 (평균 ± 표준편차)
fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
for i, m in enumerate(['psnr', 'edge_psnr']):
    B = vec('B', m)
    labels, means, sds = [], [], []
    for k, lab in (('S', 'Sobel λ1=10'), ('F', 'Weighted FFT'), ('C', 'Combined λ1=10')):
        d = vec(k, m) - B
        labels.append(lab); means.append(d.mean()); sds.append(d.std(ddof=1))
    ax[i].bar(labels, means, yerr=sds, capsize=4, color=['tab:gray', 'tab:blue', 'tab:orange'])
    ax[i].axhline(0, color='k', lw=0.8)
    ax[i].set_title(f'Δ{m.upper().replace("_", " ")} vs Baseline (seed-level, n=5)')
    ax[i].set_ylabel('dB')
plt.tight_layout(); plt.savefig(f'{R}/fig11_2x2.png', dpi=150); plt.close()
print('\n[saved]', f'{R}/analysis_2x2.csv', f'{R}/fig11_2x2.png')