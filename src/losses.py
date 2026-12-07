import random

import torch
import torch.nn.functional as F

SOBEL_X = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]])
SOBEL_Y = SOBEL_X.t().contiguous()
LAPLACIAN = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]])


def _filter(x, kernel):
    """채널마다 같은 3x3 필터를 따로 적용한다(depthwise). 테두리는 복제 패딩."""
    c = x.shape[1]
    w = kernel.to(x.device, x.dtype).view(1, 1, 3, 3).repeat(c, 1, 1, 1)
    return F.conv2d(F.pad(x, (1, 1, 1, 1), mode='replicate'), w, groups=c)


def edge_maps(x, op='sobel'):
    if op == 'sobel':
        return [_filter(x, SOBEL_X), _filter(x, SOBEL_Y)]
    if op == 'laplacian':
        return [_filter(x, LAPLACIAN)]
    raise ValueError(f'알 수 없는 연산자: {op}')


def edge_loss(pred, target, op='sobel', norm='l1'):
    dist = F.l1_loss if norm == 'l1' else F.mse_loss
    return sum(dist(p, t) for p, t in zip(edge_maps(pred, op), edge_maps(target, op)))


def radial_freq(h, w, device):
    """각 주파수 위치의 반지름. DC = 0, 모서리(최고 주파수) = 1."""
    fy = torch.fft.fftfreq(h, device=device).view(-1, 1)
    fx = torch.fft.fftfreq(w, device=device).view(1, -1)
    return torch.sqrt(fx ** 2 + fy ** 2) / (0.5 * 2 ** 0.5)


def freq_loss(pred, target, alpha=1.0):
    """주파수 가중 FFT 손실. alpha = 0이면 Parseval 정리에 의해 픽셀 MSE와 같다."""
    d = torch.fft.fft2(pred.float(), norm='ortho') - torch.fft.fft2(target.float(), norm='ortho')
    w = radial_freq(pred.shape[-2], pred.shape[-1], pred.device) ** alpha
    return (w * (d.real ** 2 + d.imag ** 2)).mean()  # |d|^2, 위상 차이도 포함


def naive_fft_loss(pred, target):
    """원래 제안서의 단순 FFT 손실: 크기 스펙트럼의 MSE(대조군 Exp 3a)."""
    fp = torch.fft.fft2(pred.float(), norm='ortho')
    ft = torch.fft.fft2(target.float(), norm='ortho')
    mag = lambda z: torch.sqrt(z.real ** 2 + z.imag ** 2 + 1e-12)
    return F.mse_loss(mag(fp), mag(ft))


class SRLoss:
    """L = MSE + lam_edge * k_edge * Edge + lam_freq * k_freq * Freq.
    k_edge, k_freq는 calibrate()가 정하는 크기 정규화 계수다."""

    def __init__(self, lam_edge=0.0, lam_freq=0.0, alpha=1.0, freq_type='weighted',
                 edge_op='sobel', edge_norm='l1'):
        self.lam_edge, self.lam_freq, self.alpha = lam_edge, lam_freq, alpha
        self.freq_type, self.edge_op, self.edge_norm = freq_type, edge_op, edge_norm
        self.k = {'edge': 1.0, 'freq': 1.0}

    def terms(self, pred, target):
        t = {'mse': F.mse_loss(pred, target)}
        if self.lam_edge > 0:
            t['edge'] = edge_loss(pred, target, self.edge_op, self.edge_norm)
        if self.lam_freq > 0:
            t['freq'] = (freq_loss(pred, target, self.alpha) if self.freq_type == 'weighted'
                         else naive_fft_loss(pred, target))
        return t

    @torch.no_grad()
    def calibrate(self, dataset, device, n_batches=20, batch=16, seed=0):
        """bicubic 업샘플 결과를 '예측'으로 삼아 각 항의 평균 크기를 재고, MSE와 같은 크기가 되게 맞춘다.
        모델과 무관하고 고정 시드라서 모든 실험에서 같은 조건으로 계산된다."""
        rng = random.Random(seed)
        sums = {}
        for _ in range(n_batches):
            pairs = [dataset.sample(rng.randrange(len(dataset)), rng) for _ in range(batch)]
            lr = torch.stack([p[0] for p in pairs]).to(device)
            hr = torch.stack([p[1] for p in pairs]).to(device)
            up = F.interpolate(lr, scale_factor=hr.shape[-1] // lr.shape[-1], mode='bicubic',
                               align_corners=False)
            full = SRLoss(1.0, 1.0, self.alpha, self.freq_type, self.edge_op, self.edge_norm)
            for name, v in full.terms(up, hr).items():
                sums[name] = sums.get(name, 0.0) + v.item()
        for name in ('edge', 'freq'):
            self.k[name] = sums['mse'] / sums[name]
        return dict(self.k)

    def __call__(self, pred, target):
        t = self.terms(pred, target)
        total = t['mse']
        if 'edge' in t:
            total = total + self.lam_edge * self.k['edge'] * t['edge']
        if 'freq' in t:
            total = total + self.lam_freq * self.k['freq'] * t['freq']
        return total, {name: v.item() for name, v in t.items()}
