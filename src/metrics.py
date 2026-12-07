import cv2
import numpy as np
from skimage.metrics import structural_similarity


def to_numpy(t):
    """(3, H, W) 텐서(0~1) → (H, W, 3) float64 배열."""
    return t.detach().float().clamp(0, 1).cpu().permute(1, 2, 0).double().numpy()


def rgb_to_y(img):
    """RGB(0~1) → Y(16~235). SR 논문들이 쓰는 MATLAB rgb2ycbcr(BT.601) 관례."""
    return 16.0 + 65.481 * img[..., 0] + 128.553 * img[..., 1] + 24.966 * img[..., 2]


def shave(a, s):
    return a[s:-s, s:-s] if s > 0 else a


def psnr(a, b, data_range=255.0, mask=None):
    diff = (a - b) ** 2
    mse = diff[mask].mean() if mask is not None else diff.mean()
    return float(10 * np.log10(data_range ** 2 / max(mse, 1e-12)))


def edge_mask(y, dilate=3):
    """HR의 Y 채널에 Canny를 적용하고 3x3 팽창한 에지 영역 마스크."""
    edges = cv2.Canny(np.clip(y, 0, 255).astype(np.uint8), 100, 200)
    return cv2.dilate(edges, np.ones((dilate, dilate), np.uint8)) > 0


def grad_mag(y):
    gx = cv2.Sobel(y, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(y, cv2.CV_64F, 0, 1, ksize=3)
    return np.hypot(gx, gy)


def _radius(h, w):
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    return np.sqrt(fx ** 2 + fy ** 2) / 0.5  # 1 = 축 방향 나이퀴스트 주파수


BANDS = {'low': (0.0, 0.25), 'mid': (0.25, 0.5), 'high': (0.5, 9.9)}


def band_stats(sr_y, hr_y):
    """저·중·고 대역별 상대 오차, 전체 오차 중 비중, 고대역 에너지 비율."""
    n = sr_y.size
    fs, fh = np.fft.fft2(sr_y) / np.sqrt(n), np.fft.fft2(hr_y) / np.sqrt(n)
    err, ph, ps = np.abs(fs - fh) ** 2, np.abs(fh) ** 2, np.abs(fs) ** 2
    r = _radius(*sr_y.shape)
    out = {}
    for name, (lo, hi) in BANDS.items():
        m = (r >= lo) & (r < hi)
        out[f'relerr_{name}'] = float(err[m].sum() / ph[m].sum())
        out[f'errshare_{name}'] = float(err[m].sum() / err.sum())
    m = r >= BANDS['high'][0]
    out['hf_energy_ratio'] = float(ps[m].sum() / ph[m].sum())
    return out


def radial_profile(y, nbins=64):
    """방사형 평균 파워 스펙트럼. (주파수 반지름, 평균 파워) 반환."""
    p = np.abs(np.fft.fft2(y - y.mean())) ** 2 / y.size
    r = _radius(*y.shape) * 0.5  # cycles/pixel
    bins = np.linspace(0, 0.5 * np.sqrt(2), nbins + 1)
    idx = np.digitize(r.ravel(), bins) - 1
    power = np.bincount(idx, p.ravel(), minlength=nbins)[:nbins]
    count = np.bincount(idx, minlength=nbins)[:nbins]
    centers = (bins[:-1] + bins[1:]) / 2
    ok = count > 0
    return centers[ok], power[ok] / count[ok]


def evaluate_pair(sr, hr, scale=4, full=True):
    """sr, hr: (3, H, W) 텐서 또는 (H, W, 3) 배열(0~1). Y 채널, 테두리 scale픽셀 제외."""
    sr = to_numpy(sr) if hasattr(sr, 'detach') else sr
    hr = to_numpy(hr) if hasattr(hr, 'detach') else hr
    sy, hy = shave(rgb_to_y(sr), scale), shave(rgb_to_y(hr), scale)
    m = edge_mask(hy)
    out = {'psnr': psnr(sy, hy), 'edge_psnr': psnr(sy, hy, mask=m)}
    if full:
        out['ssim'] = float(structural_similarity(sy, hy, data_range=255.0))
        out['flat_psnr'] = psnr(sy, hy, mask=~m)
        out['grad_err'] = float(np.abs(grad_mag(sy) - grad_mag(hy)).mean())
        out.update(band_stats(sy, hy))
    return out
