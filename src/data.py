import os
import random

import numpy as np
from PIL import Image

IMG_EXT = ('.png', '.jpg', '.jpeg', '.bmp')


def list_images(folder):
    return sorted(f for f in os.listdir(folder) if f.lower().endswith(IMG_EXT))


def load_pair(path, scale):
    """HR을 scale의 배수 크기로 자르고(mod-crop), bicubic으로 줄여 LR을 만든다."""
    hr = Image.open(path).convert('RGB')
    w, h = hr.size
    hr = hr.crop((0, 0, w - w % scale, h - h % scale))
    lr = hr.resize((hr.width // scale, hr.height // scale), Image.BICUBIC)
    return np.asarray(hr), np.asarray(lr)  # uint8, (H, W, 3)


def aligned_random_crop(hr, lr, patch, scale, rng):
    """LR 좌표를 먼저 뽑고 HR 좌표는 그 scale배로 정한다. 두 패치가 정확히 같은 영역을 가리킨다."""
    lp = patch // scale
    lh, lw = lr.shape[:2]
    ly, lx = rng.randint(0, lh - lp), rng.randint(0, lw - lp)
    lr_p = lr[ly:ly + lp, lx:lx + lp]
    hr_p = hr[ly * scale:(ly + lp) * scale, lx * scale:(lx + lp) * scale]
    return hr_p, lr_p


def augment(hr_p, lr_p, rng):
    """좌우 반전, 상하 반전, 90도 회전을 두 패치에 똑같이 적용한다."""
    if rng.random() < 0.5:
        hr_p, lr_p = hr_p[:, ::-1], lr_p[:, ::-1]
    if rng.random() < 0.5:
        hr_p, lr_p = hr_p[::-1], lr_p[::-1]
    k = rng.randint(0, 3)
    return np.rot90(hr_p, k), np.rot90(lr_p, k)


def to_tensor(arr):
    import torch
    arr = np.ascontiguousarray(arr, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)  # (3, H, W), 0~1


class TrainDataset:
    """학습 이미지를 시작할 때 RAM에 모두 올리고, 매번 무작위 패치를 잘라 준다."""

    def __init__(self, hr_dir, scale=4, patch=96, repeat=100, augment=True):
        self.scale, self.patch, self.repeat, self.aug = scale, patch, repeat, augment
        files = list_images(hr_dir)
        if not files:
            raise FileNotFoundError(f'이미지가 없습니다: {hr_dir}')
        print(f'[data] 학습 이미지 {len(files)}장 메모리 적재 중...')
        self.pairs = [load_pair(os.path.join(hr_dir, f), scale) for f in files]

    def __len__(self):
        return len(self.pairs) * self.repeat  # 한 에폭에 이미지마다 repeat개 패치

    def sample(self, idx, rng):
        hr, lr = self.pairs[idx % len(self.pairs)]
        hr_p, lr_p = aligned_random_crop(hr, lr, self.patch, self.scale, rng)
        if self.aug:
            hr_p, lr_p = augment(hr_p, lr_p, rng)
        return to_tensor(lr_p), to_tensor(hr_p)

    def __getitem__(self, idx):
        return self.sample(idx, random)  # DataLoader 워커마다 PyTorch가 random 시드를 따로 정해 준다


def load_eval_set(folder, scale=4):
    """검증·테스트용: 무작위 크롭 없이 전체 영상을 (이름, LR, HR) 목록으로 반환한다."""
    items = []
    for f in list_images(folder):
        hr, lr = load_pair(os.path.join(folder, f), scale)
        items.append((os.path.splitext(f)[0], to_tensor(lr), to_tensor(hr)))
    return items
