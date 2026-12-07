"""동작 확인용 데모. 입력 영상을 HR로 보고 4배 줄인 뒤 복원해, Bicubic과 비교 그림·PSNR을 저장한다.
예) python infer.py --ckpt samples/proposed.pth --input samples/butterfly.png"""
import argparse
import os

import torch
import torch.nn.functional as F
from PIL import Image

from src.data import load_pair, to_tensor
from src.metrics import evaluate_pair, to_numpy
from src.model import SRCNN


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--input', required=True)
    p.add_argument('--out', default='demo_out')
    p.add_argument('--scale', type=int, default=4)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    model = SRCNN(a.scale).eval()
    model.load_state_dict(torch.load(a.ckpt, map_location='cpu'))
    hr, lr = load_pair(a.input, a.scale)
    lr_t, hr_t = to_tensor(lr), to_tensor(hr)
    bic = F.interpolate(lr_t[None], scale_factor=a.scale, mode='bicubic', align_corners=False)[0]
    sr = model(lr_t[None])[0]
    name = os.path.splitext(os.path.basename(a.input))[0]
    for tag, t in (('lr', lr_t), ('bicubic', bic), ('sr', sr), ('hr', hr_t)):
        Image.fromarray((to_numpy(t) * 255).round().astype('uint8')).save(f'{a.out}/{name}_{tag}.png')
    for tag, t in (('Bicubic', bic), ('SRCNN', sr)):
        m = evaluate_pair(t, hr_t, a.scale, full=False)
        print(f'{tag:8s} PSNR {m["psnr"]:.2f} dB | edge PSNR {m["edge_psnr"]:.2f} dB')
    print(f'[saved] {a.out}/')


if __name__ == '__main__':
    main()
