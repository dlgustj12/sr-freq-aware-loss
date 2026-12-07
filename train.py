"""학습 스크립트. 예) python train.py --exp sobel_l0.1 --lam_edge 0.1 --seed 42"""
import argparse
import csv
import json
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data import TrainDataset, load_eval_set
from src.losses import SRLoss
from src.metrics import evaluate_pair
from src.model import SRCNN, count_params


LOG_FIELDS = ['epoch', 'minutes', 'lr', 'loss_mse', 'loss_edge', 'loss_freq', 'val_psnr', 'val_edge_psnr']


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--exp', required=True, help='실험 이름 (결과 폴더 이름)')
    p.add_argument('--seed', type=int, default=42)
    # 손실 설정 (이 부분만 실험마다 달라진다)
    p.add_argument('--lam_edge', type=float, default=0.0)
    p.add_argument('--lam_freq', type=float, default=0.0)
    p.add_argument('--alpha', type=float, default=1.0)
    p.add_argument('--freq_type', default='weighted', choices=['weighted', 'naive'])
    p.add_argument('--edge_op', default='sobel', choices=['sobel', 'laplacian'])
    p.add_argument('--edge_norm', default='l1', choices=['l1', 'l2'])
    # 공통 설정 (모든 실험에서 같아야 한다)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--patch', type=int, default=96)
    p.add_argument('--repeat', type=int, default=100)
    p.add_argument('--scale', type=int, default=4)
    p.add_argument('--step', type=int, default=10, help='학습률을 절반으로 줄이는 주기(에폭)')
    p.add_argument('--val_every', type=int, default=2)
    p.add_argument('--workers', type=int, default=1, help='모든 실험에서 같게 유지(패치 순서 재현)')
    p.add_argument('--max_hours', type=float, default=3.0)
    p.add_argument('--train_dir', default='/content/data/DIV2K_train100')
    p.add_argument('--val_dir', default='/content/data/DIV2K_val10')
    p.add_argument('--out', default='/content/drive/MyDrive/SR_project/runs')
    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def validate(model, val_set, device, scale):
    model.eval()
    scores = [evaluate_pair(model(lr[None].to(device))[0], hr, scale, full=False)
              for _, lr, hr in val_set]
    model.train()
    return {k: float(np.mean([s[k] for s in scores])) for k in scores[0]}


def main():
    a = get_args()
    run_dir = os.path.join(a.out, a.exp, f'seed{a.seed}')
    os.makedirs(run_dir, exist_ok=True)
    if os.path.exists(os.path.join(run_dir, 'summary.json')):
        print(f'[skip] 이미 끝난 실험입니다: {run_dir}')
        return
    with open(os.path.join(run_dir, 'args.json'), 'w') as f:
        json.dump(vars(a), f, indent=2, ensure_ascii=False)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    train_ds = TrainDataset(a.train_dir, a.scale, a.patch, a.repeat)
    val_set = load_eval_set(a.val_dir, a.scale)

    set_seed(a.seed)                      # 모델을 만들기 '직전'에 시드 고정
    model = SRCNN(a.scale).to(device)
    crit = SRLoss(a.lam_edge, a.lam_freq, a.alpha, a.freq_type, a.edge_op, a.edge_norm)
    if a.lam_edge > 0 or a.lam_freq > 0:
        print('[loss] 크기 정규화 계수:', crit.calibrate(train_ds, device, batch=a.batch))
    loader = DataLoader(train_ds, batch_size=a.batch, shuffle=True, num_workers=a.workers,
                        pin_memory=True, drop_last=True, persistent_workers=a.workers > 0)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=a.step, gamma=0.5)

    start_epoch, best, elapsed_before = 1, -1.0, 0.0
    last_path = os.path.join(run_dir, 'last.pth')
    if os.path.exists(last_path):         # 세션이 끊겼다면 이어서 학습
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt'])
        sched.load_state_dict(ck['sched'])
        start_epoch, best, elapsed_before = ck['epoch'] + 1, ck['best'], ck['elapsed']
        print(f'[resume] {start_epoch}에폭부터 이어서 학습')

    log_path = os.path.join(run_dir, 'log.csv')
    t0, minutes = time.time(), elapsed_before / 60
    print(f'[train] {a.exp} seed={a.seed} params={count_params(model):,} device={device}')
    for epoch in range(start_epoch, a.epochs + 1):
        sums, n = {}, 0
        for lr_img, hr_img in loader:
            lr_img, hr_img = lr_img.to(device, non_blocking=True), hr_img.to(device, non_blocking=True)
            loss, parts = crit(model(lr_img), hr_img)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.0) + v
            n += 1
        sched.step()
        minutes = (elapsed_before + time.time() - t0) / 60
        row = {'epoch': epoch, 'minutes': round(minutes, 2), 'lr': opt.param_groups[0]['lr']}
        row.update({f'loss_{k}': v / n for k, v in sums.items()})
        if epoch % a.val_every == 0 or epoch == a.epochs:
            val = validate(model, val_set, device, a.scale)
            row.update({f'val_{k}': v for k, v in val.items()})
            if val['psnr'] > best:
                best = val['psnr']
                torch.save(model.state_dict(), os.path.join(run_dir, 'best.pth'))
        new = not os.path.exists(log_path)
        with open(log_path, 'a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=LOG_FIELDS, restval='', extrasaction='ignore')
            if new:
                w.writeheader()
            w.writerow(row)
        print(' | '.join(f'{k}={v:.4f}' if isinstance(v, float) else f'{k}={v}' for k, v in row.items()))
        torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(),
                    'epoch': epoch, 'best': best, 'elapsed': minutes * 60}, last_path)
        if minutes > a.max_hours * 60:
            print('[stop] 시간 제한 도달')
            break

    with open(os.path.join(run_dir, 'summary.json'), 'w') as f:
        json.dump({'exp': a.exp, 'seed': a.seed, 'best_val_psnr': best, 'minutes': round(minutes, 1),
                   'loss_scale': crit.k, 'params': count_params(model)}, f, indent=2)
    print(f'[done] best val PSNR = {best:.3f} dB, {minutes:.1f}분')


if __name__ == '__main__':
    main()
