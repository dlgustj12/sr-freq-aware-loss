"""실험 명령 목록을 만들어 cmds/<단계>_A.txt, cmds/<단계>_B.txt 로 나눠 저장한다(A·B 계정에 하나씩).
예) python scripts/make_phase.py stage1
    python scripts/make_phase.py stage2 --alpha 2
    python scripts/make_phase.py stage3 --l1 0.1 --l2 0.1 --alpha 2
    python scripts/make_phase.py phase2 --l1 0.1 --l2 0.1 --alpha 2 --comb 0.5"""
import argparse
import os

P1 = ''   # 원래 10에폭 계획이었으나 수렴 전이라 본 실험과 같은 30에폭으로 진행함(제안서 변경 이력)
P2 = ''


def cmd(exp, opts, seed=42):
    return f'python train.py --exp {exp} --seed {seed} {opts} > logs/{exp}_s{seed}.log 2>&1'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['stage1', 'stage2', 'stage3', 'phase2'])
    p.add_argument('--l1', type=float); p.add_argument('--l2', type=float)
    p.add_argument('--alpha', type=float)
    p.add_argument('--comb', type=float, default=1.0, help='결합 모델에만 곱할 배율(stage3에서 고른 값)')
    a = p.parse_args()
    if a.stage == 'stage1':     # Sobel λ1 3개 + α 2개 + 기준 Baseline(10에폭)
        c = [cmd('p1_base', P1)] + [cmd(f'p1_sobel_{l:g}', f'--lam_edge {l} {P1}') for l in (0.01, 0.1, 1.0)] \
            + [cmd(f'p1_alpha{al:g}', f'--lam_freq 0.1 --alpha {al} {P1}') for al in (1, 2)]
    elif a.stage == 'stage2':   # 고른 α로 λ2 = 0.01, 1.0 (0.1은 stage1의 p1_alpha 결과를 재사용)
        c = [cmd(f'p1_fft_{l:g}', f'--lam_freq {l} --alpha {a.alpha} {P1}') for l in (0.01, 1.0)]
    elif a.stage == 'stage3':   # 결합 대각선: (λ1, λ2) × 0.5, 1, 2
        c = [cmd(f'p1_comb_x{m:g}', f'--lam_edge {a.l1 * m:g} --lam_freq {a.l2 * m:g} --alpha {a.alpha} {P1}')
             for m in (0.5, 1, 2)]
    else:   # Phase 2: 4조건 × 시드 3 + 단순 FFT 1회 (Baseline 시드 42는 Phase 0 재사용)
            # 단독 실험은 각자의 최적 λ, 결합 모델은 거기에 stage3에서 고른 배율을 곱한다
        c = [cmd('baseline', P2, s) for s in (123, 777)] \
            + [cmd('sobel', f'--lam_edge {a.l1} {P2}', s) for s in (42, 123, 777)] \
            + [cmd('fft_naive', f'--lam_freq {a.l2} --freq_type naive {P2}', 42)] \
            + [cmd('fft_weighted', f'--lam_freq {a.l2} --alpha {a.alpha} {P2}', s) for s in (42, 123, 777)] \
            + [cmd('combined', f'--lam_edge {a.l1 * a.comb:g} --lam_freq {a.l2 * a.comb:g} --alpha {a.alpha} {P2}', s)
               for s in (42, 123, 777)]
    os.makedirs('cmds', exist_ok=True)
    half = (len(c) + 1) // 2
    for tag, part in (('A', c[:half]), ('B', c[half:])):
        path = f'cmds/{a.stage}_{tag}.txt'
        open(path, 'w').write('\n'.join(part) + '\n')
        print(f'--- {path} ({len(part)}개)'); print('\n'.join(part))


if __name__ == '__main__':
    main()
