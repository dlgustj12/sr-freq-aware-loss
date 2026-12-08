# 초해상화 프로젝트 3일 실행 가이드 (팀원 A · B)

> **안내:** 이 문서는 프로젝트를 시작할 때 쓴 실행 계획입니다. 실제 진행은 계획과 일부 다릅니다(Phase 1 탐색을 10에폭 → 30에폭, λ 탐색 범위 확장, 1개 계정 순차 실행, 시드 5개·테스트셋 4개 추가 평가, 2×2 사후 실험). 실제 설정과 결과는 [README](../README.md)를 기준으로 보세요. 이 문서의 결과 해석(예: "개선은 FFT에서")은 계획 당시의 가정이며 최종 결론이 아닙니다.
> 제안서 「주파수 인지 손실(Frequency-Aware Loss)을 통한 SRCNN 초해상화 성능 개선」을 3일 안에 실행하기 위한 작업 안내서다.
> 이 분야가 처음이어도 따라 할 수 있도록, 해야 할 일과 그 방법, 완성된 코드, 확인 기준을 모두 담았다.

---

## 0. 먼저 읽기

### 0.1 이 문서를 쓰는 법

1. **0장과 1장은 둘이 함께 읽는다.** 공통 준비와 약속이다.
2. **자기 역할 장(2장 A, 3장 B)을 시간 순서대로 따라간다.** 각 단계는 "할 일 → 방법 → 완료 기준" 순서로 되어 있다.
3. **코드는 완성본이 들어 있다.** 할 일은 직접 처음부터 짜는 것이 아니라 붙여 넣고, 실행하고, **이해하는 것**이다. 각 코드 아래의 "이해 확인 질문"에 답할 수 있어야 보고서와 발표를 쓸 수 있다.
4. 막히면 5장 "문제 해결"을 먼저 본다.

> 코드에서 NumPy·OpenCV로 계산하는 부분(데이터 크롭, 평가 지표, 그림)은 미리 실행해 검증했다. 예를 들어 Set5에서 Bicubic의 PSNR이 **28.43 dB**로 나와 논문 보고값(28.42 dB)과 일치한다. PyTorch 부분은 Colab에서 처음 실행하므로, 1일차에 `pytest`로 먼저 검증한다.

### 0.2 꼭 지킬 원칙 3가지

| 원칙 | 이유 | 지키는 방법 |
| --- | --- | --- |
| 모든 실험은 손실 함수만 다르다 | 다른 조건이 섞이면 성능 차이의 원인을 말할 수 없다 | `train.py`의 공통 설정 기본값을 절대 바꾸지 않는다. 바꿔야 하면 **모든 실험에 똑같이** 적용하고 처음부터 다시 돌린다 |
| 테스트셋(Set5, Set14)은 마지막에 한 번만 본다 | 테스트 결과를 보고 λ를 고르면 결과가 부풀려진다 | λ·α 선택은 DIV2K 검증 10장으로만 한다 |
| 판단 기준은 결과를 보기 전에 정한다 | 결과를 보고 기준을 바꾸면 신뢰를 잃는다 | Phase 1 선택 규칙(3.3절)을 그대로 적용한다 |

### 0.3 용어 사전

| 용어 | 뜻 |
| --- | --- |
| HR / LR | 고해상도 원본 / 그것을 4배 줄인 저해상도 영상. 모델은 LR을 받아 HR을 복원한다 |
| SR | 모델이 복원한 결과(Super-Resolved) |
| Bicubic | 가장 기본적인 확대 방법. 모델이 최소한 이보다는 나아야 한다 |
| 패치 | 학습 때 영상 전체 대신 잘라 쓰는 작은 조각(HR 96×96, LR 24×24) |
| 배치 | 한 번에 묶어 학습하는 패치 수(16개) |
| iteration / 에폭 | 배치 하나로 가중치를 한 번 고치는 것 / 정해진 패치 수(이미지 100장 × 100패치)를 한 번 다 보는 것 |
| 손실(loss) | 예측이 정답과 얼마나 다른지를 나타내는 숫자. 학습은 이것을 줄이는 과정이다 |
| λ (람다) | 추가 손실 항의 비중. λ = 0.1이면 MSE의 10% 비중 |
| α (알파) | 가중 FFT 손실에서 고주파를 얼마나 강조할지 정하는 지수 |
| 시드(seed) | 난수 시작값. 같은 시드면 같은 초기 가중치·패치 순서가 나온다 |
| 체크포인트 | 학습 중간 상태를 저장한 파일(`.pth`). 세션이 끊겨도 이어서 학습할 수 있다 |
| 검증셋 / 테스트셋 | λ 선택·최고 모델 선택용(DIV2K 10장) / 최종 성능 보고용(Set5, Set14) |
| PSNR / SSIM | 복원 정확도(dB, 높을수록 좋음) / 구조 유사도(0~1, 1에 가까울수록 좋음) |
| 에지 PSNR | 경계선 영역(Canny 마스크)에서만 계산한 PSNR. 이 프로젝트의 핵심 지표 |
| Ablation | 요소를 하나씩 넣고 빼며 각 요소의 기여를 확인하는 실험 |

### 0.4 3일 일정 한눈에 보기

시간은 9시~18시 기준이며, 학습이 돌아가는 동안 저녁에 결과를 확인하면 여유가 생긴다.

| 시간 | 팀원 A (파이프라인 · 실험 운영) | 팀원 B (손실 · 평가 · 분석) | 둘이 맞출 지점 |
| --- | --- | --- | --- |
| **1일차** 09–10 | 공동 준비 (1장) | 공동 준비 (1장) | 저장소, Drive 공유, 인터페이스 합의 |
| 1일차 10–13 | 데이터 준비, `data.py`, `model.py` (A-1) | `losses.py`, `metrics.py`, 테스트 (B-1) | 12시: 서로의 PR 리뷰·병합 |
| 1일차 14–18 | `train.py`, Baseline 시드 42 학습 (A-2) | 진단 스크립트, 이론 그림 (B-2) | 16시경 Baseline 완료 → B가 진단 실행 |
| 1일차 저녁 | Phase 1 1단계 걸어 두기 (선택) | 진단 결과 정리 | |
| **2일차** 09–12 | Phase 1 분담 실행 (A-3) | Phase 1 분석·선택 (B-3) | **12시: λ₁·λ₂·α 확정** |
| 2일차 13–18 | Phase 2 Ablation 12회 실행 (A-4) | 시각화 코드 준비, 보고서 이론 파트 (B-4) | |
| **3일차** 09–12 | `eval.py` 테스트 평가, 결과표 (A-4) | 그림 생성, 성공·실패 사례 분석 (B-4) | 11시: 결과 공유 |
| 3일차 13–18 | README, samples, 결과·한계 서술 (A-5) | 시각 분석, 결론 서술 (B-5) | 보고서·발표 합치기, 최종 제출 |

### 0.5 저장소 구조와 담당

```
sr-freq-aware-loss/
├── README.md                 # A (3일차)
├── requirements.txt          # A
├── .gitignore                # A
├── prepare_data.py           # A  데이터 내려받기 (처음 한 번)
├── train.py                  # A  학습
├── eval.py                   # A  테스트 평가
├── infer.py                  # A  동작 확인 데모 (제출용)
├── diagnose.py               # B  Phase 0 진단
├── visualize.py              # B  보고서 그림
├── src/
│   ├── __init__.py           # A  (빈 파일)
│   ├── data.py               # A
│   ├── model.py              # A
│   ├── losses.py             # B
│   └── metrics.py            # B
├── scripts/
│   ├── make_phase.py         # A  실험 명령 목록 생성
│   └── run_parallel.sh       # A  여러 실험 동시 실행
├── tests/test_core.py        # B
├── samples/                  # A  테스트 이미지 + 학습된 가중치 (제출 필수)
└── results/                  # 결과 CSV·그림
```

---

## 1. 1일차 09–10시: 공동 준비 (둘이 함께)

### 1.1 GitHub 저장소 만들기 (A가 진행, B는 옆에서 확인)

1. A가 GitHub에서 **New repository** → 이름 `sr-freq-aware-loss` → Add a README 체크 → 만들기.
2. **Settings → Collaborators → Add people**로 B를 초대하고, B는 메일에서 수락한다.
3. 공개 범위: Colab에서 `git clone`을 쉽게 하려면 Public이 가장 간단하다. Private으로 둔다면 GitHub의 Personal access token을 만들어 `git clone https://<토큰>@github.com/<계정>/sr-freq-aware-loss.git`으로 받는다. **토큰은 절대 코드나 노트북에 저장해 커밋하지 않는다.**
4. 둘 다 자기 PC에 받는다(PC에 Git 설치 필요).

```bash
git clone https://github.com/<A계정>/sr-freq-aware-loss.git
cd sr-freq-aware-loss
```

**매일 쓰는 Git 명령 6개** (작업은 PC에서 하고, Colab에서는 받기만 한다)

```bash
git pull                              # 1. 작업 시작 전 항상 최신 코드 받기
git checkout -b feat/losses           # 2. 내 작업용 브랜치 만들기 (A는 feat/data 등)
git add src/losses.py tests/          # 3. 바꾼 파일 담기
git commit -m "Add Sobel and weighted FFT losses"   # 4. 저장
git push -u origin feat/losses        # 5. GitHub에 올리기
# 6. GitHub 웹에서 "Compare & pull request" → 상대가 리뷰 → Merge
```

병합 후에는 `git checkout main && git pull`로 돌아와 다음 브랜치를 만든다.

### 1.2 Google Drive 공유 폴더 (두 계정이 같은 경로를 쓰도록)

두 사람이 각자 Colab으로 실험을 돌리므로, 결과가 **한 폴더에 모여야** 마지막에 함께 평가할 수 있다.

1. A가 자기 Drive의 **내 드라이브**에 `SR_project` 폴더를 만든다.
2. 폴더 우클릭 → 공유 → B의 Google 계정을 **편집자**로 추가.
3. B는 Drive의 **공유 문서함**에서 `SR_project` 우클릭 → **정리 → 바로가기 추가 → 내 드라이브**.
4. 이제 두 사람 모두 Colab에서 `/content/drive/MyDrive/SR_project` 경로로 같은 폴더에 접근한다.

```
SR_project/
├── data/      # 데이터 (A가 1일차 오전에 한 번 저장)
├── runs/      # 실험별 체크포인트·로그 (train.py가 자동 생성)
└── results/   # 평가 결과·그림
```

### 1.3 Colab 기본

1. [colab.research.google.com](https://colab.research.google.com) → 새 노트북.
2. **런타임 → 런타임 유형 변경 → T4 GPU** 선택. 이걸 빼먹으면 CPU로 돌아 수십 배 느리다.
3. 셀 안의 `!`는 터미널 명령, `%cd`는 폴더 이동이다.
4. Colab은 오래 방치하면 연결이 끊기고 `/content`의 파일이 사라진다. **결과는 항상 Drive에 저장되도록** 코드가 짜여 있고, 끊겨도 같은 명령을 다시 실행하면 마지막 체크포인트부터 이어서 학습한다.

**표준 시작 셀** — 세션을 열 때마다 이 셀부터 실행한다.

```python
from google.colab import drive
drive.mount('/content/drive')

!rm -rf /content/sr && git clone https://github.com/<A계정>/sr-freq-aware-loss.git /content/sr
%cd /content/sr
!pip -q install -r requirements.txt
!mkdir -p /content/data && cp -r /content/drive/MyDrive/SR_project/data/* /content/data/ 2>/dev/null; ls /content/data
!nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
```

`nvidia-smi` 결과에 `Tesla T4`가 보이면 준비 완료다(1일차 오전에는 아직 data가 비어 있어도 정상).

### 1.4 인터페이스 합의 (10분)

두 사람의 코드가 만나는 지점은 아래 세 가지뿐이다. 이것만 지키면 서로 기다리지 않고 따로 작업할 수 있다.

- [ ] **손실 함수**: `SRLoss(...)` 객체를 `loss, parts = crit(pred, target)`으로 호출한다. `loss`는 역전파용 텐서, `parts`는 `{'mse': 값, 'edge': 값, 'freq': 값}` 딕셔너리.
- [ ] **평가 함수**: `evaluate_pair(sr, hr, scale=4, full=True)`가 `{'psnr', 'edge_psnr', 'ssim', ...}` 딕셔너리를 반환한다. `full=False`면 PSNR과 에지 PSNR만 빠르게 계산한다.
- [ ] **결과 폴더**: `runs/<실험이름>/seed<시드>/` 안에 `best.pth`, `last.pth`, `log.csv`, `args.json`, `summary.json`이 생긴다.

---

## 2. 팀원 A 가이드: 파이프라인 · 실험 운영

A는 "실험이 같은 조건으로, 끊김 없이, 기록이 남게 돌아가는 것"을 책임진다. A의 결과물이 곧 보고서의 **실험 설정 표, 결과 표, 비용(파라미터 수·시간) 표**가 된다.

### A-1. 1일차 10–13시: 데이터와 모델

**할 일**

1. `prepare_data.py`로 데이터를 Drive에 저장한다(다운로드 10~20분, 그동안 2~4번 진행).
2. `src/data.py`, `src/model.py`, `src/__init__.py`(빈 파일), `requirements.txt`, `.gitignore`를 만든다.
3. `feat/data` 브랜치로 PR을 올리고 B에게 리뷰를 받는다.

**방법: 데이터 준비 (Colab에서 처음 한 번만)**

PC에서 아래 `prepare_data.py`를 저장소에 추가해 push한 뒤, Colab 표준 시작 셀을 실행하고 다음을 실행한다.

```python
!python prepare_data.py --drive /content/drive/MyDrive/SR_project/data
```

끝나면 Drive의 `SR_project/data`에 `DIV2K_train100`(100장), `DIV2K_val10`(10장), `Set5`(5장), `Set14`(14장)가 생긴다. DIV2K 서버가 응답하지 않으면 Kaggle에서 "DIV2K" 데이터셋을 받아 같은 폴더 구조로 올리면 된다.

**코드: `prepare_data.py`**

```python
# prepare_data.py
"""데이터 준비(처음 한 번만). DIV2K 학습 100장·검증 10장, Set5, Set14를 Drive에 저장한다.
Colab: python prepare_data.py --drive /content/drive/MyDrive/SR_project/data"""
import argparse
import os
import shutil
import subprocess
import zipfile

DIV2K = 'http://data.vision.ee.ethz.ch/cvl/DIV2K/'
SET5 = ['baby', 'bird', 'butterfly', 'head', 'woman']
SET14 = ['baboon', 'barbara', 'bridge', 'coastguard', 'comic', 'face', 'flowers', 'foreman',
         'lenna', 'man', 'monarch', 'pepper', 'ppt3', 'zebra']


def extract(zip_path, inner, names, dst):
    os.makedirs(dst, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        for n in names:
            with z.open(f'{inner}/{n}') as src, open(os.path.join(dst, n), 'wb') as out:
                shutil.copyfileobj(src, out)
    print(f'[ok] {dst}: {len(os.listdir(dst))}장')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--drive', default='/content/drive/MyDrive/SR_project/data')
    p.add_argument('--tmp', default='/content/tmp')
    a = p.parse_args()
    os.makedirs(a.tmp, exist_ok=True)
    for zname in ('DIV2K_train_HR.zip', 'DIV2K_valid_HR.zip'):
        zp = os.path.join(a.tmp, zname)
        if not os.path.exists(zp):
            subprocess.run(['wget', '-q', '--show-progress', '-c', DIV2K + zname, '-O', zp], check=True)
    extract(f'{a.tmp}/DIV2K_train_HR.zip', 'DIV2K_train_HR',
            [f'{i:04d}.png' for i in range(1, 101)], f'{a.drive}/DIV2K_train100')
    extract(f'{a.tmp}/DIV2K_valid_HR.zip', 'DIV2K_valid_HR',
            [f'{i:04d}.png' for i in range(801, 811)], f'{a.drive}/DIV2K_val10')

    repo = os.path.join(a.tmp, 'SelfExSR')   # Set5/Set14 표준 HR 영상 사본
    if not os.path.exists(repo):
        subprocess.run(['git', 'clone', '--depth', '1', '--filter=blob:none', '--sparse',
                        'https://github.com/jbhuang0604/SelfExSR.git', repo], check=True)
        subprocess.run(['git', '-C', repo, 'sparse-checkout', 'set',
                        'data/Set5/image_SRF_4', 'data/Set14/image_SRF_4'], check=True)
    for set_, names in (('Set5', SET5), ('Set14', SET14)):
        dst = f'{a.drive}/{set_}'
        os.makedirs(dst, exist_ok=True)
        for i, n in enumerate(names, 1):
            shutil.copy(f'{repo}/data/{set_}/image_SRF_4/img_{i:03d}_SRF_4_HR.png', f'{dst}/{n}.png')
        print(f'[ok] {dst}: {len(os.listdir(dst))}장')


if __name__ == '__main__':
    main()
```

**코드: `src/data.py`**

```python
# src/data.py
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
```

**코드: `src/model.py`**

```python
# src/model.py
import torch.nn as nn
import torch.nn.functional as F


class SRCNN(nn.Module):
    """SRCNN 9-1-5 구조. LR을 bicubic으로 먼저 키운 뒤 3개 합성곱으로 보정한다."""

    def __init__(self, scale=4, channels=3):
        super().__init__()
        self.scale = scale
        self.conv1 = nn.Conv2d(channels, 64, kernel_size=9, padding=4)  # 특징 추출
        self.conv2 = nn.Conv2d(64, 32, kernel_size=1)                   # 비선형 매핑
        self.conv3 = nn.Conv2d(32, channels, kernel_size=5, padding=2)  # 복원

    def forward(self, lr):
        x = F.interpolate(lr, scale_factor=self.scale, mode='bicubic', align_corners=False)
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        return self.conv3(x)


def count_params(model):
    return sum(p.numel() for p in model.parameters())
```

**코드: `requirements.txt`, `.gitignore`**

```text
# requirements.txt
# Colab에는 torch, torchvision이 이미 설치되어 있다
torch>=2.0
numpy
pillow
opencv-python
scikit-image
matplotlib
pandas
pytest
```

```text
# .gitignore
*.pth
!samples/*.pth
data/
runs/
logs/
cmds/
__pycache__/
.ipynb_checkpoints/
demo_out/
```

**이해 확인 질문** (보고서 "실험 설정" 절의 재료가 된다)

1. *왜 LR 좌표를 먼저 뽑는가?* HR 좌표를 먼저 뽑아 4로 나누면 나머지가 버려져 최대 3픽셀 어긋난다. 어긋난 정답을 학습하면 특히 에지 손실이 잘못된 경계선을 배운다.
2. *mod-crop은 왜 하는가?* HR 크기가 4의 배수가 아니면 LR을 4배 키웠을 때 HR과 크기가 맞지 않는다.
3. *`repeat=100`은 무엇인가?* 한 에폭에 이미지마다 무작위 패치 100개를 뽑는다. 이게 없으면 30에폭이 겨우 약 190 iteration이라 모델이 거의 학습되지 않는다.
4. *SRCNN 파라미터 수는?* 15,616 + 2,080 + 2,403 = **20,099개**. 손실만 바꾸므로 모든 실험에서 같다.

**완료 기준**

- [ ] Drive에 4개 데이터 폴더가 있고 장수가 맞다(100, 10, 5, 14).
- [ ] PR이 병합되었다.

### A-2. 1일차 14–18시: 학습 코드와 Baseline

**할 일**

1. `train.py`를 추가한다. B의 `losses.py`, `metrics.py`가 병합된 뒤여야 실행된다.
2. Colab에서 `pytest`로 B의 테스트를 함께 확인한다.
3. **스모크 테스트**(아주 짧게 돌려 오류만 확인)를 한다.
4. **Baseline 시드 42**를 본 설정(30에폭)으로 학습한다. 이것이 Phase 0이자 Phase 2의 Baseline 시드 42다.
5. 학습 시간을 실측해 B와 공유한다.

**코드: `train.py`**

```python
# train.py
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
```

**방법: Colab에서 순서대로 실행**

```python
# 1) 테스트 (B의 코드 검증). 7개 모두 passed여야 한다
!pytest -q tests

# 2) 스모크 테스트: 2에폭, 패치 적게. 1~2분 안에 오류 없이 끝나면 통과
!python train.py --exp smoke --epochs 2 --repeat 2 --out /content/smoke_runs

# 3) Baseline 시드 42 본 학습 (Phase 0). 로그가 화면에 에폭마다 찍힌다
!python train.py --exp baseline --seed 42
```

로그 한 줄의 의미는 다음과 같다.

```
epoch=2 | minutes=1.8 | lr=0.0001 | loss_mse=0.0041 | val_psnr=27.1234 | val_edge_psnr=22.0011
```

`loss_mse`는 점점 줄고, `val_psnr`은 2에폭마다 계산되어 점점 올라가야 한다.

**판단: Baseline이 Bicubic보다 나은가?**

학습이 끝나면 B가 `diagnose.py`로 Bicubic과 비교한다(B-2). DIV2K 검증셋에서 **Baseline의 PSNR이 Bicubic보다 낮다면** 학습이 부족한 것이다. 이때는 둘이 상의해 `--lr 3e-4`처럼 공통 설정을 바꾸고 **모든 실험에 똑같이** 적용한다. 공통 설정을 바꾸는 것 자체는 공정성에 문제가 없지만, 반드시 제안서 4.1절과 보고서에 기록한다.

**이해 확인 질문**

1. *시드를 왜 모델 생성 직전에 고정하는가?* 데이터 로딩 등 앞선 과정이 난수를 쓰면 초기 가중치가 실험마다 달라진다. 직전에 고정해야 같은 시드의 모든 실험이 같은 초기 가중치에서 출발한다.
2. *`best.pth`와 `last.pth`의 차이는?* `best.pth`는 검증 PSNR이 가장 높았던 가중치(평가용), `last.pth`는 마지막 상태 전체(이어서 학습용)다.
3. *`calibrate`는 무엇을 하는가?* 추가 손실 항의 크기를 MSE와 맞춰, λ = 0.1이 정말 "10% 비중"이 되게 한다(제안서 3.4절).

**완료 기준**

- [ ] `pytest` 7개 통과, 스모크 테스트 통과.
- [ ] Drive의 `runs/baseline/seed42/`에 `best.pth`, `log.csv`, `summary.json`이 있다.
- [ ] 1회 학습 시간(`summary.json`의 `minutes`)을 B에게 알렸다.

### A-3. 2일차 09–12시: Phase 1 분담 실행

**할 일**: B가 결정할 수 있도록 짧은 탐색 실험(10에폭) 11개를 두 계정으로 나눠 빠르게 돌린다. 3단계로 나뉘며, 각 단계의 결과를 보고 B가 다음 단계 값을 정한다.

**코드: `scripts/make_phase.py`, `scripts/run_parallel.sh`**

```python
# scripts/make_phase.py
"""실험 명령 목록을 만들어 cmds/<단계>_A.txt, cmds/<단계>_B.txt 로 나눠 저장한다(A·B 계정에 하나씩).
예) python scripts/make_phase.py stage1
    python scripts/make_phase.py stage2 --alpha 2
    python scripts/make_phase.py stage3 --l1 0.1 --l2 0.1 --alpha 2
    python scripts/make_phase.py phase2 --l1 0.1 --l2 0.1 --alpha 2 --comb 0.5"""
import argparse
import os

P1 = '--epochs 10'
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
```

```bash
# scripts/run_parallel.sh
#!/bin/bash
# 명령 목록 파일의 각 줄을 N개씩 동시에 실행한다.  사용법: bash scripts/run_parallel.sh cmds/stage1_A.txt 2
mkdir -p logs
grep -v '^\s*#' "$1" | grep -v '^\s*$' | xargs -d '\n' -P "${2:-2}" -I{} bash -c '{}'
echo "[all done] $1"
```

**방법**

PC에서 위 두 파일을 push한 뒤, **A와 B 각자의 Colab**에서 표준 시작 셀을 실행하고 자기 몫(A는 `_A`, B는 `_B`)을 돌린다. 한 세션에서 2개씩 동시에 돌리므로 두 계정이면 4개가 동시에 돌아간다.

```python
# 1단계: Baseline(10에폭), Sobel λ1 3개, α 2개 → 6개
!python scripts/make_phase.py stage1
!nohup bash scripts/run_parallel.sh cmds/stage1_A.txt 2 > logs_stage1.out 2>&1 &   # B는 stage1_B.txt
```

`nohup ... &`는 실험을 뒤에서 돌리고 셀을 바로 끝내 준다. 진행 상황은 다른 셀에서 확인한다.

```python
!tail -n 2 logs/*.log          # 각 실험의 마지막 로그
!ls /content/drive/MyDrive/SR_project/runs/*/seed42/summary.json   # 끝난 실험 목록
```

1단계가 끝나면 B가 α를 정해 알려 준다. 그 값으로 2단계를, 그다음 λ₁·λ₂를 받아 3단계를 돌린다.

```python
!python scripts/make_phase.py stage2 --alpha 2            # B가 정한 α
!nohup bash scripts/run_parallel.sh cmds/stage2_A.txt 2 > logs_stage2.out 2>&1 &

!python scripts/make_phase.py stage3 --l1 0.1 --l2 0.1 --alpha 2   # B가 정한 값
!nohup bash scripts/run_parallel.sh cmds/stage3_A.txt 2 > logs_stage3.out 2>&1 &
```

**주의**

- Colab 탭을 닫지 말고 가끔 `tail` 셀을 실행한다. 연결이 끊기면 같은 `run_parallel.sh` 명령을 다시 실행하면 된다. 끝난 실험은 건너뛰고, 중간에 멈춘 실험은 이어서 학습한다.
- 두 사람이 같은 실험을 동시에 돌리지 않도록 `_A`, `_B` 파일을 반드시 나눠 쓴다.

**완료 기준**

- [ ] `runs/` 아래 `p1_` 로 시작하는 실험 11개에 모두 `summary.json`이 있다.
- [ ] 12시에 B와 최종 λ₁, λ₂, α, 결합 배율을 확정하고 보고서용 메모에 적었다.

### A-4. 2일차 13시 ~ 3일차 12시: Phase 2 Ablation과 테스트 평가

**할 일**

1. 확정된 값으로 Phase 2 명령을 만들어 두 계정으로 나눠 돌린다(새 학습 12회).
2. 모두 끝나면 `eval.py`로 테스트셋(Set5, Set14)을 평가한다.
3. 결과 표 초안을 만든다.

**방법: Phase 2 실행**

```python
# --l1, --l2: Sobel·FFT 단독 실험의 최적 λ / --comb: 결합 모델에 곱할 배율(stage3 결과)
!python scripts/make_phase.py phase2 --l1 0.1 --l2 0.1 --alpha 2 --comb 0.5    # 확정값으로 바꾼다
!nohup bash scripts/run_parallel.sh cmds/phase2_A.txt 2 > logs_phase2.out 2>&1 &  # B는 phase2_B.txt
```

12회 × 약 30분 ÷ 동시 4개 ≈ 1.5~2시간이다(실측 시간에 따라 다르다). 2일차 저녁까지 끝나면 3일차 아침에 바로 평가할 수 있다.

**코드: `eval.py`**

```python
# eval.py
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
```

**방법: 평가 실행 (3일차 아침, 한 계정에서)**

```python
!python eval.py --exps baseline sobel fft_naive fft_weighted combined \
    --out /content/drive/MyDrive/SR_project/results
```

생기는 파일과 쓰임새는 다음과 같다.

| 파일 | 내용 | 보고서 쓰임 |
| --- | --- | --- |
| `summary.csv` | 세트·실험별 지표의 평균과 표준편차(시드 3개) | Ablation 결과 표 |
| `per_seed.csv` | 시드별 평균 지표 | 시드별 개선 부호 일치 확인 |
| `per_image.csv` | 이미지별 지표 | 이미지별 분석, 사례 선정 |
| `cost.csv` | 파라미터 수, 추론 시간(ms), 학습 시간(분) | 비용 표 (필수 보고) |
| `sr/<세트>/<실험>/*.png` | 시드 42 복원 영상 | B의 그림 재료 |

**결과 표 만드는 법**

`summary.csv`에서 Set5, Set14 각각의 PSNR, SSIM, 에지 PSNR을 옮긴다. 형식은 "평균 ± 표준편차"이고, Baseline 대비 차이를 함께 적는다. 그다음 `per_seed.csv`에서 시드별로 "Proposed − Baseline"을 계산해, 세 시드 모두 같은 부호인지 확인한다. 이 결과가 "개선이 우연이 아니다"라는 근거가 된다.

**완료 기준**

- [ ] `runs/`에 Phase 2 실험이 모두 끝났다(`baseline` 3개, `sobel` 3개, `fft_naive` 1개, `fft_weighted` 3개, `combined` 3개).
- [ ] `results/`에 CSV 4개와 `sr/` 폴더가 있다.
- [ ] 결과 표 초안을 B와 공유했다.

### A-5. 3일차 13–18시: README, samples, 결과 서술

**할 일**

1. 제출용 `samples/` 폴더를 만든다: Set5의 `butterfly.png`, `baby.png`와 최종 모델 가중치(`runs/combined/seed42/best.pth`를 `samples/proposed.pth`로 복사, 약 80KB), Baseline 가중치(`samples/baseline.pth`).
2. `infer.py`를 추가하고 동작을 확인한다.
3. `README.md`를 작성한다(아래 템플릿).
4. Drive의 `results/` CSV와 그림을 PC로 내려받아 저장소 `results/`에 커밋한다(`.pth`와 `sr/` 폴더 전체는 커밋하지 않는다).
5. 보고서의 "실험 설정", "정량 결과", "비용", "한계" 절을 쓴다.

**코드: `infer.py`**

```python
# infer.py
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
```

```python
!python infer.py --ckpt samples/proposed.pth --input samples/butterfly.png
```

**README 템플릿**

````markdown
# 주파수 인지 손실을 통한 SRCNN 초해상화 성능 개선

SRCNN의 구조는 그대로 두고 손실 함수에 Sobel 에지 손실과 주파수 가중 FFT 손실을 추가해
경계선·텍스처 복원을 개선한 영상처리 기말 프로젝트입니다.

## 실행 환경
- Google Colab, T4 GPU / Python 3.10+, PyTorch 2.x
- 라이브러리: `pip install -r requirements.txt`

## 빠른 동작 확인 (GPU 없이도 가능, 약 10초)
```bash
pip install -r requirements.txt
python infer.py --ckpt samples/proposed.pth --input samples/butterfly.png
```
`demo_out/`에 LR, Bicubic, SR, HR 영상이 저장되고 PSNR이 출력됩니다.

## 전체 재현
1. 데이터: `python prepare_data.py --drive <저장 경로>`
2. 테스트: `pytest -q tests`
3. 학습 예: `python train.py --exp combined --lam_edge <λ1> --lam_freq <λ2> --alpha <α> --seed 42`
4. Ablation 전체: `python scripts/make_phase.py phase2 --l1 <λ1> --l2 <λ2> --alpha <α> --comb <배율>` 후 `bash scripts/run_parallel.sh cmds/phase2_A.txt 2` (B 계정은 `phase2_B.txt`)
5. 평가: `python eval.py --exps baseline sobel fft_naive fft_weighted combined`
6. 그림: `python visualize.py -h`

## 파일 구성
(0.5절 구조 표를 붙여 넣는다)

## 주요 결과
(Set5/Set14 결과 표 요약)
````

**완료 기준**

- [ ] `infer.py` 데모가 다른 사람 PC(또는 새 Colab)에서도 README 순서대로 실행된다.
- [ ] 저장소에 samples, results, README가 모두 있다.

---

## 3. 팀원 B 가이드: 손실 함수 · 평가 · 분석

B는 "무엇을 왜 바꾸는지, 그리고 바뀐 결과가 무엇을 뜻하는지"를 책임진다. B의 결과물이 보고서의 **문제 진단, 제안 방법 원리, 시각적 분석** 절이 된다.

### B-1. 1일차 10–13시: 손실 함수, 평가 지표, 테스트

**할 일**

1. `src/losses.py`, `src/metrics.py`, `tests/test_core.py`를 만든다.
2. `feat/losses` 브랜치로 PR을 올리고 A에게 리뷰를 받는다. A의 `train.py`가 이 두 파일을 쓰므로 **12시까지 병합**하는 것이 목표다.
3. A의 `data.py`, `model.py` PR을 리뷰한다.

**코드: `src/losses.py`**

```python
# src/losses.py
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
```

**코드: `src/metrics.py`**

```python
# src/metrics.py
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
```

**코드: `tests/test_core.py`**

```python
# tests/test_core.py
"""핵심 가정 검증. Colab에서: !pytest -q tests"""
import random
import sys
import os

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import aligned_random_crop, augment
from src.losses import SRLoss, edge_loss, freq_loss, naive_fft_loss
from src.model import SRCNN, count_params


def test_parseval_alpha0_equals_mse():
    x, y = torch.rand(2, 3, 96, 96), torch.rand(2, 3, 96, 96)
    mse = torch.nn.functional.mse_loss(x, y)
    assert torch.allclose(freq_loss(x, y, alpha=0.0), mse, rtol=1e-4)


def test_magnitude_fft_not_larger_than_mse():
    x, y = torch.rand(2, 3, 96, 96), torch.rand(2, 3, 96, 96)
    assert naive_fft_loss(x, y) <= torch.nn.functional.mse_loss(x, y) + 1e-6


def test_weighted_fft_emphasizes_high_freq():
    base = torch.rand(1, 1, 64, 64)
    yy, xx = torch.meshgrid(torch.arange(64.), torch.arange(64.), indexing='ij')
    low = base + 0.1 * torch.sin(2 * np.pi * xx / 64)         # 저주파 오차
    high = base + 0.1 * torch.sin(2 * np.pi * 28 * xx / 64)   # 고주파 오차
    assert freq_loss(high, base, 1.0) > 5 * freq_loss(low, base, 1.0)


def test_losses_zero_and_finite_grad():
    x = torch.rand(2, 3, 32, 32, requires_grad=True)
    t = x.detach().clone()
    for loss in (edge_loss(x, t), freq_loss(x, t), naive_fft_loss(x, t)):
        assert loss.item() < 1e-8
        loss.backward()
        assert torch.isfinite(x.grad).all()


def test_crop_alignment():
    lr = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    hr = np.repeat(np.repeat(lr, 4, axis=0), 4, axis=1)   # LR 픽셀 하나 = HR 4x4 블록
    rng = random.Random(0)
    for _ in range(20):
        hp, lp = aligned_random_crop(hr, lr, 96, 4, rng)
        hp, lp = augment(hp, lp, rng)
        assert np.array_equal(hp, np.repeat(np.repeat(lp, 4, axis=0), 4, axis=1))


def test_model_shape_and_params():
    m = SRCNN(4)
    assert m(torch.rand(1, 3, 24, 24)).shape == (1, 3, 96, 96)
    assert count_params(m) == 20099


def test_calibration_positive():
    class Fake:
        def __len__(self): return 10
        def sample(self, i, rng):
            hr = torch.rand(3, 96, 96)
            return torch.nn.functional.avg_pool2d(hr[None], 4)[0], hr
    k = SRLoss(0.1, 0.1).calibrate(Fake(), 'cpu', n_batches=2, batch=4)
    assert k['edge'] > 0 and k['freq'] > 0
```

**이해 확인 질문** (보고서 "제안 방법" 절의 재료가 된다)

1. *`freq_loss`에서 `alpha=0`이면 왜 MSE와 같은가?* `norm='ortho'` FFT는 에너지를 보존하므로(Parseval 정리) 주파수 영역의 오차 제곱합이 픽셀 영역의 오차 제곱합과 같다. 가중치가 모두 1이면 그대로 MSE다. `test_parseval_alpha0_equals_mse`가 이것을 확인한다.
2. *단순 FFT 손실(`naive_fft_loss`)은 왜 효과가 약한가?* 크기만 비교하면 삼각부등식 때문에 값이 픽셀 MSE보다 작거나 같다. 고주파를 더 강조하지 않고, 위상(위치 정보)도 버린다.
3. *`d.real**2 + d.imag**2`를 쓰고 `abs()`를 안 쓰는 이유는?* 복소수 `abs()`는 값이 0일 때 기울기가 정의되지 않아 학습 중 NaN이 날 수 있다. 제곱합은 어디서나 미분 가능하다.
4. *평가를 왜 Y 채널에서, 테두리 4픽셀을 빼고 하는가?* SR 논문들의 표준 관례라서 다른 연구와 같은 방식으로 측정하기 위해서다. 사람 눈은 밝기(Y)에 가장 민감하고, 테두리는 패딩 때문에 품질이 불안정하다.
5. *에지 PSNR은 어떻게 계산하는가?* HR의 Y 채널에 Canny 에지 검출을 적용하고 3×3로 팽창한 마스크 위의 픽셀만으로 PSNR을 계산한다.

**완료 기준**

- [ ] PR이 12시 전후로 병합되었다.
- [ ] (오후에 A와 함께) Colab에서 `pytest -q tests` 7개 통과.

### B-2. 1일차 14–18시: 진단 실험과 이론 그림

**할 일**

1. `diagnose.py`를 만든다.
2. 기다리는 동안 이론 그림(가중치 함수 비교)을 만들고, 보고서 "배경 및 문제 정의" 절 초안을 쓴다.
3. A의 Baseline 학습이 끝나면 진단을 실행하고 결과를 해석한다.
4. Baseline이 Bicubic보다 나은지 A와 함께 판단한다(A-2의 판단 기준).

**코드: `diagnose.py`**

```python
# diagnose.py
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
```

**방법**

```python
# 이론 그림 (학습 결과 없이도 바로 실행 가능) — visualize.py는 B-4에서 추가한다
!python visualize.py weights --save /content/drive/MyDrive/SR_project/results/fig_weights.png

# Baseline 학습이 끝난 뒤
!python diagnose.py --ckpt /content/drive/MyDrive/SR_project/runs/baseline/seed42/best.pth \
    --out /content/drive/MyDrive/SR_project/results/diagnosis
```

> `visualize.py`의 코드는 B-4에 있다. `weights` 그림을 오늘 만들려면 B-4의 `visualize.py`를 미리 추가해 두면 된다.

**결과 읽는 법**

| 출력 | 예상 결과 | 보고서에 쓸 문장 예 |
| --- | --- | --- |
| `edge_flat_mse_ratio` | 1보다 훨씬 큼(Bicubic 기준 Set5에서 약 10배) | "에지 영역의 픽셀당 오차가 평탄 영역의 약 N배였다" |
| `d1_error_map.png` | 밝은 오차가 주황색 에지 위에 몰림 | "오차가 경계선에 집중되었다" |
| `d3_spectrum.png` | 빨간 SRCNN 곡선이 고주파(오른쪽)에서 검은 HR 곡선보다 아래로 처짐 | "고주파 에너지가 복원되지 않았다" |
| `d4_bands.png` | 저대역은 상대 오차가 거의 0, 고대역은 상대 오차가 큼 | "고주파 정보는 대부분 잃었지만 MSE에서 차지하는 비중은 작았다" (핵심 그림) |
| `d5_parseval.csv` | `pixel_mse`와 `fft_mse_alpha0`이 같고, `magnitude_fft_mse`는 더 작음 | "단순 FFT 손실은 MSE와 같거나 약한 신호만 준다" |

참고로 Bicubic만으로 미리 계산해 보면 Set5에서 저대역 상대 오차는 약 0.002, 고대역은 약 0.79다. 고주파 정보를 거의 다 잃는데도 전체 오차에서 고대역의 비중은 약 27%에 그친다. SRCNN도 비슷한 경향이 나오면 제안서 1.1절의 주장이 데이터로 확인된 것이다.

**완료 기준**

- [ ] `results/diagnosis/`에 그림 3개(d1, d3, d4)와 CSV 2개가 있다.
- [ ] 진단 결과를 3~5문장으로 정리해 A와 공유했다.

### B-3. 2일차 09–12시: Phase 1 분석과 값 결정

**할 일**: A와 함께 Phase 1을 자기 계정으로 분담 실행하면서(A-3의 명령에서 `_B` 파일 사용), 각 단계가 끝날 때마다 결과를 분석해 다음 값을 정한다.

**선택 규칙** (제안서 4.3절, 결과를 보기 전에 정한 규칙)

> 기준 Baseline(10에폭) 대비 검증 PSNR 하락이 0.05 dB 이내인 값 중, 검증 에지 PSNR이 가장 높은 값.

`visualize.py sweep`이 이 규칙을 자동으로 적용해 `selected` 열에 `True`를 표시한다.

**방법**

```python
R = '/content/drive/MyDrive/SR_project'
# 1단계 후: λ1 선택
!python visualize.py sweep --runs {R}/runs --base p1_base --param lam_edge \
    --exps p1_sobel_0.01 p1_sobel_0.1 p1_sobel_1 --save {R}/results/sweep_lam_edge.png
# 1단계 후: α 선택
!python visualize.py sweep --runs {R}/runs --base p1_base --param alpha \
    --exps p1_alpha1 p1_alpha2 --save {R}/results/sweep_alpha.png
# 2단계 후: λ2 선택 (λ2 = 0.1은 고른 α의 p1_alpha 실험을 그대로 쓴다. 예: α=2 → p1_alpha2)
!python visualize.py sweep --runs {R}/runs --base p1_base --param lam_freq \
    --exps p1_fft_0.01 p1_alpha2 p1_fft_1 --save {R}/results/sweep_lam_freq.png
# 3단계 후: 결합 배율 선택
!python visualize.py sweep --runs {R}/runs --base p1_base --param lam_edge \
    --exps p1_comb_x0.5 p1_comb_x1 p1_comb_x2 --save {R}/results/sweep_comb.png
```

> 실험 이름의 숫자는 `make_phase.py`가 `1.0`을 `1`로 줄여 쓴다(`p1_sobel_1`). `ls {R}/runs`로 실제 이름을 확인한다.

**판단 요령**

- 규칙으로 고른 값이 범위의 끝(예: λ = 1.0)이면 더 큰 값이 나을 수도 있다는 뜻이다. 시간이 없으므로 그대로 쓰고, 보고서 한계에 "탐색 범위 끝에서 최적이 나와 더 넓은 탐색이 필요하다"고 적는다.
- 모든 값이 PSNR을 0.05 dB 넘게 떨어뜨리면 규칙에 맞는 값이 없다. 이때 코드는 PSNR이 가장 높은 값을 고른다. 이것 자체가 "에지 손실이 PSNR과 trade-off 관계"라는 분석 거리다.
- 결합 대각선에서는 ×0.5가 이길 것으로 예상된다(두 손실이 중간 대역을 겹쳐 강조하므로). 실제로 그런지 확인해 기록한다.

**완료 기준**

- [ ] sweep 그림·CSV 4쌍이 `results/`에 있다.
- [ ] **12시에 최종 값 4개를 A에게 전달**했다: λ₁(Sobel 단독 최적), λ₂(FFT 단독 최적), α, 결합 배율(×0.5, ×1, ×2 중 하나). 단독 실험은 λ₁, λ₂를 그대로 쓰고, 결합 모델만 두 값에 배율을 곱한다.

### B-4. 2일차 13시 ~ 3일차 12시: 시각화와 분석

**할 일**

1. `visualize.py`를 추가한다(아직 안 했다면).
2. Phase 2가 도는 동안 보고서 "제안 방법" 절(원리, 수식, 가중치 그림)을 쓴다.
3. 3일차 아침 A의 `eval.py`가 끝나면 그림을 모두 만든다.
4. 성공·실패 사례를 분석한다.
5. (선택) Phase 3: 시간이 남으면 Sobel 대신 Laplacian으로 1회 학습해 비교한다.

**코드: `visualize.py`**

```python
# visualize.py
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

from src.metrics import psnr, radial_profile, rgb_to_y, shave

LABEL = {'bicubic': 'Bicubic', 'baseline': 'Baseline', 'sobel': 'Sobel', 'fft_naive': 'Naive FFT',
         'fft_weighted': 'Weighted FFT', 'combined': 'Proposed', 'hr': 'HR'}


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
    """두 방법의 오차 맵을 같은 색 범위로 나란히."""
    hr_y = rgb_to_y(load(a.root, a.set, 'hr', a.image))
    fig, ax = plt.subplots(1, len(a.methods), figsize=(5 * len(a.methods), 4.6))
    for i, m in enumerate(a.methods):
        e = np.abs(rgb_to_y(load(a.root, a.set, m, a.image)) - hr_y)
        im = ax[i].imshow(e, cmap='inferno', vmin=0, vmax=a.vmax)
        ax[i].set_title(f'|{LABEL.get(m, m)} - HR|'); ax[i].axis('off')
    plt.colorbar(im, ax=ax, fraction=0.03)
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
                    if hy[sl].std() < 10:    # 평탄한 타일은 제외
                        continue
                    found.append((psnr(py[sl], hy[sl]) - psnr(by[sl], hy[sl]), set_, im, yy, xx))
    found.sort()
    picks = [('failure', c) for c in found[:3]] + [('success', c) for c in found[-3:][::-1]]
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
    plt.figure(figsize=(6.4, 4.4))
    plt.plot(c, sob / sob.max(), 'k-', lw=2, label='Sobel (radial mean, normalized)')
    for al in a.alphas:
        plt.plot(c, c ** al, '--', label=f'weighted FFT  r^{al:g}')
    plt.xlabel('normalized frequency radius r (0 = DC, 1 = corner)'); plt.ylabel('relative weight')
    plt.title('Which frequencies each loss emphasizes'); plt.legend(); plt.grid(alpha=0.3)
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
    s = sub.add_parser('spectrum', parents=[common]); s.add_argument('--set', required=True)
    s.add_argument('--methods', nargs='+', default=['hr', 'bicubic', 'baseline', 'sobel', 'fft_weighted', 'combined'])
    s = sub.add_parser('cases', parents=[common]); s.add_argument('--sets', nargs='+', default=['Set5', 'Set14'])
    s.add_argument('--base', default='baseline'); s.add_argument('--prop', default='combined')
    s.add_argument('--tile', type=int, default=64)
    for name in ('curves', 'sweep'):
        s = sub.add_parser(name, parents=[common])
        s.add_argument('--runs', default='/content/drive/MyDrive/SR_project/runs')
        s.add_argument('--exps', nargs='+', required=True); s.add_argument('--seed', type=int, default=42)
        if name == 'sweep':
            s.add_argument('--base', required=True); s.add_argument('--param', required=True)
    s = sub.add_parser('weights', parents=[common]); s.add_argument('--alphas', nargs='+', type=float, default=[1, 2])
    a = p.parse_args()
    {'compare': compare, 'errmap': errmap, 'spectrum': spectrum, 'cases': cases,
     'curves': curves, 'sweep': sweep, 'weights': weights}[a.cmd](a)
    print('[saved]', a.save)


if __name__ == '__main__':
    main()
```

**방법: 그림 만들기 (3일차, eval.py 이후)**

```python
R = '/content/drive/MyDrive/SR_project/results'
!python visualize.py compare --root {R} --set Set5 --image butterfly --box 100 100 64 --save {R}/fig_compare_butterfly.png
!python visualize.py compare --root {R} --set Set14 --image baboon --box 200 150 80 --save {R}/fig_compare_baboon.png
!python visualize.py errmap --root {R} --set Set5 --image butterfly --save {R}/fig_errmap.png
!python visualize.py spectrum --root {R} --set Set14 --save {R}/fig_spectrum.png
!python visualize.py cases --root {R} --save {R}/fig_cases.png
!python visualize.py curves --exps baseline sobel fft_weighted combined --save {R}/fig_curves.png
```

`--box x y 크기`는 확대할 위치다. 처음엔 예시 값으로 그려 보고, 경계선이나 무늬가 잘 보이는 곳으로 조정한다. 확대할 위치는 한번 정하면 모든 방법에 똑같이 쓰인다.

**만들 그림과 보고서 위치**

| 그림 | 보고서 위치 | 해석 포인트 |
| --- | --- | --- |
| `fig_weights.png` | 제안 방법 3.3 | Sobel은 중간 대역에서 최대이고 최고 주파수에서 0, r^α는 고주파로 갈수록 커짐 → 역할 분담 |
| `d1`, `d3`, `d4` | 문제 진단 | 오차가 에지·고주파에 집중 |
| `sweep_*.png` | 실험 설계 / 결과 | λ가 커질 때 PSNR과 에지 PSNR의 trade-off |
| `fig_compare_*.png` | 시각적 분석 | butterfly는 경계선, baboon은 털 텍스처 |
| `fig_errmap.png` | 시각적 분석 | 오차가 어디서 줄었는지 |
| `fig_spectrum.png` | 시각적 분석 | 제안 모델 곡선이 HR에 더 가까운지 |
| `fig_cases.png` + `.csv` | 성공·실패 사례 | 규칙으로 고른 타일 6개. 실패 원인 분류 |
| `fig_curves.png` | 부록 | 수렴 안정성 |

**실패 사례 분석 방법**

`fig_cases.png`의 실패 타일 3개를 보고 다음 중 무엇인지 분류한다.

- **링잉**: 경계선 옆에 물결 같은 줄무늬. 미분·고역 강조가 경계 주변 진동을 키운 것이다.
- **과도한 샤프닝**: 경계가 HR보다 더 진하고 날카롭다.
- **가짜 텍스처**: HR에 없는 잔무늬. `per_image.csv`의 `hf_energy_ratio`가 1보다 크면 이 경우다.
- **원래 어려운 영역**: Baseline과 제안 모델 모두 크게 틀리는 아주 미세한 무늬(×4 배율의 한계).

**(선택) Phase 3: Sobel vs Laplacian**

```python
!python train.py --exp laplacian --edge_op laplacian --lam_edge <확정 λ1> --seed 42
!python eval.py --exps sobel laplacian --seeds 42 --out /content/drive/MyDrive/SR_project/results_phase3
```

Laplacian(2차 미분)이 노이즈에 더 민감하다는 강의 내용과 결과가 맞는지 비교한다.

**완료 기준**

- [ ] 위 표의 그림이 모두 `results/`에 있다.
- [ ] 성공·실패 사례 각 3개에 대한 해석 메모가 있다.

### B-5. 3일차 13–18시: 시각 분석과 결론 서술

1. 보고서의 "문제 진단", "제안 방법", "시각적 분석", "결론" 절을 쓴다.
2. 발표 자료의 제안 방법, 시각 분석, 결론 부분을 만든다.
3. A가 쓴 절과 합쳐 전체를 함께 읽고 숫자가 표와 일치하는지 확인한다.

---

## 4. 3일차 오후 공동: 보고서 · 발표 · 제출

### 4.1 보고서 목차와 담당

제출 요구사항(목표·문제 정의, 기법과 원리, 단계별 입력 vs 결과 시각화, 정량·정성 평가)과 평가 기준을 모두 덮는 구성이다.

| 절 | 내용 | 담당 | 재료 |
| --- | --- | --- | --- |
| 1. 목표 및 문제 정의 | SRCNN의 흐림 문제, 1/f 스펙트럼, Parseval 함정 | B | 제안서 1절 |
| 2. 문제 진단 | 오차 맵, 에지/평탄 오차 비, 스펙트럼, 대역별 오차 | B | `diagnosis/` |
| 3. 제안 방법과 동작 원리 | Sobel 손실, 가중 FFT 손실, 주파수 응답 비교, 크기 정규화 | B | 제안서 3절, `fig_weights.png` |
| 4. 실험 설정 | 데이터, 공통 조건, 데이터 처리, 탐색·Ablation 설계 | A | 제안서 4절, `args.json` |
| 5. 하이퍼파라미터 탐색 | 선택 규칙과 결과 | B | `sweep_*` |
| 6. 정량 결과 | Ablation 표(평균 ± 표준편차), 시드별 부호, 비용 표 | A | `summary.csv`, `per_seed.csv`, `cost.csv` |
| 7. 단계별 처리 결과 시각화 | LR → Bicubic → 각 모델 → HR 비교, 오차 맵, 스펙트럼 | B | `fig_compare`, `fig_errmap`, `fig_spectrum` |
| 8. 성공·실패 사례 분석 | 기준에 따라 고른 사례와 원인 | B | `fig_cases` |
| 9. 한계 및 향후 과제 | 제안서 9.3절 + 실제로 관찰된 한계 | A | 결과 전체 |
| 10. 결론 | 핵심 발견 3가지 | 함께 | |

### 4.2 결과가 기대와 다를 때 쓰는 법

성능이 오르지 않아도 분석하면 점수를 받는다. 제안서 9.1절의 시나리오 표에서 실제 결과에 맞는 줄을 찾아 그 해석을 근거와 함께 쓴다. 특히 다음 세 가지는 결과와 상관없이 쓸 수 있는 확실한 발견이다.

1. 진단: MSE에서 고주파 오차의 비중이 작다는 것을 대역별 오차로 보였다.
2. 대조군: 단순 FFT 손실(Exp 3a)이 Baseline과 거의 같다는 것을 이론(Parseval)과 실험으로 보였다.
3. trade-off: λ에 따른 PSNR과 에지 PSNR의 관계를 곡선으로 보였다.

### 4.3 발표 구성 (10분 기준 예시)

1. 문제: SRCNN 결과가 흐리다(Before/After 한 장) — 1분
2. 진단: 오차가 에지·고주파에 몰린다(d1, d4) — 1.5분
3. 핵심 아이디어: Parseval 함정과 주파수 가중치, Sobel과의 역할 분담(fig_weights) — 2분
4. 실험 설계: 공통 조건, 대조군 포함 Ablation, 선택 규칙 — 1.5분
5. 결과: Ablation 표, trade-off 곡선 — 2분
6. 시각 분석: 비교 확대, 성공·실패 사례 — 1.5분
7. 한계와 결론 — 0.5분

### 4.4 최종 제출 체크리스트

- [ ] 실험 코드 전체가 GitHub 저장소 `main`에 있다.
- [ ] `README.md`에 라이브러리, 실행 환경, 테스트 실행 방법이 있다.
- [ ] `samples/`에 입력 테스트 이미지와 가중치가 있고, `infer.py` 데모가 실행된다.
- [ ] 보고서에 목표·문제 정의, 기법과 원리, 단계별 비교 시각화, 정량·정성 평가가 모두 있다.
- [ ] 파라미터 수와 추론 시간을 보고했다.
- [ ] Ablation 표에 시드 3개의 평균 ± 표준편차가 있다(가산점).
- [ ] 공통 설정을 바꾼 적이 있다면 보고서와 제안서에 기록했다.

---

## 5. 문제 해결

| 증상 | 원인 | 해결 |
| --- | --- | --- |
| `ModuleNotFoundError: src` | 저장소 폴더가 아닌 곳에서 실행 | `%cd /content/sr` 후 다시 실행 |
| `FileNotFoundError: 이미지가 없습니다` | 데이터를 `/content/data`로 복사하지 않음 | 표준 시작 셀의 `cp` 줄 실행, Drive의 `SR_project/data` 확인 |
| `torch.cuda.is_available()`가 False, 매우 느림 | GPU 런타임이 아님 | 런타임 유형을 T4 GPU로 바꾸고 표준 시작 셀부터 다시 |
| GPU를 할당받지 못함 | 무료 사용량 초과 | 다른 팀원 계정 사용, 또는 Kaggle Notebooks(GPU T4) |
| `CUDA out of memory` | 동시 실행이 너무 많음 | `run_parallel.sh`의 동시 개수를 2 → 1 |
| Colab 연결 끊김 | 장시간 방치, 세션 한도 | 표준 시작 셀 → 같은 실행 명령 재실행(자동으로 이어서 학습) |
| `[skip] 이미 끝난 실험입니다` | 같은 이름·시드가 이미 완료됨 | 정상. 다시 돌리려면 Drive의 해당 `runs/` 폴더를 지운다 |
| 손실이 `nan` | 학습률이 너무 크거나 λ가 지나치게 큼 | 그 설정은 실패로 기록하고 분석에 포함. 공통 학습률은 바꾸지 않는다 |
| Baseline PSNR < Bicubic | 학습 부족 | A-2의 판단 절차대로 공통 설정을 모든 실험에 똑같이 조정 |
| `git push` 거부(rejected) | 원격에 새 커밋이 있음 | `git pull` 후 다시 `git push` |
| PR에서 충돌(conflict) | 같은 파일을 둘이 수정 | 파일 담당(0.5절)을 지키면 거의 생기지 않는다. 생기면 GitHub 웹 편집기에서 둘이 함께 해결 |
| 그림의 한글이 □로 나옴 | matplotlib 기본 폰트에 한글 없음 | 그림 안 글자는 영어로 둔다(코드가 이미 영어) |
| DIV2K 다운로드 실패 | 서버 응답 없음 | Kaggle의 DIV2K 데이터셋을 받아 같은 폴더 구조로 Drive에 업로드 |

### 참고 수치 (정상 여부 판단용)

| 항목 | 값 | 출처 |
| --- | --- | --- |
| Set5 Bicubic PSNR (Y, ×4) | 28.43 dB | 이 코드로 사전 계산, 논문값 28.42 dB와 일치 |
| Set14 Bicubic PSNR (Y, ×4) | 26.09 dB | 이 코드로 사전 계산 |
| Set5 Bicubic 에지 PSNR / 평탄 PSNR | 23.07 dB / 33.61 dB | 이 코드로 사전 계산 |
| SRCNN 파라미터 수 | 20,099 | `test_model_shape_and_params` |
| 손실 변경에 따른 PSNR 변화 | 수백 분의 1 ~ 수십 분의 1 dB 수준일 가능성 | 손실만 바꾸는 개선의 일반적 경향. 시드 간 편차와 반드시 비교 |
