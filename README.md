# 주파수 인지 손실을 통한 SRCNN 초해상화 성능 개선

영상처리 기말 프로젝트 (메뉴 3 · 초해상화, ×4). SRCNN의 구조는 그대로 두고 **손실 함수만** 바꿔, 강의에서 배운 Sobel 필터와 푸리에 변환으로 경계선·고주파 복원을 개선하는 실험입니다.

- **문제:** MSE만으로 학습한 SRCNN은 경계선과 텍스처를 흐리게 복원한다. 진단 결과 고대역 정보의 95%를 잃지만 그 오차는 전체 MSE의 34%에 불과했다.
- **방법:** MSE에 Sobel 에지 손실과 주파수 가중 FFT 손실(w(r) = r^α, 위상 포함)을 더한다. 위상을 버린 단순 크기 FFT 손실은 대조군으로 비교한다.
- **결과:** 최종 모델은 3개 시드 × 2개 테스트셋의 6쌍 모두에서 PSNR과 에지 PSNR이 Baseline보다 높았다(개선폭 0.025~0.045 dB, 파라미터·추론 비용 동일).

## 주요 결과 (Y 채널, 테두리 4픽셀 제외, 시드 3개 평균 ± 표준편차)

| 모델 | Set5 PSNR | Set5 에지 PSNR | Set14 PSNR | Set14 에지 PSNR |
| --- | --- | --- | --- | --- |
| Bicubic | 28.6347 | 23.3336 | 26.2199 | 21.5945 |
| Baseline (MSE) | 29.4463 ± 0.0147 | 24.4555 ± 0.0129 | 26.8040 ± 0.0173 | 22.3303 ± 0.0169 |
| Sobel (λ₁ = 0.01) | 29.4459 ± 0.0132 | 24.4626 ± 0.0107 | 26.8077 ± 0.0196 | 22.3335 ± 0.0195 |
| 단순 FFT (대조군, 시드 1개) | 29.2726 | 24.4346 | 26.7800 | 22.3810 |
| 가중 FFT (λ₂ = 1, α = 2) | 29.4723 ± 0.0588 | 24.4874 ± 0.0620 | 26.8185 ± 0.0382 | 22.3446 ± 0.0387 |
| **제안 (결합)** | **29.4895 ± 0.0514** | **24.5004 ± 0.0505** | **26.8300 ± 0.0355** | **22.3548 ± 0.0356** |
| *Sobel λ₁ = 10 (사후 탐색)* | *29.5638 ± 0.0499* | *24.4589 ± 0.0339* | *26.8708 ± 0.0451* | *22.3414 ± 0.0315* |

- 모든 모델의 파라미터 수는 20,099개, 추론 시간은 약 7 ms(T4)로 같습니다. 추가 손실은 학습 시간만 약 10~16% 늘립니다.
- 사후 탐색은 선택 규칙으로 고른 설정이 아니므로 본 Ablation과 구분해 표기합니다.

## 실행 환경

- Python 3.10 이상, PyTorch 2.x
- 학습·평가: Google Colab T4 GPU. 실험 1회는 약 5분으로 과제 제한(1회 3시간 이내)보다 짧아, 남는 시간을 시드 반복과 탐색 범위 확장에 써서 총 30회 학습(GPU 약 2.5시간)으로 통계적 근거를 확보했습니다.
- 동작 확인 데모(`infer.py`): CPU만으로 실행 가능

```bash
pip install -r requirements.txtS
```

## 빠른 동작 확인 (약 10초, GPU 불필요)

`samples/`에 테스트 이미지(Set5 butterfly, baby)와 학습된 가중치가 들어 있습니다.

| 파일 | 내용 |
| --- | --- |
| `samples/proposed.pth` | 제안 모델 (결합, 시드 42) |
| `samples/baseline.pth` | Baseline (MSE, 시드 42) |
| `samples/butterfly.png`, `samples/baby.png` | Set5 테스트 이미지 |

```bash
python infer.py --ckpt samples/proposed.pth --input samples/butterfly.png
```

입력 영상을 4배 줄였다가 복원한 뒤 Bicubic과 비교합니다. `demo_out/`에 LR·Bicubic·SR·HR 영상이 저장되고 PSNR이 출력됩니다.

```
Bicubic  PSNR 22.32 dB | edge PSNR 18.47 dB
SRCNN    PSNR 23.88 dB | edge PSNR 20.23 dB
```

Baseline과 비교하려면 `--ckpt samples/baseline.pth`로 실행합니다. butterfly에서 Baseline은 PSNR 23.66 dB, 에지 PSNR 20.05 dB로, 제안 모델이 각각 0.22 dB, 0.18 dB 높습니다. 이 차이는 테스트셋 평균(약 0.04 dB)보다 큰데, butterfly처럼 경계선이 강한 영상에서 효과가 잘 드러나기 때문입니다.

## 전체 재현 (Colab)

경로 기본값은 Colab 기준(`/content/data`, `/content/drive/MyDrive/SR_project`)입니다. 자세한 절차는 [`docs/execution_guide.md`](docs/execution_guide.md)에 있습니다.

```bash
# 1. 데이터 준비 (처음 한 번): DIV2K 학습 100장·검증 10장, Set5, Set14
python prepare_data.py --drive /content/drive/MyDrive/SR_project/data

# 2. 핵심 가정 테스트 (Parseval, 크롭 정렬 등 7개)
pytest -q tests

# 3. 학습 예시
python train.py --exp baseline --seed 42
python train.py --exp combined --seed 42 --lam_edge 0.01 --lam_freq 1 --alpha 2

# 4. 진단 (Phase 0)
python diagnose.py --ckpt <runs>/baseline/seed42/best.pth

# 5. Ablation 전체 명령 생성 후 순서대로 실행 (Phase 2)
python scripts/make_phase.py phase2 --l1 0.01 --l2 1 --alpha 2 --comb 1
cat cmds/phase2_A.txt cmds/phase2_B.txt > cmds/phase2_all.txt
bash scripts/run_parallel.sh cmds/phase2_all.txt 1

# 6. 테스트셋 평가와 그림
python eval.py --exps baseline sobel fft_naive fft_weighted combined sobel_l10
python visualize.py -h
```

## 실험 설계 요약

| 항목 | 설정 |
| --- | --- |
| 모델 | SRCNN 9-1-5 (RGB, bicubic 업샘플 입력) |
| 데이터 | 학습 DIV2K 100장, 검증 DIV2K 10장, 테스트 Set5·Set14 |
| 학습 | 패치 96, 배치 16, 30에폭(18,750 iteration), Adam 1e-4 |
| 탐색 | 검증셋에서 λ₁, λ₂, α, 결합 배율 선택 (규칙: PSNR 하락 0.05 dB 이내 중 에지 PSNR 최대) |
| 반복 | 시드 42, 123, 777 |

## 파일 구성

```
├── prepare_data.py      데이터 내려받기
├── train.py             학습
├── eval.py              테스트셋 평가 (지표, 비용, 복원 영상)
├── diagnose.py          Baseline 진단 (오차 맵, 스펙트럼, 대역별 오차)
├── visualize.py         보고서 그림
├── infer.py             동작 확인 데모
├── src/                 data, model, losses, metrics
├── scripts/             실험 명령 생성, 순차·병렬 실행
├── tests/               핵심 가정 단위 테스트
├── samples/             테스트 이미지와 학습된 가중치
├── results/             결과 CSV와 그림
└── docs/                실행 가이드
```

## 팀

| 역할 | 담당 |
| --- | --- |
| 팀원 A | 데이터·학습 파이프라인, 실험 운영, 평가 |
| 팀원 B | 손실 함수, 평가 지표, 진단, 시각화 |
