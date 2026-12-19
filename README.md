# 지하철 좌석 빌런 탐지 (Subway Seat Villain Detection)

MediaPipe 3D 키포인트 → PyTorch 분류기로 지하철 좌석의 민폐 자세·행동 5가지를 인식하고, 같은 행동이 **10초 이상** 이어지면 "빌런"으로 표시합니다.
인공지능과 머신러닝 Final Project · 20224563 김지환

| 클래스 | 기준 |
|---|---|
| 정상 `normal` | 무릎 간격 ≤ 어깨너비 × 1.0 (다리 꼬기·가방·휴대폰 포함) |
| 쩍벌 `manspread` | 무릎 간격 ≥ 어깨너비 × 1.3 |
| 다리 뻗기 `leg_extend` | 발이 엉덩이보다 앞에 나간 거리 ≥ 허벅지 길이 × 약 1.4 |
| 다리 떨기 `leg_shake` | 무릎·발의 2~8 Hz 반복 움직임 (자세보다 우선) |
| 좌석 위 양반다리 `cross_legged` | 두 발이 좌석 위(발목 높이 ≈ 엉덩이 높이) |

> 영상(원본·테스트·데모)은 올리지 않고 **키포인트와 라벨만** 올립니다.

---

## 1. 설치 (Python 3.9)

```bash
python3 --version          # 3.9.x (tested 3.9.6)
pip install -r requirements.txt
```

## 2. 학습 · 평가 (재실행 순서 p2 → p3 → p4)

키포인트가 이미 `data/raw_keypoints/`(학습 33개 영상)와 `data/test_keypoints/`(테스트 15개 클립)에 들어 있으므로 **p1(영상 → 키포인트)은 건너뛰어도 됩니다.**

```bash
# p2: 30프레임(1초) 창, stride 15, 영상 묶음 단위 train/val 분할 + test
python3 scripts/p2_create_dataset.py

# p3: 실험 학습 (단일 분할) — checkpoints/<name>.pth, results/<name>/
python3 scripts/p3_train.py --name E0_mlp                                        # baseline MLP, 원본 좌표
python3 scripts/p3_train.py --name E1_mlp_vel --velocity
python3 scripts/p3_train.py --name E2_mlp_vel_norm --velocity --normalize
python3 scripts/p3_train.py --name E3_cnn --model cnn --velocity --normalize
python3 scripts/p3_train.py --name E4_mlp_canon --velocity --normalize --canonical
python3 scripts/p3_train.py --name E5_mlp_geo --velocity --geo
python3 scripts/p3_train.py --name E6_cnn_geo --model cnn --velocity --geo        # 최종 모델
python3 scripts/p3_train.py --name E7_gru_geo --model gru --velocity --geo

# p3: 5-fold 묶음 교차검증 (30 epoch 고정) — results/cv_summary.csv
python3 scripts/p3_cv.py

# p4: 테스트셋 평가 — results/test_summary.csv, results/<name>/test_confusion.png
python3 scripts/p4_evaluate.py --all
```

학습된 체크포인트(`checkpoints/E0~E7`)도 함께 올려 두었으므로 p3 없이 바로 p4를 실행할 수 있습니다.

(선택) 영상에서 키포인트를 다시 뽑으려면 영상을 `data/external/<class>/`(학습), `data/raw_videos/test/<class>/`(테스트)에 두고:
```bash
python3 scripts/p1_extract_videos.py      # 30 fps 리샘플, BlazePose complexity 2, world landmarks
python3 scripts/check_labels.py           # 무릎비·발목 높이 등 라벨 검증 → results/label_check.png
```

## 3. 데모 실행

아무 영상(사람 1명, 어깨~발이 보이게)이나 넣으면 됩니다. 부모 폴더 이름이 클래스 이름이면 정답과 오답 표시도 함께 나옵니다.

```bash
python3 scripts/p5_demo.py --name E6_cnn_geo --intro --out results/demo.mp4 my_video1.mp4 my_video2.mp4
```

화면: 스켈레톤 + 예측 라벨, 신뢰도, 클래스별 확률, 지속 시간, 10초 진행 막대, "빌런" 표시(같은 비정상 행동 10초 이상), 오답일 때 빨간색.

## 4. 결과 요약

**데이터**: 학습·검증 33개 영상(AI 생성 13 + 유튜브·뉴스 20, 출처는 `data/external/sources.csv`), 1초 구간 302개. 테스트는 직접 촬영한 15개 클립(정면·사선 45°·측면 × 5클래스, 278구간, 학습 데이터에 없는 사람·장소).

| 실험 | 바꾼 것 | 5-fold CV 정확도 | 테스트 정확도 (구간) | 테스트 (클립) |
|---|---|---|---|---|
| E0 | baseline MLP, 원본 좌표 (N,30,99) | 0.450 ± 0.19 | 0.471 | 7/15 |
| E1 | + 속도 | 0.450 ± 0.16 | 0.399 | 5/15 |
| E2 | + 어깨너비 정규화 | 0.473 ± 0.18 | 0.486 | 6/15 |
| E3 | 1D CNN | 0.434 ± 0.22 | 0.442 | 6/15 |
| E4 | + 몸 기준 회전 | 0.491 ± 0.18 | 0.558 | 7/15 |
| E5 | 다리 특징 12개 + 속도 (N,30,24), MLP | 0.656 ± 0.12 | 0.568 | 8/15 |
| **E6** | **다리 특징 + 1D CNN (28,869 params)** | **0.739 ± 0.09** | **0.806** | **12/15** |
| E7 | 다리 특징 + GRU | 0.689 ± 0.17 | 0.597 | 10/15 |

- 원본 world 좌표는 카메라 방향(yaw)이 남아 있어 모델이 **시점을 외웠다** (학습 100%, 검증 < 무작위). 시점·체격에 무관한 다리 특징(무릎/발목 간격, 무릎·엉덩이 각도, 무릎/발목 높이, 발 내민 거리)으로 바꾸자 크게 개선.
- 테스트 실패 3개 중 2개는 판별 방향이 카메라 깊이 방향인 경우(정면 다리 뻗기, 측면 쩍벌). 사선 45°에서는 5/5.

![테스트 혼동행렬 E6](report/figs/fig_test_confusion_E6.png)

## 폴더 구성

```
scripts/            p1~p5 파이프라인, p3_cv.py(교차검증), check_labels.py, face_patch.py(뉴스 영상 얼굴 패치), make_final_figures.py
data/raw_keypoints/ 학습 키포인트 (클래스별 .npz)
data/test_keypoints/ 테스트 키포인트
data/dataset/       p2 결과 (X/y_train·val·test.npy, meta_*.csv, labels.json)
data/external/sources.csv           학습 영상 출처·전처리 기록
data/external_rejected/README.txt   제외한 영상과 이유
data/test_segments/SEGMENTS.txt     테스트 영상 구간 경계
checkpoints/        학습된 모델 E0~E7
results/            실험·교차검증·테스트 결과 csv, 혼동행렬, 학습 곡선
report/figs/        보고서 그림
```
