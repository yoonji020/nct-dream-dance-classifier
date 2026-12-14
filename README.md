# NCT DREAM 안무로 곡 구분하기

AI & 머신러닝 기말 프로젝트 (Video-based Human Action Recognition) · 20232614 이윤지

춤 영상에서 MediaPipe로 3D 관절을 뽑고, 그 움직임만 보고 어떤 곡의 안무인지 분류한다.

- **클래스 (3개):** Boom / Hello Future / Ridin'
- **학습·검증 데이터:** NCT DREAM 멤버 6명(천러, 해찬, 재민, 제노, 지성, 런쥔)이 세 곡을 각각 춘 직캠 18편
- **테스트 데이터:** 학습에 전혀 쓰지 않은 유튜브 커버댄스 6편 (곡당 2편, 멤버가 아닌 일반인)
- **평가:** 멤버 한 명씩 빼고 돌아가며 테스트 (6회차, 회차마다 학습 4명 · 검증 1명 · 테스트 1명) + 커버댄스 테스트
- **최종 모델:** GRU, 5초(150프레임) 조각, 멤버마다 파트가 다른 구간은 학습 비중 0.3

원본 영상과 데모 영상은 저작권 때문에 올리지 않았다. 대신 **관절 파일과 학습된 모델이 들어 있어서 영상 없이 결과를 다시 만들 수 있다.**

## 1. 설치

Python **3.10.22** (Anaconda 가상환경 `ai_ml_final`에서 확인)

```
conda create -n ai_ml_final python=3.10.22
conda activate ai_ml_final
pip install -r requirements.txt
```

영상을 직접 받아 변환할 때만 [ffmpeg](https://ffmpeg.org/)를 따로 설치한다 (2단계 표의 선택 과정).

## 2. 실행 순서

저장소 폴더에서 실행한다 (Windows 기준 경로 `scripts\`).

| 단계 | 명령 | 하는 일 |
|---|---|---|
| 1 (선택) | `python scripts\download_videos.py` / `--test` | 링크 목록(`data/video_list.csv`, `data/test_video_list.csv`)으로 영상 받기 |
| 1 (선택) | `python scripts\prepare_videos.py` / `--test` | 480×854 · 30fps · H.264로 통일, 춤 구간만 남기기 |
| 1 (선택) | `python scripts\extract_all.py` / `--test` | 3D 관절 추출 → `data/raw_keypoints/`, `data/test_keypoints/` (**이미 저장소에 있음**) |
| **2** | `python scripts\p2_build_windows.py 150`<br>`python scripts\p2_build_windows.py 150 --test` | 5초 조각으로 자르기 → `data/dataset/windows_L150.npz`, `windows_L150_test.npz` |
| **2** | `python scripts\p2b_unison_score.py 150` | 조각마다 "일치도"(멤버 6명이 같은 동작을 하는 정도) 계산 → `data/dataset/unison_L150.npz` |
| **3** | `python scripts\p3_train_lomo.py 150 --gru --weight` | 최종 모델 학습 (6회차) → `checkpoints/gru_weight_L150_*.pth`, `results/gru_weight_L150_folds.csv` |
| **4** | `python scripts\p4_eval_test.py gru_weight 150` | 커버댄스 테스트 (회차별 모델 6개 + 앙상블) → `results/gru_weight_L150_test.csv` |
| 5 | `python scripts\p5_failure_analysis.py gru_weight 150` | 혼동 행렬, 헬로퓨처 타임라인, 가설 확인 → `results/analysis_gru_weight_L150_*` |
| 5 | `run_seeds.bat`, `run_gru_weight.bat` | 주요 설정을 시드 42·1·2로 반복하고 `p6_seed_summary.py`로 평균 ± 표준편차 요약 (몇 시간 걸림) |

- **조각 파일(`windows_L*.npz`)은 저장소에 없다. 3·4단계 전에 2단계를 꼭 먼저 실행한다.**
- 학습 없이 결과만 확인하려면 2단계 다음 바로 4단계를 실행한다 (`checkpoints/`의 학습된 모델 사용). 커버 앙상블 조각 정확도 **0.736**, 영상 6/6이 나와야 한다.
- 다른 실험 다시 돌리기 (숫자 = 조각 길이(프레임), 옵션 = 실험)

| 실험 | 명령 (`python scripts\` 생략) |
|---|---|
| 베이스라인 MLP | `p3_train_lomo.py 30` |
| 1 증강 | `p3_train_lomo.py 30 --aug` |
| 2 1D CNN | `p3_train_lomo.py 30 --cnn` |
| 3·4 조각 길이 | `p3_train_lomo.py 60 --cnn` (90, 120, 150도 같은 방식, 먼저 `p2_build_windows.py 60` 등) |
| 5 드롭아웃 | `p3_train_lomo.py 150 --cnn --drop` |
| 6 GRU / LSTM | `p3_train_lomo.py 150 --gru` / `--lstm` |
| 7 파트 구간 빼기 | `p3_train_lomo.py 150 --cnn --unison` |
| 8 파트 구간 비중 0.3 | `p3_train_lomo.py 150 --cnn --weight` |
| 9 최종 | `p3_train_lomo.py 150 --gru --weight` |

평가는 `p4_eval_test.py <저장 이름> <길이>` (예: `p4_eval_test.py cnn_drop 150`). 시드를 바꾸려면 `--seed 1`을 붙인다 (저장 이름 끝에 `_s1`).

## 3. 데모 실행

`data/videos_test/`에 커버 영상이 있어야 한다 (1단계의 `--test`로 받기).

```
python scripts\p7_make_demo.py
```

→ `results/demo.mp4` (1280×720, 94초, 소리 없음). 화면의 t초에는 t초 직전 5초 조각만 보고 예측하고 0.5초마다 갱신한다. 왼쪽 위에 정답·예측·곡별 확률, 아래에 구간 전체의 정답(초록)·오답(빨강) 띠가 나온다.

## 4. 결과 요약

조각 정확도 (우연히 맞힐 확률 0.333). 시드 3개(42·1·2) 평균 ± 표준편차.

| 설정 | 멤버 테스트 | 커버 (모델별) | 커버 (앙상블) |
|---|---|---|---|
| 베이스라인 MLP 1초 | 0.554 ± 0.002 | 0.538 ± 0.001 | 0.589 ± 0.003 |
| 실험 1 증강 | 0.559 ± 0.010 | 0.530 ± 0.003 | 0.573 ± 0.004 |
| 실험 2 CNN 1초 | 0.559 ± 0.012 | 0.556 ± 0.005 | 0.612 ± 0.003 |
| 실험 3·4 CNN 5초 | 0.685 ± 0.009 | 0.663 ± 0.003 | 0.697 ± 0.003 |
| 실험 5 CNN 5초 + 드롭아웃 | 0.685 ± 0.009 | 0.661 ± 0.000 | 0.712 ± 0.006 |
| 실험 6 GRU 5초 | 0.689 ± 0.002 | 0.679 ± 0.008 | 0.747 ± 0.012 |
| 실험 6 LSTM 5초 | 0.669 ± 0.008 | 0.662 ± 0.012 | 0.723 ± 0.019 |
| 실험 7 CNN 5초 + 파트 구간 빼기 | 0.654 ± 0.005 | 0.675 ± 0.006 | 0.720 ± 0.013 |
| 실험 8 CNN 5초 + 파트 비중 0.3 | 0.674 ± 0.009 | 0.681 ± 0.006 | 0.733 ± 0.011 |
| **실험 9 GRU 5초 + 파트 비중 0.3 (최종)** | **0.693 ± 0.012** | **0.694 ± 0.009** | **0.750 ± 0.010** |

- 최종 모델 (시드 42, 저장소의 `checkpoints/gru_weight_L150_*.pth`): 멤버 테스트 0.676, 커버 앙상블 0.736 · 평균 F1 0.741, 영상 단위 멤버 18/18 · 커버 6/6
- 가장 많이 헷갈린 쌍: Hello Future → Ridin' (커버에서 32%). 멤버마다 맡은 파트가 다른 구간에서 주로 틀림 (일치도 하위 1/3 구간 커버 0.52, 상위 1/3 구간 0.93)
- 같은 시드여도 PyTorch 버전·컴퓨터가 다르면 회차별 숫자가 조금 다를 수 있다. 그래서 시드 3개 평균으로 보고한다

![seeds](results/summary_seeds.png)
![confusion](results/analysis_gru_weight_L150_confusion.png)

## 5. 폴더 구조

```
README.md, requirements.txt
run_seeds.bat, run_gru_weight.bat   시드 반복 실행
scripts/
  download_videos.py                영상 받기
  prepare_videos.py                 영상 통일 (해상도, fps, 춤 구간)
  extract_all.py                    3D 관절 추출 (p1_create_raw_keypoints.py 사용)
  compare_resolution.py             1080p vs 480p 관절 품질 비교 실험
  p2_build_windows.py               조각 자르기 (빠진 프레임이 있는 조각은 버림)
  p2b_unison_score.py               조각별 일치도
  p3_train_lomo.py                  학습 (멤버 한 명씩 빼고 6회차) + 모델 정의 (MLP, CNN, GRU, LSTM)
  p4_eval_test.py                   커버댄스 테스트
  p5_failure_analysis.py            실패 분석
  p6_seed_summary.py                시드 반복 요약
  p7_make_demo.py                   데모 영상
utils/                              관절 3D 확인용 (viser)
data/video_list.csv                 멤버 직캠 링크 (곡, 멤버, URL)
data/test_video_list.csv            커버댄스 링크와 춤 구간 (곡, 커버, URL, 시작, 끝)
data/raw_keypoints/                 멤버 영상 관절 18개
data/test_keypoints/                커버 영상 관절 6개
data/dataset/labels.json            곡 이름 ↔ 번호
checkpoints/                        실험별 · 회차별 학습된 모델
results/                            실험별 결과 csv와 그림
```
