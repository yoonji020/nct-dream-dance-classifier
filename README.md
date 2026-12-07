# NCT DREAM 안무로 곡 구분하기

AI & 머신러닝 기말 프로젝트 (Video-based Human Action Recognition) · 20232614 이윤지

춤 영상에서 MediaPipe로 3D 관절을 뽑고, 그 움직임만 보고 어떤 곡의 안무인지 분류한다.

- **클래스 (3개):** Boom / Hello Future / Ridin'
- **데이터:** NCT DREAM 멤버 6명(런쥔, 제노, 해찬, 재민, 천러, 지성)이 세 곡을 각각 춘 직캠 18개
- **평가:** 멤버 한 명씩 빼고 돌아가며 테스트 (6회). 테스트 멤버의 영상은 학습에 전혀 쓰지 않음

## 설치

Python 3.10.22

```
pip install -r requirements.txt
```

## 실행 순서

원본 영상은 저작권 때문에 저장소에 없다. 대신 관절 파일(`data/raw_keypoints/`)이 들어 있어서 **3번부터 바로 실행할 수 있다.**

| 순서 | 명령 | 하는 일 |
|---|---|---|
| 1 | `python scripts/download_videos.py` | `data/video_list.csv`의 링크로 영상 받기 → `data/raw_videos/` |
| 2 | `python scripts/prepare_videos.py` | 480×854, 30fps로 통일, 끝 로고 화면 제거 → `data/videos/` |
| 2 | `python scripts/extract_all.py` | 3D 관절 추출 → `data/raw_keypoints/{곡}/{곡}_{멤버}.npz` |
| **3** | `python scripts/p2_build_windows.py` | 30프레임(1초) 조각으로 자르기 → `data/dataset/windows_L30.npz` |
| **4** | `python scripts/p3_train_lomo.py` | 베이스라인 MLP 학습·평가 (6회) → `checkpoints/`, `results/` |

- 조각 길이를 바꾸려면 숫자를 붙인다: `python scripts/p2_build_windows.py 60`, `python scripts/p3_train_lomo.py 60`
- `compare_resolution.py`: 1080p와 480p 영상의 관절 추출 품질 비교 실험

## 결과 (베이스라인 MLP, 30프레임)

| 테스트 멤버 | 천러 | 해찬 | 재민 | 제노 | 지성 | 런쥔 | 평균 |
|---|---|---|---|---|---|---|---|
| 조각 정확도 | 0.562 | 0.529 | 0.582 | 0.571 | 0.517 | 0.545 | **0.551 ± 0.023** |
| 영상 단위 | 3/3 | 3/3 | 3/3 | 3/3 | 2/3 | 3/3 | **17/18** |

- 우연히 맞힐 확률: 0.333
- 곡별 F1: Boom 0.541 / Hello Future 0.533 / Ridin' 0.579
- 영상 단위: 한 영상의 조각별 확률을 평균 내서 가장 높은 곡으로 판단

![confusion](results/baseline_L30_confusion.png)
![accuracy](results/baseline_L30_accuracy.png)

## 데모 실행

(작성 예정)

## 폴더 구조

```
scripts/                 실행 코드
utils/                   시각화 (수업 제공 코드)
data/video_list.csv      영상 링크 (곡, 멤버, URL)
data/raw_keypoints/      관절 파일 18개
data/dataset/labels.json 곡 이름 ↔ 번호
checkpoints/             회차별 학습된 모델
results/                 정확도 표, 혼동 행렬
```
