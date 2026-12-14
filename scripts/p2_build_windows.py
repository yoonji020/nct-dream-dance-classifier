# 관절 파일(npz)을 일정 길이의 조각(window)으로 잘라서 데이터셋을 만드는 스크립트
# 실행: python scripts\p2_build_windows.py            (기본 30프레임 = 1초)
#       python scripts\p2_build_windows.py 60         (60프레임 = 2초)
#
# 입력: data/raw_keypoints/{곡}/{곡}_{멤버}.npz
# 출력: data/dataset/windows_L{길이}.npz, data/dataset/labels.json
#
# 테스트 영상(커버댄스): python scripts\p2_build_windows.py 30 --test
#   data/test_keypoints → data/dataset/windows_L{길이}_test.npz  (labels.json은 학습용 것을 그대로 씀)
#
# 수업 코드 p2_create_dataset.py와 다른 점
#   1) 학습/검증으로 미리 나누지 않고, 조각마다 "어느 멤버 영상인지"를 같이 저장한다
#      → 학습 스크립트에서 멤버 기준으로 나눔 (멤버 한 명씩 빼고 돌아가며 테스트)
#   2) 사람을 못 찾아서 빠진 프레임이 들어간 조각은 버린다
#      → 수업 코드는 빠진 프레임을 그냥 붙여서, 조각 하나가 1초보다 긴 시간을 담게 됨

import sys
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "data" / "raw_keypoints"
OUTPUT_DIR = ROOT / "data" / "dataset"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TEST = "--test" in sys.argv
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
SEQ_LENGTH = int(ARGS[0]) if ARGS else 30                     # 조각 길이 (프레임)
if TEST:
    INPUT_DIR = ROOT / "data" / "test_keypoints"
STRIDE = 15                                                   # 조각 시작점 간격 (프레임, 0.5초)


# ---------------------------------------------------------------
# 1. 관절 파일 읽기
# ---------------------------------------------------------------
def load_keypoints(path):
    """
    npz 안의 data는 (프레임 수 × 33, 6) 모양의 표다.
    열: frame, landmark(관절 번호 0~32), x, y, z, visibility

    반환
      frames: (T,)        원래 영상에서의 프레임 번호 (빠진 프레임이 있으면 번호가 건너뜀)
      motion: (T, 33, 3)  프레임마다 33개 관절의 x, y, z
    """
    data = np.load(path, allow_pickle=True)["data"].astype(np.float32)
    data = data[np.lexsort((data[:, 1], data[:, 0]))]    # 프레임 번호 → 관절 번호 순으로 정렬
    T = len(data) // 33
    frames = data[::33, 0].astype(int)                    # 33줄마다 한 프레임
    motion = data[:, 2:5].reshape(T, 33, 3)
    return frames, motion


# ---------------------------------------------------------------
# 2. 조각으로 자르기
# ---------------------------------------------------------------
def make_windows(frames, motion):
    """
    STRIDE 간격으로 시작점을 옮기면서 SEQ_LENGTH 프레임씩 자른다.
    조각 안의 프레임 번호가 이어져 있지 않으면(= 빠진 프레임이 있으면) 버린다.

    반환
      windows: (N, SEQ_LENGTH, 99)  관절 33개 × (x, y, z) = 99개 숫자를 한 줄로 펼침
      starts:  (N,)                 조각이 시작하는 원래 프레임 번호 (나중에 틀린 구간 찾을 때 사용)
      dropped: 버린 조각 수
    """
    windows, starts, dropped = [], [], 0
    for s in range(0, len(motion) - SEQ_LENGTH + 1, STRIDE):
        e = s + SEQ_LENGTH
        if frames[e - 1] - frames[s] != SEQ_LENGTH - 1:   # 중간에 번호가 건너뛰었음
            dropped += 1
            continue
        windows.append(motion[s:e].reshape(SEQ_LENGTH, 99))
        starts.append(frames[s])
    return windows, starts, dropped


# ---------------------------------------------------------------
# 3. 전체 영상 처리
# ---------------------------------------------------------------
def main():
    songs = sorted(p.name for p in INPUT_DIR.iterdir() if p.is_dir())
    if TEST:   # 테스트는 학습 때 정한 번호를 그대로 써야 함
        with open(OUTPUT_DIR / "labels.json", encoding="utf-8") as f:
            labels = json.load(f)
    else:
        labels = {song: i for i, song in enumerate(songs)}  # 예: {"Boom": 0, "HelloFuture": 1, "Ridin": 2}

    X, y, member, start = [], [], [], []
    print(f"조각 길이 {SEQ_LENGTH}프레임 ({SEQ_LENGTH / 30:.1f}초), 간격 {STRIDE}프레임\n")

    for song in songs:
        for path in sorted((INPUT_DIR / song).glob("*.npz")):
            name = path.stem.split("_")[1]                   # 파일 이름에서 멤버 이름
            frames, motion = load_keypoints(path)
            w, s, dropped = make_windows(frames, motion)

            X.extend(w)
            y.extend([labels[song]] * len(w))
            member.extend([name] * len(w))
            start.extend(s)
            print(f"  {song:12s} {name:8s} 프레임 {len(motion):5d} → 조각 {len(w):4d}"
                  + (f"  (빠진 프레임 때문에 {dropped}개 버림)" if dropped else ""))

    X = np.asarray(X, dtype=np.float32)
    out = OUTPUT_DIR / f"windows_L{SEQ_LENGTH}{'_test' if TEST else ''}.npz"
    np.savez_compressed(out, X=X, y=np.asarray(y, dtype=np.int64),
                        member=np.asarray(member), start=np.asarray(start))
    if not TEST:
        with open(OUTPUT_DIR / "labels.json", "w", encoding="utf-8") as f:
            json.dump(labels, f, indent=2, ensure_ascii=False)

    print(f"\n저장: {out}")
    print(f"X: {X.shape}  (조각 수, 프레임, 99)")
    print(f"곡별 조각 수: { {s: int((np.asarray(y) == i).sum()) for s, i in labels.items()} }")


if __name__ == "__main__":
    main()
