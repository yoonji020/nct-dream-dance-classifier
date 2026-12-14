# 실험 7 준비: 조각마다 "일치도" 점수 계산
#   일치도 = 같은 곡, 같은 순간에 멤버 6명이 같은 동작을 하는 정도 (1에 가까울수록 다 같이 같은 동작)
#   그룹 안무라서 멤버마다 맡은 파트가 다른 구간이 있음 → 그 구간은 같은 곡인데도 동작이 사람마다 다름
#
# 실행: python scripts\p2b_unison_score.py 150          (학습 조각 windows_L150.npz 에 대한 점수)
#       python scripts\p2b_unison_score.py 150 --test   (커버 조각 windows_L150_test.npz 에 대한 점수, 분석용)
# 먼저 필요한 것: p2_build_windows.py 150 (--test)
# 출력: data/dataset/unison_L150.npz (score: 조각 순서와 같은 순서의 점수)
#       data/dataset/unison_L150_test.npz

import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.p2_build_windows import load_keypoints

ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
SEQ_LENGTH = int(ARGS[0]) if ARGS else 150
TEST = "--test" in sys.argv
warnings.filterwarnings("ignore", message="Mean of empty slice")   # 모든 멤버가 빠진 프레임은 NaN → 경고만 숨김
DATA_DIR = ROOT / "data" / "dataset"
KEY_DIR = ROOT / "data" / "raw_keypoints"
TEST_KEY_DIR = ROOT / "data" / "test_keypoints"

REF = "Jeno"            # 시간 맞추기 기준 멤버
MAX_LAG = 90            # 멤버 영상끼리 시작 시점 차이를 ±3초 안에서 찾음
MAX_LAG_TEST = 240      # 커버 영상은 ±8초
SMOOTH = 30             # 1초 단위로 부드럽게

# 비교할 뼈 10개: (시작 관절, 끝 관절) — 위팔, 아래팔, 허벅지, 정강이 (좌우), 몸통 옆선 (좌우)
BONES = [(11, 13), (13, 15), (12, 14), (14, 16), (23, 25), (25, 27), (24, 26), (26, 28), (11, 23), (12, 24)]
LEFT = [11, 13, 15, 23, 25, 27]
RIGHT = [12, 14, 16, 24, 26, 28]


def dense(path):
    """빠진 프레임을 NaN으로 채워서 '프레임 번호 = 배열 위치'가 되게 만든다"""
    frames, motion = load_keypoints(path)
    A = np.full((frames.max() + 1, 33, 3), np.nan, dtype=np.float32)
    A[frames] = motion
    return A


def bone_dirs(A):
    v = np.stack([A[:, b] - A[:, a] for a, b in BONES], axis=1)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)          # 길이 1로 → 체형 차이 무시, 방향만 비교


def mirror(A):
    """좌우 반전: 왼쪽·오른쪽 관절을 바꾸고 x를 뒤집음 (대형상 반대편에서 좌우 바꿔 추는 경우)"""
    B = A.copy()
    B[:, LEFT], B[:, RIGHT] = A[:, RIGHT], A[:, LEFT]
    B[..., 0] *= -1
    return B


def similarity(A, B):
    """프레임마다 뼈 방향이 얼마나 같은지 (코사인 평균). 그대로 / 좌우 반전 중 큰 값"""
    a = bone_dirs(A)
    same = (a * bone_dirs(B)).sum(-1).mean(-1)
    flip = (a * bone_dirs(mirror(B))).sum(-1).mean(-1)
    return np.fmax(same, flip)


def shift(A, lag, length):
    """A를 lag 프레임 밀어서 기준 영상의 시간에 맞춤 (기준 t ↔ A의 t - lag)"""
    out = np.full((length, 33, 3), np.nan, dtype=np.float32)
    idx = np.arange(length) - lag
    ok = (idx >= 0) & (idx < len(A))
    out[ok] = A[idx[ok]]
    return out


def best_lag(ref, A, max_lag):
    """두 영상의 동작이 가장 비슷해지는 시간 차이를 찾음 (2프레임 간격, 3프레임마다 비교해서 빠르게)"""
    best_s, best_l = -np.inf, 0
    for lag in range(-max_lag, max_lag + 1, 2):
        s = np.nanmean(similarity(ref[::3], shift(A, lag, len(ref))[::3]))
        if s > best_s:
            best_s, best_l = s, lag
    return best_l, best_s


def song_curve(song, members):
    """곡 하나에 대해, 기준 영상 시간축 위의 일치도 곡선과 멤버별 시간 차이"""
    D = {m: dense(KEY_DIR / song / f"{song}_{m}.npz") for m in members}
    T = len(D[REF])
    lags = {m: 0 if m == REF else best_lag(D[REF], D[m], MAX_LAG)[0] for m in members}
    aligned = {m: shift(D[m], lags[m], T) for m in members}
    pairs = [similarity(aligned[a], aligned[b]) for i, a in enumerate(members) for b in members[i + 1:]]
    S = np.nanmean(np.array(pairs), axis=0)                      # 15쌍 평균
    S = np.nan_to_num(S, nan=np.nanmean(S))
    curve = np.convolve(S, np.ones(SMOOTH) / SMOOTH, mode="same")
    return curve, lags, D[REF]


def window_score(curve, starts, lag):
    s = np.clip(np.asarray(starts) + lag, 0, len(curve) - SEQ_LENGTH)
    return np.array([curve[a:a + SEQ_LENGTH].mean() for a in s], dtype=np.float32)


def main():
    windows = np.load(DATA_DIR / f"windows_L{SEQ_LENGTH}{'_test' if TEST else ''}.npz")
    y, who, starts = windows["y"], windows["member"], windows["start"]
    songs = sorted(p.name for p in KEY_DIR.iterdir() if p.is_dir())
    members = sorted({p.stem.split("_")[1] for p in (KEY_DIR / songs[0]).glob("*.npz")})
    labels = {s: i for i, s in enumerate(songs)}

    score = np.zeros(len(y), dtype=np.float32)
    for song in songs:
        curve, lags, ref = song_curve(song, members)
        if TEST:
            for v in sorted(set(who[y == labels[song]])):
                lag, s = best_lag(ref, dense(TEST_KEY_DIR / song / f"{song}_{v}.npz"), MAX_LAG_TEST)
                lags[v] = lag
                print(f"  {song:12s} {v} 제노 기준 시간 차이 {lag:+d}프레임 (동작 유사도 {s:.2f})")
        for m in sorted(set(who[y == labels[song]])):
            k = (y == labels[song]) & (who == m)
            score[k] = window_score(curve, starts[k], lags[m])
        k = y == labels[song]
        print(f"{song:12s} 멤버 시간 차이 {lags if not TEST else ''}  조각 일치도 평균 {score[k].mean():.3f}")

    out = DATA_DIR / f"unison_L{SEQ_LENGTH}{'_test' if TEST else ''}.npz"
    np.savez(out, score=score)
    q = np.quantile(score, [1 / 3, 2 / 3])
    print(f"\n저장: {out}\n일치도 3등분 기준: {q[0]:.3f} / {q[1]:.3f}")


if __name__ == "__main__":
    main()
