# 실패 분석: 최종 모델(CNN, 5초 조각)이 어디서, 왜 틀리는지 확인하는 스크립트
# 실행: python scripts\p5_failure_analysis.py            (기본: cnn, 150프레임)
#       python scripts\p5_failure_analysis.py cnn 150
# 먼저 필요한 것: p2_build_windows.py 150, p2_build_windows.py 150 --test, p3_train_lomo.py 150 --cnn
#
# 출력: results/analysis_{이름}_L{길이}_confusion.png   멤버 테스트 / 커버 테스트 혼동 행렬 (비율)
#       results/analysis_{이름}_L{길이}_timeline.png    헬로퓨처 영상에서 시간에 따라 "라이딘"이라고 본 확률
#       results/analysis_{이름}_L{길이}_hypothesis.csv  가설 확인: 떨림(잡음)·동작 크기를 바꿨을 때 예측 변화

import sys
import csv
import json
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.p3_train_lomo import build_model, predict, confusion

ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
NAME = ARGS[0] if len(ARGS) > 0 else "cnn"
SEQ_LENGTH = int(ARGS[1]) if len(ARGS) > 1 else 150
DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
RESULT_DIR = ROOT / "results"
BIN = 5          # 타임라인을 5초 단위로 묶어서 봄
SEED = 0


def load_models(members):
    models = {}
    for m in members:
        model = build_model(NAME, SEQ_LENGTH, 3)
        model.load_state_dict(torch.load(MODEL_DIR / f"{NAME}_L{SEQ_LENGTH}_{m}.pth", map_location="cpu", weights_only=True))
        models[m] = model
    return models


def center_sec(start):
    """조각 시작 프레임 → 조각 가운데 시각(초)"""
    return (start + SEQ_LENGTH / 2) / 30


# ---------------------------------------------------------------
# 1. 예측 다시 계산
#    멤버 테스트: 회차마다 그 회차의 테스트 멤버를 그 회차 모델로 (p3와 같은 값)
#    커버 테스트: 6개 모델 확률 평균 (p4 앙상블과 같은 값)
# ---------------------------------------------------------------
def run_predictions(tr, te, models):
    mem_P = np.zeros((len(tr["y"]), 3), dtype=np.float32)
    for m, model in models.items():
        k = tr["member"] == m
        mem_P[k] = predict(model, tr["X"][k].astype(np.float32), "cpu")
    cov_P = np.mean([predict(model, te["X"].astype(np.float32), "cpu") for model in models.values()], axis=0)
    return mem_P, cov_P


# ---------------------------------------------------------------
# 2. 혼동 행렬 (행 = 실제 곡, 비율로 표시)
# ---------------------------------------------------------------
def plot_confusions(tr, te, mem_P, cov_P, labels, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, (title, y, P) in zip(axes, [("Member test (6 folds)", tr["y"], mem_P),
                                        ("Cover test (ensemble)", te["y"], cov_P)]):
        cm = confusion(y, P.argmax(1), 3)
        rate = cm / cm.sum(1, keepdims=True)
        ax.imshow(rate, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{rate[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center",
                        color="white" if rate[i, j] > 0.5 else "black", fontsize=10)
        ax.set_xticks(range(3)); ax.set_xticklabels(labels)
        ax.set_yticks(range(3)); ax.set_yticklabels(labels)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_title(f"{title}  acc {np.mean(P.argmax(1) == y):.3f}")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------
# 3. 타임라인: 헬로퓨처 영상에서 5초 구간마다 "라이딘" 확률
#    여러 영상이 같은 구간에서 틀리면 → 그 구간의 안무 때문
#    커버만 틀리면 → 커버 댄서가 추는 방식 때문
# ---------------------------------------------------------------
def plot_timeline(tr, te, mem_P, cov_P, song, wrong, labels, path):
    bins = np.arange(0, 225, BIN)

    def binned(t, p):
        return np.array([p[(t >= b) & (t < b + BIN)].mean() if ((t >= b) & (t < b + BIN)).any() else np.nan for b in bins])

    fig, ax = plt.subplots(figsize=(12, 4))
    km = tr["y"] == song
    ax.plot(bins + BIN / 2, binned(center_sec(tr["start"][km]), mem_P[km, wrong]),
            color="gray", lw=2, label="members (average of 6, member test)")
    rows = []
    for v, c in [("cover1", "tab:blue"), ("cover2", "tab:orange")]:
        k = (te["y"] == song) & (te["member"] == v)
        line = binned(center_sec(te["start"][k]), cov_P[k, wrong])
        ax.plot(bins + BIN / 2, line, color=c, lw=1.5, marker="o", ms=3, label=f"{v} (ensemble)")
        rows.append(line)
    both = (rows[0] > 0.5) & (rows[1] > 0.5)
    for b in bins[both]:
        ax.axvspan(b, b + BIN, color="red", alpha=0.12)
    ax.axhline(0.5, color="black", lw=0.8, ls="--")
    ax.set_xlabel("time in song (s, window center)")
    ax.set_ylabel(f"P({labels[wrong]})")
    ax.set_ylim(0, 1)
    ax.set_title(f"{labels[song]} videos: probability of predicting {labels[wrong]}  (red = both covers > 0.5)")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return bins[both]


# ---------------------------------------------------------------
# 4. 가설 확인: 멤버 테스트 조각을 일부러 바꿔서 예측이 라이딘 쪽으로 가는지
#    가설 A: 커버 영상은 관절 떨림이 큼 (학습 2.0~3.5, 커버 3.1~6.3) → 떨림이 크면 라이딘으로 본다?
#            → 프레임마다 무작위 잡음을 더함
#    가설 B: 커버 댄서는 동작이 더 큼 → 동작이 크면 라이딘으로 본다?
#            → 조각 평균 자세를 기준으로 움직임을 1.2배, 1.4배로 키움
# ---------------------------------------------------------------
def jitter_cm(X):
    P = X.reshape(len(X), -1, 33, 3)
    acc = P[:, 2:] - 2 * P[:, 1:-1] + P[:, :-2]
    return np.linalg.norm(acc, axis=-1).mean() * 100


def hypothesis_tests(tr, models, labels, path):
    rng = np.random.default_rng(SEED)
    rows = []
    tests = [("original", lambda X: X)]
    tests += [(f"noise {s * 100:.1f}cm", lambda X, s=s: X + rng.normal(0, s, X.shape).astype(np.float32)) for s in [0.003, 0.006, 0.01]]
    tests += [(f"motion x{a}", lambda X, a=a: X.mean(1, keepdims=True) + (X - X.mean(1, keepdims=True)) * a) for a in [1.2, 1.4]]
    for name, f in tests:
        row = {"change": name}
        J = []
        for c, lab in enumerate(labels):
            probs = []
            for m, model in models.items():
                k = (tr["member"] == m) & (tr["y"] == c)
                X = f(tr["X"][k].astype(np.float32))
                J.append(jitter_cm(X))
                probs.append(predict(model, X, "cpu").mean(0))
            p = np.mean(probs, axis=0)
            for j, lab2 in enumerate(labels):
                row[f"{lab}->{lab2}"] = round(float(p[j]), 3)
        row["jitter_cm"] = round(float(np.mean(J)), 2)
        rows.append(row)
        print(f"  {name:12s} 떨림 {row['jitter_cm']:.2f}  " +
              "  ".join(f"{lab}: " + "/".join(f"{row[f'{lab}->{l2}']:.2f}" for l2 in labels) for lab in labels))
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    labels = list(json.loads((DATA_DIR / "labels.json").read_text(encoding="utf-8")).keys())
    tr = np.load(DATA_DIR / f"windows_L{SEQ_LENGTH}.npz")
    te = np.load(DATA_DIR / f"windows_L{SEQ_LENGTH}_test.npz")
    members = sorted(set(tr["member"]))
    models = load_models(members)
    tag = f"analysis_{NAME}_L{SEQ_LENGTH}"

    mem_P, cov_P = run_predictions(tr, te, models)
    print(f"멤버 테스트 조각 정확도 {np.mean(mem_P.argmax(1) == tr['y']):.3f} / 커버 앙상블 {np.mean(cov_P.argmax(1) == te['y']):.3f}")

    plot_confusions(tr, te, mem_P, cov_P, labels, RESULT_DIR / f"{tag}_confusion.png")

    song, wrong = labels.index("HelloFuture"), labels.index("Ridin")
    red = plot_timeline(tr, te, mem_P, cov_P, song, wrong, labels, RESULT_DIR / f"{tag}_timeline.png")
    print("커버 2개 모두 라이딘으로 본 헬로퓨처 구간(초):", ", ".join(f"{b}~{b + BIN}" for b in red))

    print("가설 확인 (곡별 평균 확률 Boom/HelloFuture/Ridin):")
    hypothesis_tests(tr, models, labels, RESULT_DIR / f"{tag}_hypothesis.csv")
    print(f"저장: {RESULT_DIR}")


if __name__ == "__main__":
    main()
