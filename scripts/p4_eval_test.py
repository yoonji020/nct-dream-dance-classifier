# 커버댄스 테스트 영상으로 학습된 모델을 평가하는 스크립트
# 실행: python scripts\p4_eval_test.py baseline 30
#       (모델 이름 접두사, 조각 길이)
#
# 입력: checkpoints/{이름}_L{길이}_{멤버}.pth  (p3에서 회차별로 저장한 모델 6개)
#       data/dataset/windows_L{길이}_test.npz  (p2_build_windows.py 30 --test)
# 출력: results/{이름}_L{길이}_test.csv, results/{이름}_L{길이}_test_confusion.png
#
# 회차별 모델 6개는 각각 멤버 4명으로 학습했다. 커버댄스는 6개 모델 모두에게 처음 보는 사람이므로
#   1) 모델 6개 각각의 정확도 → 평균 ± 편차
#   2) 모델 6개의 확률을 평균 낸 결과(앙상블)도 같이 본다

import sys
import json
import csv
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.p3_train_lomo import build_model, predict, confusion, per_class_scores

NAME = sys.argv[1] if len(sys.argv) > 1 else "baseline"
SEQ_LENGTH = int(sys.argv[2]) if len(sys.argv) > 2 else 30
DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
RESULT_DIR = ROOT / "results"


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = np.load(DATA_DIR / f"windows_L{SEQ_LENGTH}_test.npz")
    X, y, dancer = data["X"], data["y"], data["member"]
    with open(DATA_DIR / "labels.json", encoding="utf-8") as f:
        labels = json.load(f)
    names = sorted(labels, key=labels.get)
    n = len(names)
    videos = sorted(set(zip(y.tolist(), dancer.tolist())))         # (곡 번호, 댄서) = 영상 하나

    models = sorted(MODEL_DIR.glob(f"{NAME}_L{SEQ_LENGTH}_*.pth"))
    print(f"모델 {len(models)}개 / 테스트 조각 {len(X)}개 / 영상 {len(videos)}개\n")

    rows, probs = [], []
    for path in models:
        model = build_model(NAME, SEQ_LENGTH, n).to(device)
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        prob = predict(model, X, device)
        probs.append(prob)
        win_acc = (prob.argmax(1) == y).mean()
        video_ok = sum(prob[(y == c) & (dancer == d)].mean(0).argmax() == c for c, d in videos)
        rows.append(dict(model=path.stem, window_acc=round(float(win_acc), 4),
                         video_correct=f"{video_ok}/{len(videos)}"))
        print(f"  {path.stem:28s} 조각 정확도 {win_acc:.3f}  영상 단위 {video_ok}/{len(videos)}")

    accs = np.array([r["window_acc"] for r in rows])
    print(f"\n모델 6개 평균: 조각 정확도 {accs.mean():.3f} ± {accs.std():.3f}")

    # 앙상블: 모델 6개 확률 평균
    ens = np.mean(probs, axis=0)
    pred = ens.argmax(1)
    cm = confusion(y, pred, n)
    p, r, f1 = per_class_scores(cm)
    print(f"앙상블: 조각 정확도 {(pred == y).mean():.3f}, 평균 F1 {f1.mean():.3f}")
    print("영상별 (앙상블, 조각 확률 평균):")
    for c, d in videos:
        m = (y == c) & (dancer == d)
        pv = ens[m].mean(0)
        print(f"  {names[c]:12s} {d:8s} → 예측 {names[pv.argmax()]:12s} "
              f"(확률 {' / '.join(f'{v:.2f}' for v in pv)})  조각 정확도 {(pred[m] == c).mean():.3f}")

    ens_video = sum(ens[(y == c) & (dancer == d)].mean(0).argmax() == c for c, d in videos)
    rows.append(dict(model="ensemble", window_acc=round(float((pred == y).mean()), 4),
                     video_correct=f"{ens_video}/{len(videos)}"))   # 마지막 줄: 앙상블 (p6 요약에서 사용)

    RESULT_DIR.mkdir(exist_ok=True)
    with open(RESULT_DIR / f"{NAME}_L{SEQ_LENGTH}_test.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)

    fig, ax = plt.subplots(figsize=(5, 4.3))
    ax.imshow(cm, cmap="Oranges")
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{cm[i, j]}\n({cm[i, j] / cm[i].sum():.0%})", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=10)
    ax.set_xticks(range(n), names); ax.set_yticks(range(n), names)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"{NAME} L{SEQ_LENGTH} on cover dances (ensemble of 6)\n"
                 f"window acc {(pred == y).mean():.3f}, single models {accs.mean():.3f} ± {accs.std():.3f}",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(RESULT_DIR / f"{NAME}_L{SEQ_LENGTH}_test_confusion.png", dpi=150)
    plt.close(fig)
    print(f"\n저장: {RESULT_DIR}")


if __name__ == "__main__":
    main()
