# 베이스라인 MLP를 "멤버 한 명씩 빼고 돌아가며 테스트" 방식으로 학습·평가하는 스크립트
# 실행: python scripts\p3_train_lomo.py           (30프레임 데이터셋)
#       python scripts\p3_train_lomo.py 60        (60프레임 데이터셋, 먼저 p2_build_windows.py 60 실행)
#
# 입력: data/dataset/windows_L{길이}.npz, data/dataset/labels.json
# 출력: checkpoints/baseline_L{길이}_{테스트 멤버}.pth   회차별 모델
#       results/baseline_L{길이}_folds.csv               회차별 정확도
#       results/baseline_L{길이}_confusion.png           혼동 행렬 (6회차 합계)
#       results/baseline_L{길이}_accuracy.png            회차별 정확도 막대그래프
#
# 모델·학습 설정은 수업 코드 p3_train_mlp.py 와 똑같이 둔다 (베이스라인이므로)

import sys
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
RESULT_DIR = ROOT / "results"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

SEQ_LENGTH = int(sys.argv[1]) if len(sys.argv) > 1 else 30

# 수업 코드와 같은 설정
BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001
SEED = 42


# ---------------------------------------------------------------
# 1. 모델: 수업 코드의 ActionMLP 그대로 (입력 크기만 조각 길이에 맞춤)
# ---------------------------------------------------------------
class ActionMLP(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),                  # (배치, 30, 99) → (배치, 2970)
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),    # 곡 3개에 대한 점수(logit)
        )

    def forward(self, x):
        return self.network(x)


# ---------------------------------------------------------------
# 2. 한 회차 학습: 학습 멤버로 학습하고, 검증 멤버 정확도가 가장 높을 때 모델 저장
# ---------------------------------------------------------------
def train_one_fold(X_tr, y_tr, X_va, y_va, num_classes, save_path, device):
    torch.manual_seed(SEED)
    train_loader = DataLoader(TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr)),
                              batch_size=BATCH_SIZE, shuffle=True)
    model = ActionMLP(SEQ_LENGTH * 99, num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_acc, history = -1.0, []
    for epoch in range(EPOCHS):
        model.train()
        correct = 0
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(X)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            correct += (logits.argmax(1) == y).sum().item()
        train_acc = correct / len(y_tr)

        val_acc = (predict(model, X_va, device).argmax(1) == y_va).mean()
        history.append((train_acc, val_acc))
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), save_path)

    model.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))
    return model, best_val_acc, history


def predict(model, X, device):
    """조각마다 곡별 확률 (N, 곡 수)"""
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X).to(device))
        return torch.softmax(logits, dim=1).cpu().numpy()


# ---------------------------------------------------------------
# 3. 평가 지표: 혼동 행렬, 정밀도·재현율·F1 (sklearn 없이 직접 계산)
# ---------------------------------------------------------------
def confusion(y_true, y_pred, n):
    cm = np.zeros((n, n), dtype=int)       # 행 = 실제, 열 = 예측
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def per_class_scores(cm):
    tp = np.diag(cm).astype(float)
    precision = tp / np.maximum(cm.sum(axis=0), 1)   # 그 곡이라고 예측한 것 중 맞은 비율
    recall = tp / np.maximum(cm.sum(axis=1), 1)      # 실제 그 곡 중 찾아낸 비율
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    return precision, recall, f1


# ---------------------------------------------------------------
# 4. 전체 실행: 멤버 6명이 한 번씩 테스트
# ---------------------------------------------------------------
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = np.load(DATA_DIR / f"windows_L{SEQ_LENGTH}.npz")
    X, y, member = data["X"], data["y"], data["member"]
    with open(DATA_DIR / "labels.json", encoding="utf-8") as f:
        labels = json.load(f)
    names = sorted(labels, key=labels.get)            # 번호 순 곡 이름
    n = len(names)
    members = sorted(set(member.tolist()))

    print(f"Device: {device} / 조각 길이 {SEQ_LENGTH} / 조각 {len(X)}개 / 멤버 {members}\n")

    rows, all_true, all_pred = [], [], []
    for k, test_m in enumerate(members):
        val_m = members[(k + 1) % len(members)]        # 검증은 다음 순서 멤버
        tr = (member != test_m) & (member != val_m)
        va = member == val_m
        te = member == test_m

        model, best_val, hist = train_one_fold(
            X[tr], y[tr], X[va], y[va], n,
            MODEL_DIR / f"baseline_L{SEQ_LENGTH}_{test_m}.pth", device)

        prob = predict(model, X[te], device)
        pred = prob.argmax(1)
        win_acc = (pred == y[te]).mean()

        # 영상 단위 예측: 한 영상의 조각 확률을 평균 내서 가장 높은 곡 (수업 코드 p4와 같은 방식)
        video_ok = [prob[y[te] == c].mean(0).argmax() == c for c in range(n)]

        rows.append(dict(test=test_m, val=val_m, train_acc=hist[-1][0], best_val_acc=best_val,
                         test_window_acc=win_acc, test_video_correct=f"{sum(video_ok)}/{n}"))
        all_true.extend(y[te]); all_pred.extend(pred)
        print(f"[{k + 1}/{len(members)}] 테스트 {test_m:8s} 검증 {val_m:8s} | "
              f"학습 {hist[-1][0]:.3f}  검증 최고 {best_val:.3f}  테스트 {win_acc:.3f}  "
              f"영상 단위 {sum(video_ok)}/{n}")

    # ---- 요약 ----
    accs = np.array([r["test_window_acc"] for r in rows])
    cm = confusion(np.array(all_true), np.array(all_pred), n)
    p, r, f1 = per_class_scores(cm)
    print(f"\n테스트 정확도 (조각 단위): 평균 {accs.mean():.3f} ± {accs.std():.3f}")
    print("곡별 정밀도 / 재현율 / F1")
    for i, name in enumerate(names):
        print(f"  {name:12s} {p[i]:.3f} / {r[i]:.3f} / {f1[i]:.3f}")
    print(f"  평균 F1 {f1.mean():.3f}")

    # ---- 저장: 회차별 표 ----
    import csv
    with open(RESULT_DIR / f"baseline_L{SEQ_LENGTH}_folds.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)

    # ---- 저장: 혼동 행렬 그림 ----
    fig, ax = plt.subplots(figsize=(5, 4.3))
    ax.imshow(cm, cmap="Blues")
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{cm[i, j]}\n({cm[i, j] / cm[i].sum():.0%})", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=10)
    ax.set_xticks(range(n), names); ax.set_yticks(range(n), names)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"Baseline MLP, {SEQ_LENGTH} frames, 6 folds total\n"
                 f"accuracy {accs.mean():.3f} ± {accs.std():.3f}, macro F1 {f1.mean():.3f}", fontsize=10)
    fig.tight_layout()
    fig.savefig(RESULT_DIR / f"baseline_L{SEQ_LENGTH}_confusion.png", dpi=150)
    plt.close(fig)

    # ---- 저장: 회차별 정확도 그림 ----
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar([r_["test"] for r_ in rows], accs, color="#006CB8")
    ax.axhline(accs.mean(), color="gray", ls="--", lw=1, label=f"mean {accs.mean():.3f}")
    ax.axhline(1 / n, color="red", ls=":", lw=1, label=f"chance {1 / n:.3f}")
    for i, a in enumerate(accs):
        ax.text(i, a + 0.01, f"{a:.2f}", ha="center", fontsize=9)
    ax.set_ylim(0, 1); ax.set_ylabel("Test accuracy (window)")
    ax.set_title(f"Baseline MLP, {SEQ_LENGTH} frames: accuracy per test member", fontsize=10)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(RESULT_DIR / f"baseline_L{SEQ_LENGTH}_accuracy.png", dpi=150)
    plt.close(fig)

    print(f"\n저장: {RESULT_DIR}")


if __name__ == "__main__":
    main()
