# 베이스라인 MLP를 "멤버 한 명씩 빼고 돌아가며 테스트" 방식으로 학습·평가하는 스크립트
# 실행: python scripts\p3_train_lomo.py           (30프레임 데이터셋, 베이스라인)
#       python scripts\p3_train_lomo.py 60        (60프레임 데이터셋, 먼저 p2_build_windows.py 60 실행)
#       python scripts\p3_train_lomo.py 30 --aug  (실험 1: 데이터 증강을 켜고 학습. 저장 이름 앞에 aug_)
#       python scripts\p3_train_lomo.py 30 --cnn  (실험 2: MLP 대신 시간 방향 합성곱. 저장 이름 앞에 cnn_)
#       python scripts\p3_train_lomo.py 150 --cnn --drop  (실험 5: CNN에 드롭아웃 추가. 저장 이름 cnn_drop_)
#       python scripts\p3_train_lomo.py 150 --gru   (실험 6: CNN 대신 GRU. 저장 이름 gru_)
#       python scripts\p3_train_lomo.py 150 --lstm  (실험 6: CNN 대신 LSTM. 저장 이름 lstm_)
#       python scripts\p3_train_lomo.py 150 --cnn --unison  (실험 7: 멤버마다 파트가 다른 조각을 학습에서 뺌. 저장 이름 cnn_unison_)
#         먼저 python scripts\p2b_unison_score.py 150 실행 필요
#       python scripts\p3_train_lomo.py 150 --cnn --weight  (실험 8: 파트 구간을 빼지 않고 학습 비중만 0.3배. 저장 이름 cnn_weight_)
#       ... --seed 1  (시드 반복: 무작위 시작값만 바꿔서 같은 실험을 다시. 저장 이름 끝에 _s1. 안 쓰면 기존과 같은 42)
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

SEQ_LENGTH = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 30
AUGMENT = "--aug" in sys.argv
MODEL = next((m for m in ["cnn", "gru", "lstm"] if f"--{m}" in sys.argv), "mlp")
DROPOUT = "--drop" in sys.argv
UNISON = "--unison" in sys.argv
WEIGHT = "--weight" in sys.argv
SEED_ARG = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else None
NAME = "_".join([n for n, on in [(MODEL, MODEL != "mlp"), ("drop", DROPOUT), ("unison", UNISON),
                                  ("weight", WEIGHT), ("aug", AUGMENT)] if on]) or "baseline"
if SEED_ARG is not None:
    NAME += f"_s{SEED_ARG}"                            # 예: cnn_s1 → checkpoints/cnn_s1_L150_Jeno.pth

# 실험 7: 일치도(멤버 6명이 같은 동작을 하는 정도) 하위 1/3 조각을 학습에서 뺌
#   진단: 파트가 갈리는 구간은 같은 곡·같은 시점인데 멤버마다 동작이 달라서 정확도가 0.53 (다 같이 추는 구간 0.85)
#   학습 조각에서만 뺌. 검증·테스트 조각은 그대로 → 이전 실험과 같은 기준으로 비교
UNISON_DROP = 1 / 3

# 실험 8: 파트 구간(일치도 하위 1/3)을 버리지 않고 학습 비중만 낮춤
#   진단: 실험 7에서 빼버렸더니 다 같이 추는 구간은 좋아졌지만(커버 0.876 → 0.932) 파트 구간을 아예 못 배워서 나빠짐(0.521 → 0.452)
#   방법: 손실(틀린 정도)을 계산할 때 파트 구간 조각은 0.3배로만 반영 → 덜 믿되 완전히 버리지는 않음
LOW_WEIGHT = 0.3   # 저장 파일 이름 앞부분

# 실험 1: 데이터 증강 범위 (학습 조각에만, 매 배치마다 무작위로 적용)
ROT_DEG = 15        # 몸 방향을 세로축 기준으로 ±15도 돌림   → 카메라 각도·몸 방향 차이
SCALE = 0.10        # 좌표 전체를 0.9~1.1배                  → 동작 크기 차이
SPEED = 0.10        # 동작 속도를 0.9~1.1배                  → 타이밍 차이

# 실험 5: 드롭아웃 비율 (학습 때만 특징의 30%를 무작위로 0으로 만듦)
DROP_P = 0.3

# 수업 코드와 같은 설정
BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001
SEED = 42 if SEED_ARG is None else SEED_ARG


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
# 1-1. 실험 2: 시간 방향 합성곱 (1D CNN)
#   진단: MLP는 조각을 숫자 2,970개로 펴서 넣기 때문에, 같은 동작도 조각 안 어느 프레임에
#         오느냐에 따라 완전히 다른 입력으로 본다. 조각은 0.5초마다 기계적으로 잘라서
#         동작의 위치가 매번 다르다.
#   방법: 5프레임(약 0.17초)을 보는 필터를 시간축을 따라 밀면서 적용 → 동작이 어디 있든 같은 필터가 반응
#         마지막에 시간축 평균(global average pooling) → 위치 정보를 버리고 "어떤 동작이 있었나"만 남김
# ---------------------------------------------------------------
#
# 실험 5: 드롭아웃 (dropout=True)
#   진단: 4초 이상에서 학습 정확도가 0.98~1.00 → 학습 데이터를 거의 다 외움
#   방법: 학습 때 각 층의 출력 중 30%를 매번 무작위로 0으로 만듦 → 특정 특징 몇 개에 기대서 외우기 어려워짐
#         평가 때(model.eval())는 자동으로 꺼짐. 가중치 수는 그대로
class ActionCNN(nn.Module):
    def __init__(self, num_classes, channels=64, kernel=5, dropout=False):
        super().__init__()
        # 드롭아웃이 없을 때는 층 목록이 실험 2와 똑같아야 이전에 저장한 cnn_ 모델을 그대로 불러올 수 있음
        drop1 = [nn.Dropout(DROP_P)] if dropout else []
        drop2 = [nn.Dropout(DROP_P)] if dropout else []
        self.network = nn.Sequential(
            nn.Conv1d(99, channels, kernel, padding=kernel // 2),        # (배치, 99, T) → (배치, 64, T)
            nn.ReLU(),
            nn.Conv1d(channels, channels, kernel, padding=kernel // 2),  # 두 층 → 한 번에 약 9프레임을 봄
            nn.ReLU(),
            *drop1,                                                      # 실험 5: 합성곱 특징에 드롭아웃
            nn.AdaptiveAvgPool1d(1),                                     # 시간축 평균 → (배치, 64, 1)
            nn.Flatten(),
            *drop2,                                                      # 실험 5: 마지막 판단 직전에도 드롭아웃
            nn.Linear(channels, num_classes),
        )

    def forward(self, x):
        return self.network(x.transpose(1, 2))   # (배치, T, 99) → (배치, 99, T): 관절 99개를 채널로


# ---------------------------------------------------------------
# 1-1-1. 실험 6: 순환 신경망 (GRU / LSTM)
#   진단: CNN은 약 9프레임 단위로 동작을 찾은 뒤 시간축 평균을 내서 "어떤 동작이 있었나"만 봄
#         → 동작의 순서(무엇 다음에 무엇이 오는가)는 버림
#   방법: 프레임을 처음부터 끝까지 순서대로 읽으면서 "기억(hidden state)"을 계속 고쳐 씀
#         → 마지막 프레임까지 읽은 뒤의 기억으로 곡을 판단 → 순서 정보가 들어감
#   GRU: 기억을 얼마나 지우고 새로 쓸지 정하는 문(gate) 2개 / LSTM: 문 3개 + 따로 보관하는 기억 칸
# ---------------------------------------------------------------
class ActionRNN(nn.Module):
    def __init__(self, num_classes, kind="gru", hidden=64):
        super().__init__()
        rnn = nn.GRU if kind == "gru" else nn.LSTM
        self.rnn = rnn(input_size=99, hidden_size=hidden, batch_first=True)   # 한 프레임(99개 숫자)씩 순서대로 읽음
        self.fc = nn.Linear(hidden, num_classes)

    def forward(self, x):                 # x: (배치, T, 99)
        out, _ = self.rnn(x)              # out: (배치, T, 64) 프레임마다의 기억
        return self.fc(out[:, -1])        # 마지막 프레임까지 읽은 기억 → 곡 3개 점수


def build_model(name, seq_length, num_classes):
    """저장 이름으로 모델 구조를 고른다 (p4_eval_test.py에서도 사용)"""
    if name.startswith("gru") or name.startswith("lstm"):
        return ActionRNN(num_classes, kind=name.split("_")[0])
    if name.startswith("cnn"):
        return ActionCNN(num_classes, dropout="drop" in name)
    return ActionMLP(seq_length * 99, num_classes)


# ---------------------------------------------------------------
# 1-2. 데이터 증강 (실험 1)
#   진단: 모델이 학습 멤버 4명이 추는 "특정 방식"을 외워서, 조금 다르게 추는 사람에게 안 통함
#   방법: 학습 때마다 조각을 살짝 변형해서, 사람마다 다른 각도·크기·속도를 흉내 냄
# ---------------------------------------------------------------
def augment(X):
    """X: (배치, 프레임, 99) → 같은 모양으로 변형해서 반환"""
    B, T, _ = X.shape
    P = X.view(B, T, 33, 3)                                  # 관절 33개 × (x, y, z)

    # (1) 세로축(y) 기준 회전: x, z만 바뀜
    a = torch.deg2rad((torch.rand(B, device=X.device) * 2 - 1) * ROT_DEG)
    cos, sin = torch.cos(a)[:, None, None], torch.sin(a)[:, None, None]
    x, y, z = P[..., 0], P[..., 1], P[..., 2]
    P = torch.stack([cos * x + sin * z, y, -sin * x + cos * z], dim=-1)

    # (2) 크기: 좌표 전체에 같은 배율 (원점이 엉덩이라 엉덩이 기준으로 커지고 작아짐)
    s = 1 + (torch.rand(B, device=X.device) * 2 - 1) * SCALE
    P = P * s[:, None, None, None]

    # (3) 속도: 조각 가운데를 기준으로 시간을 늘이거나 줄여서 다시 T프레임으로 뽑음 (선형 보간)
    v = 1 + (torch.rand(B, device=X.device) * 2 - 1) * SPEED
    c = (T - 1) / 2
    t = torch.arange(T, device=X.device, dtype=X.dtype)
    src = (c + (t[None, :] - c) * v[:, None]).clamp(0, T - 1)   # (B, T) 원래 조각에서 가져올 위치
    lo = src.floor().long()
    hi = (lo + 1).clamp(max=T - 1)
    w = (src - lo)[:, :, None, None]
    idx = torch.arange(B, device=X.device)[:, None]
    P = P[idx, lo] * (1 - w) + P[idx, hi] * w

    return P.reshape(B, T, 99)


# ---------------------------------------------------------------
# 2. 한 회차 학습: 학습 멤버로 학습하고, 검증 멤버 정확도가 가장 높을 때 모델 저장
# ---------------------------------------------------------------
def train_one_fold(X_tr, y_tr, X_va, y_va, num_classes, save_path, device, w_tr=None):
    torch.manual_seed(SEED)
    if w_tr is None:                                   # 조각별 학습 비중 (실험 8 외에는 모두 1)
        w_tr = np.ones(len(y_tr), dtype=np.float32)
    train_loader = DataLoader(TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr), torch.tensor(w_tr)),
                              batch_size=BATCH_SIZE, shuffle=True)
    model = build_model(NAME, SEQ_LENGTH, num_classes).to(device)
    criterion = nn.CrossEntropyLoss(reduction="none")  # 조각마다 손실을 따로 받아서 비중을 곱함
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_acc, history = -1.0, []
    for epoch in range(EPOCHS):
        model.train()
        correct = 0
        for X, y, w in train_loader:
            X, y, w = X.to(device), y.to(device), w.to(device)
            if AUGMENT:
                X = augment(X)
            optimizer.zero_grad()
            logits = model(X)
            loss = (criterion(logits, y) * w).sum() / w.sum()   # 비중을 반영한 평균 (모두 1이면 기존과 같음)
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
    keep = np.ones(len(X), dtype=bool)                 # 학습에 쓸 조각 (실험 7에서만 일부 False)
    weight = np.ones(len(X), dtype=np.float32)         # 조각별 학습 비중 (실험 8에서만 일부 0.3)
    if UNISON or WEIGHT:
        score = np.load(DATA_DIR / f"unison_L{SEQ_LENGTH}.npz")["score"]
        cut = np.quantile(score, UNISON_DROP)
    if WEIGHT:
        weight[score < cut] = LOW_WEIGHT
        print(f"[실험 8] 일치도 {cut:.3f} 미만 조각 {np.sum(score < cut)}개의 학습 비중을 {LOW_WEIGHT}배로")
    if UNISON:
        keep = score >= cut
        print(f"[실험 7] 일치도 {cut:.3f} 미만 조각 {np.sum(~keep)}개를 학습에서 뺌 "
              f"(곡별: {', '.join(f'{nm} {np.sum(~keep & (y == labels[nm]))}' for nm in sorted(labels, key=labels.get))})")

    n_params = sum(p.numel() for p in build_model(NAME, SEQ_LENGTH, 3).parameters())
    print(f"[{NAME}] 가중치 {n_params:,}개 / Device: {device} / 조각 길이 {SEQ_LENGTH} / 조각 {len(X)}개 / 멤버 {members}\n")

    rows, all_true, all_pred = [], [], []
    for k, test_m in enumerate(members):
        val_m = members[(k + 1) % len(members)]        # 검증은 다음 순서 멤버
        tr = (member != test_m) & (member != val_m) & keep
        va = member == val_m
        te = member == test_m

        model, best_val, hist = train_one_fold(
            X[tr], y[tr], X[va], y[va], n,
            MODEL_DIR / f"{NAME}_L{SEQ_LENGTH}_{test_m}.pth", device, w_tr=weight[tr])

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
    with open(RESULT_DIR / f"{NAME}_L{SEQ_LENGTH}_folds.csv", "w", newline="", encoding="utf-8-sig") as f:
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
    ax.set_title(f"{NAME}, {SEQ_LENGTH} frames, 6 folds total\n"
                 f"accuracy {accs.mean():.3f} ± {accs.std():.3f}, macro F1 {f1.mean():.3f}", fontsize=10)
    fig.tight_layout()
    fig.savefig(RESULT_DIR / f"{NAME}_L{SEQ_LENGTH}_confusion.png", dpi=150)
    plt.close(fig)

    # ---- 저장: 회차별 정확도 그림 ----
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar([r_["test"] for r_ in rows], accs, color="#006CB8")
    ax.axhline(accs.mean(), color="gray", ls="--", lw=1, label=f"mean {accs.mean():.3f}")
    ax.axhline(1 / n, color="red", ls=":", lw=1, label=f"chance {1 / n:.3f}")
    for i, a in enumerate(accs):
        ax.text(i, a + 0.01, f"{a:.2f}", ha="center", fontsize=9)
    ax.set_ylim(0, 1); ax.set_ylabel("Test accuracy (window)")
    ax.set_title(f"{NAME}, {SEQ_LENGTH} frames: accuracy per test member", fontsize=10)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(RESULT_DIR / f"{NAME}_L{SEQ_LENGTH}_accuracy.png", dpi=150)
    plt.close(fig)

    print(f"\n저장: {RESULT_DIR}")


if __name__ == "__main__":
    main()
