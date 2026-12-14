# 시드 반복 결과 요약: 실험마다 시드 3개(42, 1, 2)의 평균 ± 표준편차
# 실행: python scripts\p6_seed_summary.py
# 먼저 필요한 것: run_seeds.bat (각 설정의 p3 + p4 결과 csv)
# 출력: results/summary_seeds.csv, results/summary_seeds.png

import csv
import warnings
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULT_DIR = ROOT / "results"
warnings.filterwarnings("ignore", category=RuntimeWarning)   # 앙상블 값이 없는 시드가 있을 때 경고만 숨김
SEEDS = [None, 1, 2]                 # None = 처음 돌린 기본 시드 42 (이름 끝에 _s 없음)

# (보고서용 이름, 저장 이름, 조각 길이)
CONFIGS = [
    ("MLP 1s (baseline)", "baseline", 30),
    ("MLP 1s + augment", "aug", 30),
    ("CNN 1s", "cnn", 30),
    ("CNN 5s (final)", "cnn", 150),
    ("CNN 5s + dropout", "cnn_drop", 150),
    ("GRU 5s", "gru", 150),
    ("LSTM 5s", "lstm", 150),
    ("CNN 5s + drop part windows", "cnn_unison", 150),
    ("CNN 5s + weight part windows 0.3", "cnn_weight", 150),
    ("GRU 5s + weight part windows 0.3", "gru_weight", 150),
]


def read_csv(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def one_run(name, L):
    """시드 하나의 결과: 멤버 테스트 평균, 커버 모델별 평균, 커버 앙상블"""
    folds = read_csv(RESULT_DIR / f"{name}_L{L}_folds.csv")
    test = read_csv(RESULT_DIR / f"{name}_L{L}_test.csv")
    member = np.mean([float(r["test_window_acc"]) for r in folds])
    single = np.mean([float(r["window_acc"]) for r in test if r["model"] != "ensemble"])
    ens = [float(r["window_acc"]) for r in test if r["model"] == "ensemble"]
    return member, single, (ens[0] if ens else np.nan)


def main():
    rows = []
    for label, base, L in CONFIGS:
        runs, missing = [], []
        for s in SEEDS:
            name = base if s is None else f"{base}_s{s}"
            try:
                runs.append(one_run(name, L))
            except FileNotFoundError:
                missing.append(name)
        if not runs:
            print(f"{label:34s} 결과 없음 ({', '.join(missing)})")
            continue
        R = np.array(runs)
        row = {"config": label, "name": base, "L": L, "n_seeds": len(runs)}
        for j, key in enumerate(["member", "cover_single", "cover_ensemble"]):
            row[f"{key}_mean"] = round(float(np.nanmean(R[:, j])), 4)
            row[f"{key}_std"] = round(float(np.nanstd(R[:, j])), 4)
            row[f"{key}_runs"] = " ".join(f"{v:.3f}" for v in R[:, j])
        rows.append(row)
        print(f"{label:34s} 시드 {len(runs)}개 | 멤버 {row['member_mean']:.3f} ± {row['member_std']:.3f}"
              f" | 커버 모델별 {row['cover_single_mean']:.3f} ± {row['cover_single_std']:.3f}"
              f" | 커버 앙상블 {row['cover_ensemble_mean']:.3f} ± {row['cover_ensemble_std']:.3f}"
              + (f"  (없음: {', '.join(missing)})" if missing else ""))

    with open(RESULT_DIR / "summary_seeds.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    # 그래프: 실험별 멤버 테스트 / 커버 앙상블 (막대 = 시드 평균, 선 = 시드 표준편차)
    fig, ax = plt.subplots(figsize=(10, 0.55 * len(rows) + 1.5))
    yy = np.arange(len(rows))[::-1]
    h = 0.38
    for off, key, color, lab in [(h / 2, "member", "tab:gray", "member test (6 folds)"),
                                 (-h / 2, "cover_ensemble", "tab:blue", "cover test (ensemble)")]:
        m = np.array([r[f"{key}_mean"] for r in rows]); sd = np.array([r[f"{key}_std"] for r in rows])
        ax.barh(yy + off, m, h, xerr=sd, color=color, alpha=0.85, label=lab, capsize=3)
        for yi, v in zip(yy + off, m):
            ax.text(v + 0.012, yi, f"{v:.3f}", va="center", fontsize=8)
    ax.set_yticks(yy); ax.set_yticklabels([f"{r['config']}  (n={r['n_seeds']})" for r in rows], fontsize=9)
    ax.axvline(1 / 3, color="black", ls=":", lw=1); ax.text(1 / 3 + 0.005, yy[0] + 0.6, "chance", fontsize=8)
    ax.set_xlim(0.3, 0.85); ax.set_xlabel("window accuracy (mean ± std over seeds)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8)   # 그래프 밖 아래 (막대 숫자 안 가리게)
    ax.set_title("All experiments, repeated with 3 seeds")
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "summary_seeds.png", dpi=150)
    plt.close(fig)
    print(f"\n저장: {RESULT_DIR / 'summary_seeds.csv'}, summary_seeds.png")


if __name__ == "__main__":
    main()
