# 데모 영상 만들기: 처음 보는 커버댄스 영상 위에 최종 모델의 예측 곡과 확률을 표시
# 실행: python scripts\p7_make_demo.py
# 먼저 필요한 것: data/videos_test/*.mp4, windows_L150_test.npz, checkpoints/gru_weight_L150_*.pth, ffmpeg
# 출력: results/demo.mp4 (1280x720, 30fps, 소리 없음) — 영상 저작권 때문에 저장소에는 올리지 않음
#
# 예측 방식 (실제로 쓸 때와 같게):
#   화면의 t초에는 "t초 직전 5초(150프레임)" 조각만 보고 예측 → 미래 프레임은 안 씀
#   조각은 0.5초(15프레임)마다 하나 → 예측도 0.5초마다 바뀜. 처음 5초는 볼 조각이 없어서 예측 없음
#   최종 모델: GRU 5초 + 파트 구간 비중 0.3 (시드 42), 회차별 모델 6개의 확률 평균(앙상블)

import sys
import subprocess
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.p3_train_lomo import build_model, predict

NAME = "gru_weight"
SEQ_LENGTH = 150
FPS = 30
W, H = 1280, 720
VIDEO_DIR = ROOT / "data" / "videos_test"
DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
OUT = ROOT / "results" / "demo.mp4"
LABELS = ["Boom", "HelloFuture", "Ridin"]
COLORS = [(80, 160, 255), (120, 200, 90), (230, 120, 200)]   # BGR: Boom 주황, HelloFuture 초록, Ridin 분홍

# 보여줄 구간: (곡, 커버, 시작 초, 끝 초)
# 최종 안내: 데모에는 모델 설명을 넣지 않음 (처음에 클래스 이름 자막 정도만 가능) → 화면 글자는 곡 이름·구간만
CLIPS = [
    ("Boom", "cover1", 128, 153),
    ("HelloFuture", "cover2", 118, 150),   # 앞 13초는 맞히다가 뒤 19초는 틀림 (실패 장면)
    ("Ridin", "cover1", 52, 80),
]
TITLE_SEC = 2.0


def ensemble_probs():
    data = np.load(DATA_DIR / f"windows_L{SEQ_LENGTH}_test.npz")
    probs = []
    for path in sorted(MODEL_DIR.glob(f"{NAME}_L{SEQ_LENGTH}_*.pth")):
        model = build_model(NAME, SEQ_LENGTH, 3)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        probs.append(predict(model, data["X"].astype(np.float32), "cpu"))
    print(f"모델 {len(probs)}개 앙상블")
    return np.mean(probs, axis=0), data["y"], data["member"], data["start"]


def text(img, s, org, scale, color, thick=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def title_card(lines):
    img = np.full((H, W, 3), 25, np.uint8)
    y = H // 2 - 30 * (len(lines) - 1)
    for i, (s, scale) in enumerate(lines):
        (tw, _), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        text(img, s, ((W - tw) // 2, y), scale, (240, 240, 240), 2)
        y += int(70 * scale) + 10
    return img


def draw_panel(frame, true_c, prob, t_sec):
    """왼쪽 위: 정답, 예측, 곡별 확률 막대"""
    overlay = frame.copy()
    cv2.rectangle(overlay, (16, 16), (470, 222), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)
    text(frame, f"True: {LABELS[true_c]}", (32, 52), 0.8, (235, 235, 235), 2)
    if prob is None:
        text(frame, "Prediction: waiting for 5 s of motion", (32, 92), 0.65, (180, 180, 180), 1)
        return
    pred = int(prob.argmax())
    ok = pred == true_c
    col = (90, 220, 90) if ok else (60, 60, 240)
    text(frame, f"Prediction: {LABELS[pred]} {prob[pred]:.0%}  {'O' if ok else 'X'}", (32, 92), 0.8, col, 2)
    for i, (lab, p) in enumerate(zip(LABELS, prob)):
        y = 120 + i * 32
        text(frame, lab, (32, y + 18), 0.55, (220, 220, 220), 1)
        cv2.rectangle(frame, (170, y + 2), (170 + 260, y + 24), (70, 70, 70), -1)
        cv2.rectangle(frame, (170, y + 2), (170 + int(260 * p), y + 24), COLORS[i], -1)
        text(frame, f"{p:.2f}", (440 - 40, y + 19), 0.5, (255, 255, 255), 1)


def draw_strip(frame, seg_ok, k_now, note):
    """아래: 이 구간 전체의 정답/오답 띠 + 현재 위치"""
    x0, x1, y0 = 40, W - 40, H - 40
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0 - 16, y0 - 40), (x1 + 16, H - 10), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)
    n = len(seg_ok)
    for i, v in enumerate(seg_ok):
        a = x0 + (x1 - x0) * i // n
        b = x0 + (x1 - x0) * (i + 1) // n
        c = (60, 60, 60) if v is None else ((90, 200, 90) if v else (60, 60, 230))
        cv2.rectangle(frame, (a, y0), (b, y0 + 14), c, -1)
    xc = x0 + (x1 - x0) * k_now // n
    cv2.line(frame, (xc, y0 - 6), (xc, y0 + 20), (255, 255, 255), 2)
    text(frame, note, (x0, y0 - 12), 0.65, (230, 230, 230), 1)


def fit(frame):
    h, w = frame.shape[:2]
    s = min(W / w, H / h)
    small = cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    out = np.zeros((H, W, 3), np.uint8)
    y, x = (H - small.shape[0]) // 2, (W - small.shape[1]) // 2
    out[y:y + small.shape[0], x:x + small.shape[1]] = small
    return out


def main():
    P, y, who, start = ensemble_probs()
    OUT.parent.mkdir(exist_ok=True)
    ff = subprocess.Popen(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                           "-crf", "22", "-pix_fmt", "yuv420p", str(OUT)], stdin=subprocess.PIPE)

    intro = title_card([("Classes: Boom / Hello Future / Ridin", 1.1),
                        ("NCT DREAM cover dance videos", 0.8)])
    for _ in range(int(TITLE_SEC * 1.5 * FPS)):
        ff.stdin.write(intro.tobytes())

    for song, cover, t0, t1 in CLIPS:
        c = LABELS.index(song)
        k = (y == c) & (who == cover)
        ends, probs = start[k] + SEQ_LENGTH, P[k]          # 조각이 끝나는 프레임 = 그 예측을 보여줄 수 있는 첫 프레임
        order = np.argsort(ends)
        ends, probs = ends[order], probs[order]

        def prob_at(f):
            i = np.searchsorted(ends, f, side="right") - 1
            return None if i < 0 or f - ends[i] > 30 else probs[i]   # 빠진 프레임으로 조각이 없으면 1초까지만 유지

        frames = range(int(t0 * FPS), int(t1 * FPS))
        seg = [prob_at(f) for f in frames]
        seg_ok = [None if p is None else bool(p.argmax() == c) for p in seg]
        acc = np.mean([v for v in seg_ok if v is not None])

        card = title_card([(f"{song} - {cover}", 1.2), (f"{t0}-{t1} s", 0.7)])
        for _ in range(int(TITLE_SEC * FPS)):
            ff.stdin.write(card.tobytes())

        cap = cv2.VideoCapture(str(VIDEO_DIR / f"{song}_{cover}.mp4"))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frames[0])
        for i, f in enumerate(frames):
            ok, frame = cap.read()
            if not ok:
                break
            frame = fit(frame)
            draw_panel(frame, c, seg[i], f / FPS)
            draw_strip(frame, seg_ok, i, f"{song} {cover}  {f / FPS:5.1f} s   correct in this clip: {acc:.0%}")
            ff.stdin.write(frame.tobytes())
        cap.release()
        print(f"{song} {cover} {t0}~{t1}초: 이 구간 정답 비율 {acc:.0%}")

    ff.stdin.close()
    ff.wait()
    print(f"저장: {OUT}")


if __name__ == "__main__":
    main()
