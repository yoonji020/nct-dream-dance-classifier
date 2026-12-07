# 해상도가 관절 추출 품질에 영향을 주는지 확인하는 실험
# 같은 영상(Boom_Jisung)의 1080p 원본과 480p 변환본에서 앞 60초만 관절을 뽑아 비교한다
# 실행: python scripts\compare_resolution.py

import os
import sys
import numpy as np
import cv2
import mediapipe as mp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIDEOS = {
    "1080p": os.path.join(ROOT, "data", "raw_videos", "Boom_Jisung.mp4"),
    "480p": os.path.join(ROOT, "data", "videos", "Boom_Jisung.mp4"),
}
SECONDS = 60
BODY = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]  # 얼굴·손가락 제외 몸 관절


def extract(path):
    """앞 SECONDS초 동안 프레임마다 33개 관절 (x, y, z)와 visibility를 뽑는다. 못 찾은 프레임은 NaN"""
    pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=2,
                                  smooth_landmarks=True, min_detection_confidence=0.5,
                                  min_tracking_confidence=0.5)
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(round(fps * SECONDS))
    pts, vis = [], []
    for _ in range(n):
        ok, frame = cap.read()
        if not ok:
            break
        res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if res.pose_world_landmarks:
            lm = res.pose_world_landmarks.landmark
            pts.append([[p.x, -p.y, p.z] for p in lm])
            vis.append([p.visibility for p in lm])
        else:
            pts.append(np.full((33, 3), np.nan))
            vis.append(np.full(33, np.nan))
    cap.release()
    return np.array(pts), np.array(vis), fps


results = {}
for name, path in VIDEOS.items():
    if not os.path.exists(path):
        sys.exit(f"파일 없음: {path}")
    print(f"{name} 추출 중... (몇 분 걸림)")
    results[name] = extract(path)

print("\n결과 (앞 60초)")
print(f"{'':6s} {'fps':>5s} {'프레임':>6s} {'못찾음':>6s} {'visibility':>10s} {'떨림':>8s}")
for name, (pts, vis, fps) in results.items():
    missing = np.isnan(pts[:, 0, 0]).sum()
    v = np.nanmean(vis[:, BODY])
    body = pts[:, BODY]
    acc = np.linalg.norm(np.diff(body, n=2, axis=0), axis=2)   # 가속도 크기 = 떨림
    jitter = np.nanmean(acc) * 100
    print(f"{name:6s} {fps:5.1f} {len(pts):6d} {missing:6d} {v:10.3f} {jitter:8.2f}")

# 같은 프레임끼리 관절 위치 차이 (두 영상 모두 30fps라 프레임 번호가 같은 순간)
a, b = results["1080p"][0], results["480p"][0]
m = min(len(a), len(b))
diff = np.linalg.norm(a[:m, BODY] - b[:m, BODY], axis=2) * 100
print(f"\n같은 프레임의 관절 위치 차이: 평균 {np.nanmean(diff):.2f}cm, 중앙값 {np.nanmedian(diff):.2f}cm")
