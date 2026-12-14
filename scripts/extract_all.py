# data/videos 의 영상 18개에서 3D 관절을 뽑아 곡별 폴더에 저장하는 스크립트
# 실행: python scripts\extract_all.py
#
# 저장 위치: data/raw_keypoints/{곡}/{곡}_{멤버}.npz
#   → 수업 코드 p2_create_dataset.py 가 "폴더 이름 = 클래스 이름"으로 읽기 때문에 곡별 폴더로 나눔
# 이미 있는 파일은 건너뜀 (중간에 꺼도 다시 실행하면 이어서 함)
#
# 테스트 영상(커버댄스): python scripts\extract_all.py --test
#   data/videos_test → data/test_keypoints/{곡}/{곡}_{댄서}.npz
#
# 관절 추출은 수업 코드 p1_create_raw_keypoints.py 의 extract_3d_keypoints 를 그대로 사용

import os
import sys
import time
import glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import scripts.p1_create_raw_keypoints as p1

TEST = "--test" in sys.argv
VIDEO_DIR = os.path.join(ROOT, "data", "videos_test" if TEST else "videos")
OUT_DIR = os.path.join(ROOT, "data", "test_keypoints" if TEST else "raw_keypoints")


def main():
    videos = sorted(glob.glob(os.path.join(VIDEO_DIR, "*.mp4")))
    print(f"영상 {len(videos)}개")

    for i, path in enumerate(videos, 1):
        name = os.path.splitext(os.path.basename(path))[0]   # 예: Boom_Jisung
        song = name.split("_")[0]                            # 예: Boom
        song_dir = os.path.join(OUT_DIR, song)
        os.makedirs(song_dir, exist_ok=True)

        if os.path.exists(os.path.join(song_dir, f"{name}.npz")):
            print(f"[{i}/{len(videos)}] 건너뜀 (이미 있음): {name}")
            continue

        # 영상마다 모델을 새로 만든다.
        # 이전 영상의 마지막 자세를 이어서 추적하지 않도록 하기 위해서 (선 과제 때 정한 것)
        p1.pose_model = p1.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=2,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        t0 = time.time()
        print(f"[{i}/{len(videos)}] 추출 중: {name}")
        p1.extract_3d_keypoints(path, song_dir, name)
        print(f"    {(time.time() - t0) / 60:.1f}분 걸림")

    print("완료")


if __name__ == "__main__":
    main()
