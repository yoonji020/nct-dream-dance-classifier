# 받은 영상을 같은 조건으로 맞추는 스크립트
# 실행: python scripts\prepare_videos.py
#
# 입력: data/raw_videos/{곡}_{멤버}.mp4   (download_videos.py 로 받은 원본)
# 출력: data/videos/{곡}_{멤버}.mp4       (480×854, 30fps, H.264, 소리 없음, 끝 로고 화면 제거)
#
# 왜 맞추나
#   - 받은 영상의 화질(480p/720p/1080p)과 프레임레이트(30/60fps)가 섞여 있었다.
#   - 화질 차이가 곡마다 다르게 섞이면 모델이 안무 대신 화질 차이로 곡을 맞힐 수 있다.
#   - 60fps 영상이 섞이면 같은 30프레임이 0.5초와 1초로 길이가 달라진다.
#   - 1080p와 480p로 관절을 뽑아 비교했을 때 품질 차이가 거의 없었다 (compare_resolution.py).
#
# 테스트 영상(커버댄스): python scripts\prepare_videos.py --test
#   data/raw_videos_test → data/videos_test
#   커버댄스는 흰 배경이 아니라서 끝 로고 자동 찾기를 쓰지 않고,
#   data/test_video_list.csv 의 start, end(초)가 있으면 그 구간만 사용한다.
#
# 필요: ffmpeg (conda 환경에 포함)

import sys
import csv
import subprocess
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TEST = "--test" in sys.argv
IN_DIR = ROOT / "data" / ("raw_videos_test" if TEST else "raw_videos")
OUT_DIR = ROOT / "data" / ("videos_test" if TEST else "videos")
OUT_DIR.mkdir(parents=True, exist_ok=True)

WIDTH, HEIGHT, FPS = 480, 854, 30
WHITE_RATIO = 0.5     # 흰 배경 비율이 이보다 낮아지면 로고 화면으로 봄
MARGIN = 0.5          # 로고 화면이 시작되기 몇 초 전에서 자를지


def duration(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "csv=p=0", str(path)], capture_output=True, text=True).stdout
    return float(out)


def find_end(path):
    """
    영상 마지막 30초를 1초에 10장씩 작게 읽어서, 프레임마다 흰 배경 비율을 계산한다.
    흰 배경 비율이 처음으로 50% 아래로 떨어지는 지점 = 끝 로고 화면이 시작되는 지점.
    """
    d = duration(path)
    start = max(0, d - 30)
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-ss", str(start), "-i", str(path),
                          "-vf", "fps=10,scale=48:86", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, 86, 48, 3)
    white = (frames.min(axis=3) > 200).mean(axis=(1, 2))     # 세 색 모두 200 넘는 픽셀 = 흰색
    bad = np.where(white < WHITE_RATIO)[0]
    return start + bad[0] / 10 if len(bad) else d


def test_ranges():
    """test_video_list.csv 에서 {곡_댄서: (start, end)} 읽기. 빈칸은 None"""
    ranges = {}
    with open(ROOT / "data" / "test_video_list.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            name = f"{r['song'].strip()}_{r['dancer'].strip()}"
            s = float(r["start"]) if r.get("start", "").strip() else None
            e = float(r["end"]) if r.get("end", "").strip() else None
            ranges[name] = (s, e)
    return ranges


def main():
    videos = sorted(p for p in IN_DIR.glob("*_*.mp4") if not p.name.endswith(".tmp.mp4"))
    ranges = test_ranges() if TEST else {}
    print(f"영상 {len(videos)}개")
    for path in videos:
        out = OUT_DIR / path.name
        if out.exists():
            print(f"  건너뜀 (이미 있음): {path.name}")
            continue
        if TEST:
            start, end = ranges.get(path.stem, (None, None))
            start = start or 0
            end = end or duration(path)
            # 커버댄스는 가로 영상이 많다. 480×854 안에 억지로 넣으면 사람이 아주 작아져서,
            # 비율은 그대로 두고 세로만 854에 맞춘다 → 화면 속 사람 크기가 학습 영상과 비슷해짐
            vf = f"scale=-2:{HEIGHT}:flags=lanczos,fps={FPS}"
        else:
            start = 0
            end = find_end(path) - MARGIN
            vf = f"scale={WIDTH}:{HEIGHT}:flags=lanczos,fps={FPS}"
        # -nostdin: 실행 중에 키보드를 눌러도 ffmpeg가 명령 입력 모드로 멈추지 않게 함
        # 임시 이름으로 만든 뒤 다 끝나면 이름을 바꿈 → 중간에 끊겨도 덜 만든 파일이 "완료"로 취급되지 않음
        tmp = out.with_suffix(".tmp.mp4")
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", f"{start:.2f}", "-i", str(path),
                        "-t", f"{end - start:.2f}", "-an", "-vf", vf,
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
                        str(tmp)], check=True)
        tmp.replace(out)
        print(f"  {path.name}: {start:.1f}~{end:.1f}초 사용")
    print("완료")


if __name__ == "__main__":
    main()
