# 유튜브 링크 목록으로 직캠 영상을 한 번에 받는 스크립트 (yt-dlp 사용)
# 실행: python scripts\download_videos.py
#
# 1) data\video_list.csv 에 song, member, url 을 한 줄씩 적는다
# 2) 실행하면 data\raw_videos\{song}_{member}.mp4 로 저장된다
#
# 테스트 영상(커버댄스): python scripts\download_videos.py --test
#   data\test_video_list.csv (song, dancer, url, start, end) → data\raw_videos_test\{song}_{dancer}.mp4
# 3) 이미 같은 이름의 파일이 있으면 건너뛴다 (중간에 끊겨도 다시 실행하면 이어서 받음)
#
# 처음에는 수업 코드의 pytubefix를 썼지만, 유튜브가 봇으로 판단해서 전부 실패함
# → 더 자주 업데이트되는 yt-dlp로 교체. yt-dlp는 유튜브 다운로드에 Deno(자바스크립트 실행기)가 필요함

import os
import sys
import csv
from urllib.parse import urlparse, parse_qs
import yt_dlp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEST = "--test" in sys.argv
LIST_PATH = os.path.join(ROOT, "data", "test_video_list.csv" if TEST else "video_list.csv")
OUT_DIR = os.path.join(ROOT, "data", "raw_videos_test" if TEST else "raw_videos")
WHO = "dancer" if TEST else "member"          # 파일 이름 뒤쪽에 붙일 열
os.makedirs(OUT_DIR, exist_ok=True)

# 받을 영상 형식
# - bv* : 소리 없는 영상 (분류에는 소리가 필요 없음)
# - vcodec^=avc1 : H.264 코덱 우선 (AV1은 Windows의 OpenCV가 못 읽을 수 있음)
# - height<=1080 : 1080p까지만
# - "/" 뒤는 앞 조건이 없을 때 쓰는 대안
FORMAT = "bv*[vcodec^=avc1][height<=1080][ext=mp4]/bv*[height<=1080][ext=mp4]/b[ext=mp4]"


def clean_url(url):
    """
    재생목록(&list=...)이나 시작 시간(&t=...)이 붙은 링크에서 영상 ID만 남긴다.
    예: https://www.youtube.com/watch?v=abc&list=RD...  ->  https://www.youtube.com/watch?v=abc
    """
    q = parse_qs(urlparse(url.strip()).query)
    if "v" in q:
        return f"https://www.youtube.com/watch?v={q['v'][0]}"
    return url.strip()


def main():
    with open(LIST_PATH, encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["url"].strip()]

    print(f"목록 {len(rows)}개")
    failed = []
    for r in rows:
        name = f"{r['song'].strip()}_{r[WHO].strip()}"
        out_path = os.path.join(OUT_DIR, f"{name}.mp4")
        if os.path.exists(out_path):
            print(f"  건너뜀 (이미 있음): {name}")
            continue

        opts = {
            "format": FORMAT,
            "outtmpl": out_path,
            "noplaylist": True,
            "quiet": True,
            "no_warnings": False,
        }
        try:
            print(f"  받는 중: {name}")
            with yt_dlp.YoutubeDL(opts) as ydl:
                ydl.download([clean_url(r["url"])])
        except Exception as e:
            print(f"  실패: {name} → {e}")
            failed.append(name)

    print(f"\n완료. 실패 {len(failed)}개: {failed}")


if __name__ == "__main__":
    main()
