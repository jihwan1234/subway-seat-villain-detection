"""p5: demo video with predictions drawn on top of the input video.

    python scripts/p5_demo.py --name E3_cnn data/raw_videos/test/manspread/*.mp4 data/raw_videos/test/normal/*.mp4
    python scripts/p5_demo.py --name E3_cnn --intro some_video.mp4 --out results/demo.mp4

Shown on every frame (right panel):
  - predicted class + confidence, probability bar for every class
  - how long the current prediction has lasted
  - "빌런" flag when a non-normal class lasts >= --villain-sec seconds (default 10)
  - ground truth (taken from the parent folder name when it is a class name);
    the prediction turns red when it is wrong, so wrong moments are visible
Pass several videos to get one concatenated demo. --intro adds a 3 s class-name caption.
MediaPipe settings, 30 fps resampling and windows (30 frames, stride 15) match training.
"""
import argparse
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CKPT_DIR, RESULTS_DIR, SEQ_LENGTH, STRIDE, TARGET_FPS, NORMAL_CLASS,
                    load_checkpoint, predict_windows, display_name)
from p1_extract_videos import new_pose, resampled_frames

import mediapipe as mp

W, H, PANEL = 1280, 720, 400
VID_W = W - PANEL
FONT_PATHS = ["/System/Library/Fonts/AppleSDGothicNeo.ttc", "C:/Windows/Fonts/malgun.ttf",
              "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"]


def font(size):
    for p in FONT_PATHS:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


F_BIG, F_MID, F_SMALL = font(40), font(26), font(20)
GREEN, RED, GRAY, WHITE, YELLOW = (80, 200, 120), (235, 70, 70), (150, 150, 150), (240, 240, 240), (255, 200, 40)


def fit(frame):
    """letterbox the video frame into the left VID_W x H area."""
    h, w = frame.shape[:2]
    s = min(VID_W / w, H / h)
    resized = cv2.resize(frame, (int(w * s), int(h * s)))
    canvas = np.zeros((H, VID_W, 3), np.uint8)
    y0, x0 = (H - resized.shape[0]) // 2, (VID_W - resized.shape[1]) // 2
    canvas[y0:y0 + resized.shape[0], x0:x0 + resized.shape[1]] = resized
    return canvas


def draw_panel(names, probs, state, truth, video_name, t_sec, villain_sec):
    img = Image.new("RGB", (PANEL, H), (25, 25, 30))
    d = ImageDraw.Draw(img)
    d.text((20, 15), f"{video_name[:28]}  {t_sec:5.1f}s", font=F_SMALL, fill=GRAY)
    y = 55
    if truth is not None:
        d.text((20, y), f"정답: {display_name(truth)}", font=F_MID, fill=WHITE)
        y += 40
    if probs is None:
        d.text((20, y + 10), "분석 중...", font=F_BIG, fill=GRAY)
        return np.array(img)[:, :, ::-1]

    pred = names[int(probs.argmax())]
    color = WHITE if truth is None else (GREEN if pred == truth else RED)
    d.text((20, y), "예측", font=F_SMALL, fill=GRAY)
    d.text((20, y + 25), display_name(pred), font=F_BIG, fill=color)
    d.text((20, y + 75), f"신뢰도 {probs.max():.0%}", font=F_MID, fill=color)
    if truth is not None and pred != truth:
        d.text((230, y + 80), "오답", font=F_MID, fill=RED)
    y += 125
    for i, c in enumerate(names):
        p = float(probs[i])
        d.text((20, y), display_name(c), font=F_SMALL, fill=WHITE)
        d.rectangle([170, y + 4, 170 + 180, y + 22], outline=GRAY)
        d.rectangle([170, y + 4, 170 + int(180 * p), y + 22], fill=YELLOW if i == probs.argmax() else GRAY)
        d.text((356, y), f"{p:.0%}", font=F_SMALL, fill=WHITE)
        y += 32
    y += 15
    dur = state["run_frames"] / TARGET_FPS
    d.text((20, y), f"지속 시간 {dur:4.1f}s", font=F_MID, fill=WHITE)
    y += 40
    if pred != NORMAL_CLASS:
        ratio = min(dur / villain_sec, 1.0)
        d.rectangle([20, y, 380, y + 18], outline=GRAY)
        d.rectangle([20, y, 20 + int(360 * ratio), y + 18], fill=RED if ratio >= 1 else YELLOW)
        y += 30
        if dur >= villain_sec:
            d.rectangle([20, y, 380, y + 70], fill=RED)
            d.text((40, y + 12), f"빌런 ({villain_sec:.0f}초 이상)", font=F_BIG, fill=WHITE)
        else:
            d.text((20, y), f"{villain_sec:.0f}초 이어지면 빌런", font=F_SMALL, fill=GRAY)
    return np.array(img)[:, :, ::-1]


def intro_frames(names, seconds=3):
    img = Image.new("RGB", (W, H), (25, 25, 30))
    d = ImageDraw.Draw(img)
    d.text((80, 120), "지하철 좌석 빌런 탐지 - 클래스", font=F_BIG, fill=WHITE)
    for i, c in enumerate(names):
        d.text((120, 220 + i * 60), f"{i + 1}. {display_name(c)}", font=F_BIG, fill=YELLOW)
    frame = np.array(img)[:, :, ::-1].copy()
    return [frame] * int(seconds * TARGET_FPS)


def open_writer(path):
    for fourcc in ["avc1", "mp4v"]:
        w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), TARGET_FPS, (W, H))
        if w.isOpened():
            return w, fourcc
    raise RuntimeError("Could not open a video writer")


def run_video(path, model, cfg, names, writer, villain_sec, max_seconds):
    truth = path.parent.name if path.parent.name in names else None
    buf = deque(maxlen=SEQ_LENGTH)
    probs, since_pred = None, STRIDE
    state = {"label": None, "run_frames": 0}
    drawer, conn = mp.solutions.drawing_utils, mp.solutions.pose.POSE_CONNECTIONS
    cap = cv2.VideoCapture(str(path))
    log = []
    with new_pose() as pose:
        for idx, frame in resampled_frames(cap):
            if max_seconds and idx >= max_seconds * TARGET_FPS:
                break
            res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if res.pose_world_landmarks:
                buf.append([(lm.x, -lm.y, lm.z) for lm in res.pose_world_landmarks.landmark])
                since_pred += 1
                if len(buf) == SEQ_LENGTH and since_pred >= STRIDE:
                    probs = predict_windows(model, cfg, np.asarray([buf], np.float32))[0]
                    since_pred = 0
                    log.append((idx / TARGET_FPS, names[int(probs.argmax())], float(probs.max())))
            if res.pose_landmarks:
                drawer.draw_landmarks(frame, res.pose_landmarks, conn)
            label = names[int(probs.argmax())] if probs is not None else None
            if label is not None and label == state["label"]:
                state["run_frames"] += 1
            else:
                state = {"label": label, "run_frames": 1}
            panel = draw_panel(names, probs, state, truth, path.name, idx / TARGET_FPS, villain_sec)
            writer.write(np.hstack([fit(frame), panel]))
    cap.release()
    return truth, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--name", required=True, help="experiment name (checkpoints/<name>.pth)")
    ap.add_argument("--out", default=str(RESULTS_DIR / "demo.mp4"))
    ap.add_argument("--villain-sec", type=float, default=10.0)
    ap.add_argument("--max-seconds", type=float, default=0, help="cut each video (0 = full)")
    ap.add_argument("--intro", action="store_true", help="3 s class-name caption at the start")
    args = ap.parse_args()

    model, cfg, labels = load_checkpoint(CKPT_DIR / f"{args.name}.pth")
    names = [c for c, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer, fourcc = open_writer(out)
    if args.intro:
        for f in intro_frames(names):
            writer.write(f)
    for v in args.videos:
        truth, log = run_video(Path(v), model, cfg, names, writer, args.villain_sec, args.max_seconds)
        wrong = sum(1 for _, p, _ in log if truth is not None and p != truth)
        print(f"{Path(v).name}: truth={truth} predictions={len(log)} wrong={wrong}")
    writer.release()
    print(f"-> {out} ({fourcc})")


if __name__ == "__main__":
    main()
