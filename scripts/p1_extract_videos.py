"""p1 (own videos): extract MediaPipe 3D world keypoints for every video.

Folder layout (videos are NOT uploaded to GitHub):
    data/external/<class>/*.mp4          ->  data/raw_keypoints/<class>/*.npz   (train + val: collected videos)
    data/raw_videos/test/<class>/*.mp4   ->  data/test_keypoints/<class>/*.npz  (test: self-filmed)

Output format is the same as the provided p1 (frame, landmark, x, y, z, visibility),
with y flipped (up = +). Each video is resampled to 30 fps so that a 30-frame
window is always 1 second, even for 60 fps phone videos.

Usage:
    python scripts/p1_extract_videos.py            # skip videos already extracted
    python scripts/p1_extract_videos.py --force    # re-extract everything
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (VIDEO_DIR, TRAIN_VIDEO_DIR, TEST_VIDEO_DIR, TRAIN_KP_DIR, TEST_KP_DIR, RESULTS_DIR,
                    TARGET_FPS, VIDEO_EXTS)

import mediapipe as mp


def new_pose():
    # same settings as the provided p1; a new model per video so tracking
    # state never leaks from one video into the next
    return mp.solutions.pose.Pose(
        static_image_mode=False, model_complexity=2, smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5, min_tracking_confidence=0.5)


ROTATIONS = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def rotation_of(cap):
    """Phone videos store 'rotate by N degrees' as metadata; OpenCV may ignore it.
    Turn auto-rotation off and return the rotation to apply ourselves (or None)."""
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    return ROTATIONS.get(int(cap.get(cv2.CAP_PROP_ORIENTATION_META) or 0))


def resampled_frames(cap, target_fps=TARGET_FPS):
    """Yield (new_frame_index, bgr_frame) at ~target_fps, upright."""
    rot = rotation_of(cap)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or target_fps
    step = src_fps / target_fps
    next_t, out_idx, src_idx = 0.0, 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if src_idx >= next_t - 1e-6:
            yield out_idx, (cv2.rotate(frame, rot) if rot is not None else frame)
            out_idx += 1
            next_t += step
        src_idx += 1


def extract(video_path, out_path):
    cap = cv2.VideoCapture(str(video_path))
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    rows, n_frames, n_detected = [], 0, 0
    with new_pose() as pose:
        for idx, frame in resampled_frames(cap):
            n_frames += 1
            res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if res.pose_world_landmarks:
                n_detected += 1
                for i, lm in enumerate(res.pose_world_landmarks.landmark):
                    rows.append((idx, i, lm.x, -lm.y, lm.z, lm.visibility))
    cap.release()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, data=np.asarray(rows, dtype=np.float64).reshape(-1, 6))
    return src_fps, n_frames, n_detected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    jobs = []
    for split, split_dir, out_root in [("train", TRAIN_VIDEO_DIR, TRAIN_KP_DIR),
                                       ("test", TEST_VIDEO_DIR, TEST_KP_DIR)]:
        if not split_dir.exists():
            continue
        for cls_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            for v in sorted(cls_dir.iterdir()):
                if v.suffix.lower() in VIDEO_EXTS:
                    jobs.append((split, cls_dir.name, v, out_root / cls_dir.name / f"{v.stem}.npz"))

    if not jobs:
        print(f"No videos found. Put them in {TRAIN_VIDEO_DIR}/<class>/ and {TEST_VIDEO_DIR}/<class>/")
        return

    RESULTS_DIR.mkdir(exist_ok=True)
    summary_path = RESULTS_DIR / "extraction_summary.csv"
    summary = {}
    if summary_path.exists():
        with open(summary_path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                summary[(r["split"], r["class"], r["video"])] = r

    for n, (split, cls, video, out) in enumerate(jobs, 1):
        key = (split, cls, video.name)
        if out.exists() and not args.force and key in summary:
            print(f"[{n}/{len(jobs)}] skip {split}/{cls}/{video.name}")
            continue
        print(f"[{n}/{len(jobs)}] {split}/{cls}/{video.name} ...", end=" ", flush=True)
        src_fps, n_frames, n_det = extract(video, out)
        rate = n_det / max(n_frames, 1)
        print(f"{n_frames} frames @30fps (src {src_fps:.0f}fps), detected {rate:.1%}")
        summary[key] = {"split": split, "class": cls, "video": video.name,
                        "src_fps": f"{src_fps:.1f}", "frames_30fps": n_frames,
                        "detected": n_det, "detect_rate": f"{rate:.3f}",
                        "seconds": f"{n_frames / 30:.1f}"}

    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        fields = ["split", "class", "video", "src_fps", "frames_30fps", "detected", "detect_rate", "seconds"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for k in sorted(summary):
            w.writerow(summary[k])
    print(f"\nSummary -> {summary_path}")


if __name__ == "__main__":
    main()
