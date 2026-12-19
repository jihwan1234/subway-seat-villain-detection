"""
Preprocess a real clip whose faces are mosaic-blurred (e.g. TV news) so MediaPipe can find the person.

MediaPipe's person detector relies on a realistic face; a mosaic, a plain sphere or a drawn cartoon face
all gave 0% detection in our tests. This script
  1. keeps only the first scene (stops at the first hard cut),
  2. blurs everyone outside the target box (so the skeleton is not mixed with neighbours),
  3. blends a real face crop, chosen to match the target's head direction, over the blurred head,
  4. crops to the target and writes a new clip.

The face crops come from our own AI-generated clips (scratch face library). Every processed clip must be
reported as PREPROCESSED in data/external/sources.csv, with the arguments used.

Example:
  python scripts/face_patch.py --video data/external_rejected/yt_normal_01.mov \
      --out data/external/normal/yt_normal_01a_facepatch.mp4 \
      --keep 1230,520,1720,1900 --head 1480,730,250 --face faces/hf_manspread_p02_120.jpg
"""
import argparse

import cv2
import numpy as np


def ints(s):
    return [int(v) for v in s.split(",")]


def first_scene(path, cut_thresh=25.0, max_frames=None, start_frame=0):
    """Frames from start_frame up to the next hard cut (read sequentially; seeking is unreliable on .mov)."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    for _ in range(start_frame):
        cap.read()
    frames, prev = [], None
    while True:
        ok, f = cap.read()
        if not ok or (max_frames and len(frames) >= max_frames):
            break
        g = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (160, 160)).astype(float)
        if prev is not None and np.abs(g - prev).mean() > cut_thresh:
            break
        prev = g
        frames.append(f)
    return frames, fps


def oval_mask(h, w, feather):
    """Tight oval around the head (the crop also holds background and shoulders, which we drop)."""
    m = np.zeros((h, w), np.float32)
    cv2.ellipse(m, (w // 2, int(h * 0.46)), (int(w * 0.34), int(h * 0.40)), 0, 0, 360, 1, -1)
    k = feather | 1
    return cv2.GaussianBlur(m, (k, k), 0)[..., None]


def process(frames, keep, head, face, flip=False, blur_sigma=45, headroom=0):
    H, W = frames[0].shape[:2]
    x0, y0, x1, y1 = keep
    keep_m = np.zeros((H, W), np.float32)
    cv2.rectangle(keep_m, (x0, y0), (x1, y1), 1, -1)
    keep_m = cv2.GaussianBlur(keep_m, (61, 61), 0)[..., None]

    if flip:
        face = cv2.flip(face, 1)
    hx, hy, hw = head
    fh = int(hw * face.shape[0] / face.shape[1])
    fp = cv2.resize(face, (hw, fh)).astype(float)
    fm = oval_mask(fh, hw, max(9, hw // 8))

    out = []
    for f in frames:
        bg = cv2.GaussianBlur(f, (0, 0), blur_sigma)
        g = (f * keep_m + bg * (1 - keep_m)).astype(np.uint8)
        if headroom:
            g = cv2.copyMakeBorder(g, headroom, 0, 0, 0, cv2.BORDER_CONSTANT, value=(150, 140, 150))
        ty, tx = hy + headroom - fh // 2, hx - hw // 2
        roi = g[ty:ty + fh, tx:tx + hw].astype(float)
        g[ty:ty + fh, tx:tx + hw] = (roi * (1 - fm) + fp * fm).astype(np.uint8)
        cy0 = max(0, min(y0 + headroom, ty) - 40)
        out.append(g[cy0:y1 + headroom, max(0, x0 - 60):min(W, x1 + 60)])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep", required=True, help="x0,y0,x1,y1 of the target person (pixels)")
    ap.add_argument("--head", required=True, help="cx,cy,width of the face to paste (pixels)")
    ap.add_argument("--face", required=True, help="face crop image")
    ap.add_argument("--flip", action="store_true", help="mirror the face (turn it the other way)")
    ap.add_argument("--headroom", type=int, default=0, help="pixels added above the frame if the head is cut off")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--start-frame", type=int, default=0, help="skip to this frame (e.g. the start of the 2nd scene)")
    a = ap.parse_args()

    frames, fps = first_scene(a.video, max_frames=a.max_frames, start_frame=a.start_frame)
    out = process(frames, ints(a.keep), ints(a.head), cv2.imread(a.face), a.flip, headroom=a.headroom)
    h, w = out[0].shape[:2]
    wr = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"avc1"), fps, (w, h))
    for f in out:
        wr.write(f)
    wr.release()
    print(f"{a.out}: {len(out)} frames ({len(out) / fps:.1f}s) {w}x{h}")


if __name__ == "__main__":
    main()
