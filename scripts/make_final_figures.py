"""Figures for the final report -> report/figs/ (uses results/ from p3_cv and check_labels).

Only AI-generated clips are shown as images (no news / celebrity / YouTube frames).
Usage: python scripts/make_final_figures.py
"""
import csv
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, RESULTS_DIR, TRAIN_VIDEO_DIR, SOURCES_CSV, DISPLAY_KO, display_name
import metrics  # noqa: F401  (Korean font)

OUT = ROOT / "report" / "figs"
OUT.mkdir(parents=True, exist_ok=True)
CLASSES = list(DISPLAY_KO)
SRC_KO = {"ai": "AI 생성(직접)", "youtube": "실제 영상(유튜브·뉴스)", "youtube_ai": "유튜브의 AI 영상"}

# 1. data composition
rows = [r for r in csv.DictReader(open(SOURCES_CSV, encoding="utf-8")) if r["video"]]
cnt = Counter((r["class"], r["source"]) for r in rows)
fig, ax = plt.subplots(figsize=(7, 3.6))
bottom = np.zeros(len(CLASSES))
for s, color in zip(SRC_KO, ["#7aa6d8", "#2f5d8a", "#c7a2d8"]):
    v = np.array([cnt[(c, s)] for c in CLASSES])
    ax.bar([display_name(c) for c in CLASSES], v, bottom=bottom, label=SRC_KO[s], color=color)
    bottom += v
for i, b in enumerate(bottom):
    ax.text(i, b + 0.1, f"{int(b)}", ha="center")
ax.set_ylabel("영상 수"); ax.set_title(f"학습·검증 데이터 구성 (총 {len(rows)}개 영상)")
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(OUT / "fig_data.png", dpi=160); plt.close(fig)

# 2. CV accuracy per experiment
cv = list(csv.DictReader(open(RESULTS_DIR / "cv_summary.csv", encoding="utf-8")))
order = ["E0_mlp", "E1_mlp_vel", "E2_mlp_vel_norm", "E3_cnn", "E4_mlp_canon",
         "E5_mlp_geo", "E6_cnn_geo", "E7_gru_geo", "E8_cnn_geo_hp"]
lab = {"E0_mlp": "E0 MLP\n(baseline)", "E1_mlp_vel": "E1\n+속도", "E2_mlp_vel_norm": "E2\n+정규화",
       "E3_cnn": "E3\nCNN", "E4_mlp_canon": "E4\n+몸 기준 회전", "E5_mlp_geo": "E5\n다리특징 MLP",
       "E6_cnn_geo": "E6\n다리특징 CNN", "E7_gru_geo": "E7\n다리특징 GRU", "E8_cnn_geo_hp": "E8\nE6+고역통과"}
d = {r["name"]: r for r in cv}
m = [float(d[n]["cv_acc_mean"]) for n in order]; s = [float(d[n]["cv_acc_std"]) for n in order]
v = [float(d[n]["video_acc"]) for n in order]
x = np.arange(len(order))
fig, ax = plt.subplots(figsize=(10, 4))
colors = ["#b0b0b0"] * 5 + ["#2f5d8a"] * 4
colors[6] = "#d9534f"
ax.bar(x - 0.18, m, 0.36, yerr=s, capsize=3, color=colors, label="1초 구간 정확도 (평균±표준편차)")
ax.bar(x + 0.18, v, 0.36, color=colors, alpha=0.45, label="영상 단위 정확도")
ax.axhline(0.2, ls="--", color="gray", lw=1); ax.text(8.6, 0.21, "무작위 0.2", fontsize=8, ha="right")
for i, (a, b) in enumerate(zip(m, v)):
    ax.text(i - 0.18, a + s[i] + 0.02, f"{a:.2f}", ha="center", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels([lab[n] for n in order], fontsize=8)
ax.set_ylim(0, 1); ax.set_ylabel("정확도"); ax.legend(fontsize=8, loc="upper left")
ax.set_title("5-fold 묶음 교차검증 (회색 = 원본 좌표 입력, 파랑 = 시점 무관 다리 특징, 빨강 = 최종)")
fig.tight_layout(); fig.savefig(OUT / "fig_cv.png", dpi=160); plt.close(fig)

# 3. confusion E0 vs E6 side by side
a = cv2.imread(str(RESULTS_DIR / "cv_E0_mlp_confusion.png")); b = cv2.imread(str(RESULTS_DIR / "cv_E6_cnn_geo_confusion.png"))
h = max(a.shape[0], b.shape[0])
pad = lambda im: cv2.copyMakeBorder(im, 0, h - im.shape[0], 0, 20, cv2.BORDER_CONSTANT, value=(255, 255, 255))
cv2.imwrite(str(OUT / "fig_confusion_E0_E6.png"), cv2.hconcat([pad(a), pad(b)]))

# 4. single-split curve of E0 (memorising the camera angle)
for n in ["E0_mlp", "E6_cnn_geo"]:
    p = RESULTS_DIR / n / "curve.png"
    if p.exists():
        cv2.imwrite(str(OUT / f"fig_curve_{n}.png"), cv2.imread(str(p)))

# 5. label check
p = RESULTS_DIR / "label_check.png"
if p.exists():
    cv2.imwrite(str(OUT / "fig_label_check.png"), cv2.imread(str(p)))

# 6. one skeleton example per class, AI-generated clips only.
#    Cropped to the person; left leg orange, right leg blue, joints as dots, so crossed legs (X shape) stay readable.
import mediapipe as mp
EX = {"normal": "hf_normal_p01", "manspread": "hf_manspread_p02", "leg_extend": "hf_leg_extend_p05_diag",
      "leg_shake": "hf_leg_shake_p07", "cross_legged": "hf_cross_legged_p03_diag"}
LEFT, RIGHT, BODY = (0, 120, 255), (255, 150, 0), (255, 255, 255)          # BGR: orange, blue, white
LEGS = [((23, 25), LEFT), ((25, 27), LEFT), ((27, 31), LEFT), ((24, 26), RIGHT), ((26, 28), RIGHT), ((28, 32), RIGHT),
        ((11, 12), BODY), ((11, 23), BODY), ((12, 24), BODY), ((23, 24), BODY)]
tiles = []
with mp.solutions.pose.Pose(static_image_mode=True, model_complexity=2) as pose:   # one still frame: full detection, no tracker warm-up
    for c in CLASSES:
        cap = cv2.VideoCapture(str(TRAIN_VIDEO_DIR / c / f"{EX[c]}.mp4"))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.set(cv2.CAP_PROP_POS_FRAMES, n // 2)
        ok, f = cap.read()
        if not ok:
            continue
        r = pose.process(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        H, W = f.shape[:2]
        if r.pose_landmarks:
            L = r.pose_landmarks.landmark; t = max(3, W // 160)
            P = {i: (int(L[i].x * W), int(L[i].y * H)) for i in range(33)}
            for (i, j), col in LEGS:
                cv2.line(f, P[i], P[j], (0, 0, 0), t + 3); cv2.line(f, P[i], P[j], col, t)
            for i in (11, 12, 23, 24, 25, 26, 27, 28):
                cv2.circle(f, P[i], t + 3, (0, 0, 0), -1); cv2.circle(f, P[i], t + 1, (255, 255, 255), -1)
            xs = [P[i][0] for i in (0, 11, 12, 23, 24, 25, 26, 27, 28, 31, 32)]
            ys = [P[i][1] for i in (0, 11, 12, 23, 24, 25, 26, 27, 28, 31, 32)]
            cx, cy = (min(xs) + max(xs)) // 2, (min(ys) + max(ys)) // 2
            half = int(max(max(xs) - min(xs), (max(ys) - min(ys)) * 0.8) * 0.65)
            y0, y1 = max(0, cy - int(half * 1.25)), min(H, cy + int(half * 1.25))
            x0, x1 = max(0, cx - half), min(W, cx + half)
            f = f[y0:y1, x0:x1]
        f = cv2.resize(f, (int(400 * f.shape[1] / f.shape[0]), 400))
        tiles.append((display_name(c), cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
fig, axes = plt.subplots(1, len(tiles), figsize=(3.0 * len(tiles), 3.5))
for ax, (t, im) in zip(axes, tiles):
    ax.imshow(im); ax.set_title(t, fontsize=13); ax.axis("off")
fig.suptitle("클래스별 예시 (AI 생성 학습 영상 · 주황 = 왼다리, 파랑 = 오른다리)", fontsize=12)
fig.tight_layout(); fig.savefig(OUT / "fig_classes.png", dpi=150); plt.close(fig)
print("->", OUT)
