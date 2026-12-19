"""Label check: does every video really match its class rule?

Per video (median over frames):
  knee_ratio    knee distance / shoulder width   (normal <= 1.0, manspread >= 1.3)
  ankle_height  ankle height above hip, in shoulder widths (cross_legged: high)
  knee_angle    knee angle in degrees (leg_extend: close to 180)
  leg_motion    leg up/down speed, shoulder widths per second (leg_shake: high)

Writes results/label_check.csv and results/label_check.png (dataset section of the report).

Usage: python scripts/check_labels.py
"""
import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (TRAIN_KP_DIR, TEST_KP_DIR, RESULTS_DIR, TARGET_FPS,
                    L_SHOULDER, R_SHOULDER, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE,
                    load_raw_keypoints, list_class_files, display_name)
from metrics import use_korean_font  # noqa: F401  (sets a Korean font for the plots)


def angle(a, b, c):
    v1, v2 = a - b, c - b
    cos = (v1 * v2).sum(-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def video_metrics(m):
    sw = np.linalg.norm(m[:, L_SHOULDER] - m[:, R_SHOULDER], axis=-1) + 1e-6
    knee = np.linalg.norm(m[:, L_KNEE] - m[:, R_KNEE], axis=-1)
    hip_y = (m[:, L_HIP, 1] + m[:, R_HIP, 1]) / 2
    ankle_y = (m[:, L_ANKLE, 1] + m[:, R_ANKLE, 1]) / 2
    kang = (angle(m[:, L_HIP], m[:, L_KNEE], m[:, L_ANKLE]) +
            angle(m[:, R_HIP], m[:, R_KNEE], m[:, R_ANKLE])) / 2
    legs_y = m[:, [L_KNEE, R_KNEE, L_ANKLE, R_ANKLE], 1] / sw[:, None]
    motion = np.abs(np.diff(legs_y, axis=0)).mean(axis=1) * TARGET_FPS if len(m) > 1 else np.zeros(1)
    return {
        "knee_ratio": float(np.median(knee / sw)),
        "ankle_height": float(np.median((ankle_y - hip_y) / sw)),
        "knee_angle": float(np.median(kang)),
        "leg_motion": float(np.median(motion)),
    }


METRICS = [
    ("knee_ratio", "무릎 간격 / 어깨너비", [1.0, 1.3]),
    ("ankle_height", "발목 높이 - 엉덩이 높이 (어깨너비 단위)", []),
    ("knee_angle", "무릎 각도 (도)", []),
    ("leg_motion", "다리 위아래 속도 (어깨너비/초)", []),
]


def main():
    rows = []
    for split, kp_dir in [("train", TRAIN_KP_DIR), ("test", TEST_KP_DIR)]:
        for cls, files in list_class_files(kp_dir).items():
            for f in files:
                m, _ = load_raw_keypoints(f)
                if len(m) < 2:
                    print(f"  (no detections) {split}/{cls}/{f.name}")
                    continue
                rows.append({"split": split, "class": cls, "video": f.name, "frames": len(m),
                             **video_metrics(m)})
    if not rows:
        print("No keypoint files found. Run p1_extract_videos.py first.")
        return

    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / "label_check.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in r.items()})

    classes = sorted({r["class"] for r in rows})
    fig, axes = plt.subplots(1, len(METRICS), figsize=(5 * len(METRICS), 4.5))
    for ax, (key, title, lines) in zip(axes, METRICS):
        for ci, cls in enumerate(classes):
            for split, marker, color in [("train", "o", "tab:blue"), ("test", "^", "tab:orange")]:
                vals = [r[key] for r in rows if r["class"] == cls and r["split"] == split]
                jitter = (np.random.default_rng(ci).random(len(vals)) - 0.5) * 0.25
                ax.scatter(ci + jitter, vals, marker=marker, color=color, alpha=0.8,
                           label=split if ci == 0 else None)
        for y in lines:
            ax.axhline(y, ls="--", color="gray", lw=1)
        ax.set_xticks(range(len(classes)))
        ax.set_xticklabels([display_name(c) for c in classes], rotation=30)
        ax.set_title(title, fontsize=10)
    axes[0].legend()
    fig.suptitle("영상별 라벨 검증 (점 하나 = 영상 하나, 중앙값)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "label_check.png", dpi=150)

    print(f"{'split':5} {'class':13} {'video':30} knee_r  ankle_h  knee_ang  motion")
    for r in rows:
        flag = ""
        if r["class"] == "normal" and r["knee_ratio"] > 1.0:
            flag = "  <-- normal but knee_ratio > 1.0"
        if r["class"] == "manspread" and r["knee_ratio"] < 1.3:
            flag = "  <-- manspread but knee_ratio < 1.3"
        print(f"{r['split']:5} {r['class']:13} {r['video'][:30]:30} {r['knee_ratio']:6.2f} "
              f"{r['ankle_height']:8.2f} {r['knee_angle']:9.1f} {r['leg_motion']:7.2f}{flag}")
    print(f"\n-> {RESULTS_DIR / 'label_check.csv'}\n-> {RESULTS_DIR / 'label_check.png'}")


if __name__ == "__main__":
    main()
