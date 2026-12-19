"""p2: build 30-frame windows (stride 15), split train/val BY VIDEO, plus the test set.

Inputs : data/raw_keypoints/<class>/*.npz   (train + val)
         data/test_keypoints/<class>/*.npz  (test, never used for training or validation)
Outputs: data/dataset/X_{train,val,test}.npy  (N, 30, 99)  raw world coordinates
         data/dataset/y_{train,val,test}.npy
         data/dataset/meta_{train,val,test}.csv  (video, class, start_frame, source, group) per window

The split is by video GROUP (common.video_group): clips cut from the same scene
or showing the same person always land on the same side.
         data/dataset/labels.json, split.json

Features (velocity / normalization) are added in p3 so the dataset stays the baseline input.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (TRAIN_KP_DIR, TEST_KP_DIR, DATASET_DIR, SEED, SEQ_LENGTH, DISPLAY_KO,
                    load_raw_keypoints, make_windows, list_class_files, video_group, load_sources)

VAL_RATIO = 0.2


def split_video_paths(paths, rng):
    """Split one class's videos into train/val by GROUP (~VAL_RATIO of the groups to val)."""
    groups = {}
    for p in paths:
        groups.setdefault(video_group(p.stem), []).append(p)
    keys = sorted(groups)
    rng.shuffle(keys)
    if len(keys) < 2:
        raise ValueError("Each class needs at least two video groups for train/validation splitting.")
    n_val = min(max(1, round(len(keys) * VAL_RATIO)), len(keys) - 1)
    val = [p for k in keys[:n_val] for p in groups[k]]
    train = [p for k in keys[n_val:] for p in groups[k]]
    return train, val


def collect(paths_by_split, labels):
    sources = load_sources()
    out = {}
    for split, items in paths_by_split.items():
        X, y, meta = [], [], []
        for cls, path in items:
            motion, frame_ids = load_raw_keypoints(path)
            wins, starts = make_windows(motion, frame_ids)
            if len(wins) == 0:
                print(f"  Skipped (shorter than {SEQ_LENGTH} detected frames): {cls}/{path.name}")
                continue
            X.append(wins.reshape(len(wins), SEQ_LENGTH, 99))
            y += [labels[cls]] * len(wins)
            src = "self" if split == "test" else sources.get(path.stem + ".mp4", "unknown")
            meta += [(path.name, cls, int(s), src, video_group(path.stem)) for s in starts]
        out[split] = (np.concatenate(X).astype(np.float32) if X else np.zeros((0, SEQ_LENGTH, 99), np.float32),
                      np.asarray(y, np.int64), meta)
    return out


def main():
    rng = np.random.default_rng(SEED)
    train_files = list_class_files(TRAIN_KP_DIR)
    if not train_files:
        raise RuntimeError(f"No class folders with .npz in {TRAIN_KP_DIR}")
    order = list(DISPLAY_KO)   # normal, manspread, leg_extend, leg_shake, cross_legged
    classes = sorted(train_files, key=lambda c: (order.index(c) if c in order else len(order), c))
    labels = {cls: i for i, cls in enumerate(classes)}

    paths = {"train": [], "val": [], "test": []}
    split_info = {}
    for cls, files in train_files.items():
        tr, va = split_video_paths(files, rng)
        paths["train"] += [(cls, p) for p in tr]
        paths["val"] += [(cls, p) for p in va]
        split_info[cls] = {"train": [p.name for p in tr], "val": [p.name for p in va]}
    for cls, files in list_class_files(TEST_KP_DIR).items():
        if cls not in labels:
            print(f"  Warning: test class '{cls}' not in training classes, ignored")
            continue
        paths["test"] += [(cls, p) for p in files]
        split_info.setdefault(cls, {})["test"] = [p.name for p in files]

    data = collect(paths, labels)
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    for split, (X, y, meta) in data.items():
        np.save(DATASET_DIR / f"X_{split}.npy", X)
        np.save(DATASET_DIR / f"y_{split}.npy", y)
        with open(DATASET_DIR / f"meta_{split}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["video", "class", "start_frame", "source", "group"])
            w.writerows(meta)
    with open(DATASET_DIR / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)
    with open(DATASET_DIR / "split.json", "w", encoding="utf-8") as f:
        json.dump(split_info, f, indent=2, ensure_ascii=False)

    print(f"\nLabels: {labels}")
    print(f"{'class':14} " + " ".join(f"{s:>16}" for s in data))
    for cls, i in labels.items():
        cells = []
        for split, (X, y, meta) in data.items():
            n_vid = len({m[0] for m in meta if m[1] == cls})
            cells.append(f"{n_vid:3d} vid {int((y == i).sum()):5d} win")
        print(f"{cls:14} " + " ".join(f"{c:>16}" for c in cells))
    for split, (X, y, _) in data.items():
        print(f"X_{split}: {X.shape}")


if __name__ == "__main__":
    main()
