"""p3_cv: grouped K-fold cross-validation of every experiment setting.

Why: with ~6 videos per class, a single train/val split leaves ONE validation
video per class, so the validation accuracy depends on which clip happened to
be picked. Here every video group is used for validation exactly once.

- Folds are built per class from video GROUPS (common.video_group), so clips of
  the same person/scene never sit on both sides.
- Each fold trains a fresh model for a FIXED number of epochs (no best-epoch
  picking on the validation fold, which would make the score optimistic).
- Reported: mean +- std of window accuracy over folds, pooled confusion matrix,
  per-class recall, and accuracy split by source (ai / youtube / youtube_ai).

Usage: python scripts/p3_cv.py            (all settings)
       python scripts/p3_cv.py --only E5_mlp_geo E6_cnn_geo
Outputs: results/cv_summary.csv, results/cv_<name>_confusion.png, results/cv_<name>_videos.csv
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (TRAIN_KP_DIR, RESULTS_DIR, SEED, DISPLAY_KO, load_raw_keypoints, make_windows,
                    list_class_files, video_group, load_sources, build_features, build_model)
from metrics import confusion, per_class_recall, plot_confusion

K = 5
SETTINGS = {   # name: (model, velocity, normalize, canonical, geo[, highpass])
    "E0_mlp":          ("mlp", False, False, False, False),
    "E1_mlp_vel":      ("mlp", True, False, False, False),
    "E2_mlp_vel_norm": ("mlp", True, True, False, False),
    "E3_cnn":          ("cnn", True, True, False, False),
    "E4_mlp_canon":    ("mlp", True, True, True, False),
    "E5_mlp_geo":      ("mlp", True, False, False, True),
    "E6_cnn_geo":      ("cnn", True, False, False, True),
    "E7_gru_geo":      ("gru", True, False, False, True),
    "E8_cnn_geo_hp":   ("cnn", True, False, False, True, True),
    "E9_mlp_geo_hp":   ("mlp", True, False, False, True, True),
}


def load_all():
    order = list(DISPLAY_KO)
    files = list_class_files(TRAIN_KP_DIR)
    classes = sorted(files, key=lambda c: order.index(c) if c in order else len(order))
    labels = {c: i for i, c in enumerate(classes)}
    sources = load_sources()
    X, y, vid, grp, src = [], [], [], [], []
    for c in classes:
        for p in files[c]:
            m, f = load_raw_keypoints(p)
            w, _ = make_windows(m, f)
            if len(w) == 0:
                continue
            X.append(w); y += [labels[c]] * len(w); vid += [p.stem] * len(w)
            grp += [f"{c}/{video_group(p.stem)}"] * len(w)
            src += [sources.get(p.stem + ".mp4", "unknown")] * len(w)
    return np.concatenate(X), np.array(y), np.array(vid), np.array(grp), np.array(src), classes


def make_folds(y, grp, rng):
    """Assign each group to one of K folds, round-robin within each class."""
    fold_of = {}
    for c in np.unique(y):
        gs = sorted(set(grp[y == c]))
        rng.shuffle(gs)
        for i, g in enumerate(gs):
            fold_of[g] = i % K
    return np.array([fold_of[g] for g in grp])


def train_eval(setting, Xtr, ytr, Xva, n_cls, epochs=30):
    model_name, vel, norm, canon, geo = setting[:5]
    hp = len(setting) > 5 and setting[5]
    Ftr = build_features(Xtr, norm, vel, canon, geo, hp)
    Fva = build_features(Xva, norm, vel, canon, geo, hp)
    torch.manual_seed(SEED)
    cfg = {"model": model_name, "seq_len": Ftr.shape[1], "n_feat": Ftr.shape[2], "num_classes": n_cls}
    model = build_model(cfg)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss()
    g = torch.Generator().manual_seed(SEED)
    dl = DataLoader(TensorDataset(torch.from_numpy(Ftr), torch.from_numpy(ytr)), batch_size=16,
                    shuffle=True, generator=g)
    for _ in range(epochs):
        model.train()
        for xb, yb in dl:
            opt.zero_grad()
            crit(model(xb), yb).backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        prob = torch.softmax(model(torch.from_numpy(Fva)), 1).numpy()
    return prob


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--epochs", type=int, default=30)
    args = ap.parse_args()
    X, y, vid, grp, src, classes = load_all()
    folds = make_folds(y, grp, np.random.default_rng(SEED))
    print(f"{len(y)} windows, {len(set(vid))} videos, {len(set(grp))} groups, {K} folds")
    names = args.only or list(SETTINGS)
    rows = []
    for name in names:
        prob = np.zeros((len(y), len(classes)), np.float32)
        accs = []
        for k in range(K):
            tr, va = folds != k, folds == k
            prob[va] = train_eval(SETTINGS[name], X[tr], y[tr], X[va], len(classes), args.epochs)
            accs.append((prob[va].argmax(1) == y[va]).mean())
        pred = prob.argmax(1)
        cm = confusion(y, pred, len(classes))
        rec = per_class_recall(cm)
        plot_confusion(cm, classes, RESULTS_DIR / f"cv_{name}_confusion.png", f"{name} - {K}-fold CV")
        # video-level: average window probabilities per video
        with open(RESULTS_DIR / f"cv_{name}_videos.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["video", "true", "pred", "window_acc", "source"])
            vid_ok = 0
            for v in sorted(set(vid)):
                m = vid == v
                vp = prob[m].mean(0).argmax()
                vid_ok += vp == y[m][0]
                w.writerow([v, classes[y[m][0]], classes[vp], f"{(pred[m] == y[m]).mean():.2f}", src[m][0]])
        by_src = {s: (pred[src == s] == y[src == s]).mean() for s in sorted(set(src))}
        row = {"name": name, "cv_acc_mean": f"{np.mean(accs):.3f}", "cv_acc_std": f"{np.std(accs):.3f}",
               "window_acc": f"{(pred == y).mean():.3f}", "video_acc": f"{vid_ok / len(set(vid)):.3f}",
               **{f"recall_{c}": f"{r:.3f}" for c, r in zip(classes, rec)},
               **{f"acc_{s}": f"{a:.3f}" for s, a in by_src.items()}}
        rows.append(row)
        print(f"{name:16} acc {np.mean(accs):.3f} +- {np.std(accs):.3f}  video {row['video_acc']}  "
              + " ".join(f"{c[:6]} {r:.2f}" for c, r in zip(classes, rec)))
    path = RESULTS_DIR / "cv_summary.csv"
    old = []
    if path.exists():
        with open(path, encoding="utf-8") as f:
            old = [r for r in csv.DictReader(f) if r["name"] not in names]
    allrows = old + rows
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in allrows for k in r)))
        w.writeheader()
        w.writerows(allrows)
    print(f"-> {path}")


if __name__ == "__main__":
    main()
