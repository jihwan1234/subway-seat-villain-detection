"""p4: evaluate trained experiments on the TEST set (or val).

    python scripts/p4_evaluate.py --name E0_mlp            # one experiment
    python scripts/p4_evaluate.py --all                    # every checkpoints/E*.pth -> comparison table

Per experiment (results/<name>/):
    test_confusion.png      window-level confusion matrix (counts + row %)
    test_windows.csv        every window: video, time, true, pred, confidence, correct
    test_wrong.csv          only the wrong windows -> re-watch these clips for failure analysis
    test_videos.csv         video-level prediction (average of window probabilities, like p4_predict)
Summary: results/test_summary.csv
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (DATASET_DIR, CKPT_DIR, RESULTS_DIR, SEQ_LENGTH, TARGET_FPS,
                    load_checkpoint, predict_windows)
from metrics import confusion, per_class_recall, plot_confusion


def load_split(split):
    X = np.load(DATASET_DIR / f"X_{split}.npy")
    y = np.load(DATASET_DIR / f"y_{split}.npy")
    with open(DATASET_DIR / f"meta_{split}.csv", encoding="utf-8") as f:
        meta = list(csv.DictReader(f))
    return X.reshape(len(X), SEQ_LENGTH, 33, 3), y, meta


def evaluate(name, split, X, y, meta):
    model, cfg, labels = load_checkpoint(CKPT_DIR / f"{name}.pth")
    names = [c for c, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    # y uses the ids of the current labels.json; map them to the checkpoint's ids by class name
    with open(DATASET_DIR / "labels.json", encoding="utf-8") as f:
        ds_names = {i: c for c, i in json.load(f).items()}
    y = np.asarray([labels[ds_names[int(t)]] for t in y], np.int64)
    probs = predict_windows(model, cfg, X)
    pred = probs.argmax(1)
    out = RESULTS_DIR / name
    out.mkdir(parents=True, exist_ok=True)

    cm = confusion(y, pred, len(names))
    plot_confusion(cm, names, out / f"{split}_confusion.png", f"{name} - {split} (window)")

    win_rows = []
    for m, t, p, pr in zip(meta, y, pred, probs):
        s = int(m["start_frame"]) / TARGET_FPS
        win_rows.append({"video": m["video"], "start_sec": f"{s:.1f}", "end_sec": f"{s + SEQ_LENGTH / TARGET_FPS:.1f}",
                         "true": names[t], "pred": names[p], "confidence": f"{pr[p]:.3f}",
                         "correct": int(t == p)})
    fields = list(win_rows[0])
    for fname, rows in [(f"{split}_windows.csv", win_rows),
                        (f"{split}_wrong.csv", [r for r in win_rows if not r["correct"]])]:
        with open(out / fname, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)

    # video level: average window probabilities (same as provided p4_predict)
    vids = {}
    for m, t, pr in zip(meta, y, probs):
        vids.setdefault(m["video"], {"true": t, "probs": []})["probs"].append(pr)
    vid_rows, vid_correct = [], 0
    for v, d in vids.items():
        avg = np.mean(d["probs"], 0)
        p = int(avg.argmax())
        vid_correct += int(p == d["true"])
        vid_rows.append({"video": v, "true": names[d["true"]], "pred": names[p],
                         "confidence": f"{avg[p]:.3f}", "windows": len(d["probs"]),
                         "window_acc": f"{np.mean(np.argmax(d['probs'], 1) == d['true']):.3f}"})
    with open(out / f"{split}_videos.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(vid_rows[0]))
        w.writeheader()
        w.writerows(vid_rows)

    acc = float((pred == y).mean())
    recall = per_class_recall(cm)
    off = cm.copy()
    np.fill_diagonal(off, 0)
    i, j = np.unravel_index(off.argmax(), off.shape)
    print(f"\n[{name}] {split}: window acc {acc:.3f} ({(pred == y).sum()}/{len(y)}), "
          f"video acc {vid_correct}/{len(vids)}")
    for c, r in zip(names, recall):
        print(f"  recall {c:14} {r:.3f}")
    if off.max() > 0:
        print(f"  most confused: true {names[i]} -> pred {names[j]} ({off[i, j]} windows)")
    return {"name": name, "model": cfg["model"], "velocity": cfg["velocity"], "normalize": cfg["normalize"],
            f"{split}_window_acc": f"{acc:.3f}", f"{split}_video_acc": f"{vid_correct}/{len(vids)}",
            **{f"recall_{c}": f"{r:.3f}" for c, r in zip(names, recall)},
            "most_confused": f"{names[i]}->{names[j]} ({off[i, j]})" if off.max() > 0 else ""}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", nargs="*", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--split", default="test", choices=["test", "val"])
    args = ap.parse_args()
    names = sorted(p.stem for p in CKPT_DIR.glob("E*.pth")) if args.all else args.name
    names = [n for n in names if (CKPT_DIR / f"{n}.pth").exists()]
    if not names:
        print("No checkpoints. Train with p3_train.py first, then pass --name or --all.")
        return
    X, y, meta = load_split(args.split)
    if len(y) == 0:
        print(f"No {args.split} windows. Put test keypoints in data/test_keypoints/<class>/ and re-run p2.")
        return
    rows = [evaluate(n, args.split, X, y, meta) for n in names]
    path = RESULTS_DIR / f"{args.split}_summary.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    print(f"\n-> {path}")


if __name__ == "__main__":
    main()
