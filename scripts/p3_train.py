"""p3: train one experiment. Each experiment changes ONE thing.

Examples
    python scripts/p3_train.py --name E0_mlp                       # baseline MLP (provided architecture)
    python scripts/p3_train.py --name E1_mlp_vel --velocity        # + frame-to-frame velocity
    python scripts/p3_train.py --name E2_mlp_vel_norm --velocity --normalize
    python scripts/p3_train.py --name E3_cnn --model cnn --velocity --normalize

Outputs
    checkpoints/<name>.pth                 model + config + labels
    results/<name>/history.csv, curve.png, val_confusion.png
    results/experiments.csv                one row per experiment (val accuracy, per-class recall)
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (DATASET_DIR, CKPT_DIR, RESULTS_DIR, SEQ_LENGTH, SEED,
                    build_features, build_model)
from metrics import confusion, per_class_recall, plot_confusion, plot_curves


def load_split(split):
    X = np.load(DATASET_DIR / f"X_{split}.npy")
    y = np.load(DATASET_DIR / f"y_{split}.npy")
    return X.reshape(len(X), SEQ_LENGTH, 33, 3), y


def run_epoch(model, loader, criterion, device, optimizer=None):
    train = optimizer is not None
    model.train(train)
    total, correct, loss_sum, preds = 0, 0, 0.0, []
    with torch.set_grad_enabled(train):
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            logits = model(X)
            loss = criterion(logits, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * len(y)
            p = logits.argmax(1)
            correct += (p == y).sum().item()
            total += len(y)
            preds.append(p.cpu().numpy())
    return loss_sum / total, correct / total, np.concatenate(preds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="experiment name, e.g. E0_mlp")
    ap.add_argument("--model", default="mlp", choices=["mlp", "cnn", "gru"])
    ap.add_argument("--velocity", action="store_true", help="append frame-to-frame velocity")
    ap.add_argument("--normalize", action="store_true", help="scale by shoulder width")
    ap.add_argument("--canonical", action="store_true", help="rotate so the hips face the same way (camera yaw)")
    ap.add_argument("--geo", action="store_true", help="12 view-invariant leg features instead of coordinates")
    ap.add_argument("--highpass", action="store_true", help="(with --geo) add high-passed knee/ankle heights")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--note", default="", help="why this experiment (diagnosis)")
    args = ap.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cpu")

    with open(DATASET_DIR / "labels.json", encoding="utf-8") as f:
        labels = json.load(f)
    class_names = [c for c, _ in sorted(labels.items(), key=lambda kv: kv[1])]

    Xtr, ytr = load_split("train")
    Xva, yva = load_split("val")
    Ftr = build_features(Xtr, args.normalize, args.velocity, args.canonical, args.geo, args.highpass)
    Fva = build_features(Xva, args.normalize, args.velocity, args.canonical, args.geo, args.highpass)

    cfg = {"name": args.name, "model": args.model, "velocity": args.velocity,
           "normalize": args.normalize, "canonical": args.canonical, "geo": args.geo, "highpass": args.highpass, "seq_len": SEQ_LENGTH, "n_feat": Ftr.shape[2],
           "num_classes": len(labels), "epochs": args.epochs, "batch": args.batch, "lr": args.lr}
    model = build_model(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{args.name}: model={args.model} input=(N,{SEQ_LENGTH},{Ftr.shape[2]}) params={n_params:,}")
    print(f"train windows {len(ytr)}, val windows {len(yva)}, classes {class_names}")

    g = torch.Generator().manual_seed(SEED)
    tr_loader = DataLoader(TensorDataset(torch.from_numpy(Ftr), torch.from_numpy(ytr)),
                           batch_size=args.batch, shuffle=True, generator=g)
    va_loader = DataLoader(TensorDataset(torch.from_numpy(Fva), torch.from_numpy(yva)),
                           batch_size=args.batch)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    out_dir = RESULTS_DIR / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(exist_ok=True)
    history, best = [], None
    for ep in range(1, args.epochs + 1):
        tl, ta, _ = run_epoch(model, tr_loader, criterion, device, optimizer)
        vl, va, vpred = run_epoch(model, va_loader, criterion, device)
        history.append({"epoch": ep, "train_loss": tl, "train_acc": ta, "val_loss": vl, "val_acc": va})
        # best = highest val accuracy, ties broken by lower val loss
        if best is None or (va, -vl) > (best["val_acc"], -best["val_loss"]):
            best = {"epoch": ep, "val_acc": va, "val_loss": vl, "pred": vpred}
            torch.save({"state_dict": model.state_dict(), "config": cfg, "labels": labels},
                       CKPT_DIR / f"{args.name}.pth")
        if ep == 1 or ep % 10 == 0 or ep == args.epochs:
            print(f"ep {ep:3d} | train loss {tl:.4f} acc {ta:.3f} | val loss {vl:.4f} acc {va:.3f}")

    with open(out_dir / "history.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0]))
        w.writeheader()
        w.writerows(history)
    plot_curves(history, out_dir / "curve.png", f"{args.name} (best epoch {best['epoch']})")
    cm = confusion(yva, best["pred"], len(class_names))
    plot_confusion(cm, class_names, out_dir / "val_confusion.png", f"{args.name} - validation")
    recall = per_class_recall(cm)

    row = {"name": args.name, "model": args.model, "velocity": args.velocity,
           "normalize": args.normalize, "canonical": args.canonical, "geo": args.geo, "highpass": args.highpass, "input": f"(N,{SEQ_LENGTH},{Ftr.shape[2]})",
           "params": n_params, "best_epoch": best["epoch"],
           "val_acc": f"{best['val_acc']:.3f}", "val_loss": f"{best['val_loss']:.4f}",
           **{f"recall_{c}": f"{r:.3f}" for c, r in zip(class_names, recall)},
           "note": args.note}
    log = RESULTS_DIR / "experiments.csv"
    rows = []
    if log.exists():
        with open(log, encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["name"] != args.name]
    rows.append(row)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(log, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    print(f"\nBest val acc {best['val_acc']:.3f} at epoch {best['epoch']}")
    for c, r in zip(class_names, recall):
        print(f"  recall {c:14} {r:.3f}")
    print(f"-> {CKPT_DIR / (args.name + '.pth')}\n-> {out_dir}\n-> {log}")


if __name__ == "__main__":
    main()
