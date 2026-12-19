"""Shared code: paths, class names, keypoint loading, windowing, features, models.

All scripts import from here so that training, evaluation and the demo use
exactly the same preprocessing.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
VIDEO_DIR = DATA_DIR / "raw_videos"          # raw_videos/test/<class>/*.mp4 = self-filmed test videos (not uploaded)
# Plan change 12/15: train/val come from the COLLECTED videos (AI + YouTube/news),
# the self-filmed videos are used only as the test set.
TRAIN_VIDEO_DIR = DATA_DIR / "external"      # external/<class>/*.mp4 + external/sources.csv (not uploaded)
TEST_VIDEO_DIR = VIDEO_DIR / "test"
SOURCES_CSV = TRAIN_VIDEO_DIR / "sources.csv"
TRAIN_KP_DIR = DATA_DIR / "raw_keypoints"    # raw_keypoints/<class>/*.npz
TEST_KP_DIR = DATA_DIR / "test_keypoints"    # test_keypoints/<class>/*.npz
DATASET_DIR = DATA_DIR / "dataset"
CKPT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"

TARGET_FPS = 30      # every video is resampled to 30 fps before extraction
SEQ_LENGTH = 30      # 30 frames = 1 second window
STRIDE = 15          # 0.5 second hop
SEED = 42

# MediaPipe BlazePose landmark ids
L_SHOULDER, R_SHOULDER = 11, 12
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28

# folder name -> display name (Korean for report, English fallback)
DISPLAY_KO = {
    "normal": "정상",
    "manspread": "쩍벌",
    "leg_extend": "다리 뻗기",
    "leg_shake": "다리 떨기",
    "cross_legged": "좌석 위 양반다리",
}
NORMAL_CLASS = "normal"
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".avi"}


def display_name(cls):
    return DISPLAY_KO.get(cls, cls)


# Clips that show the SAME person (or the same scene) must stay in the same
# train/val split, otherwise validation measures memorising a person.
SAME_PERSON = {
    "yt_cross_legged_08": "yt_cross_legged_01",   # same physio, two different Shorts
}
_SUFFIXES = ("_facepatch", "_blur", "_side", "_diag")


def video_group(stem):
    """File stem -> group id used for the video-level split.

    yt_normal_01a_facepatch / yt_normal_01b_facepatch -> yt_normal_01 (same scene)
    hf_manspread_p02 / hf_manspread_p02b              -> hf_manspread_p02 (same person)
    """
    s = stem
    changed = True
    while changed:
        changed = False
        for suf in _SUFFIXES:
            if s.endswith(suf):
                s, changed = s[: -len(suf)], True
    import re
    s = re.sub(r"(\d)[a-z]$", r"\1", s)
    return SAME_PERSON.get(s, s)


def load_sources():
    """{video file name: source} from external/sources.csv ('ai', 'youtube', 'youtube_ai', ...)."""
    import csv
    if not SOURCES_CSV.exists():
        return {}
    with open(SOURCES_CSV, encoding="utf-8") as f:
        return {r["video"]: r["source"] for r in csv.DictReader(f) if r.get("video")}


# ---------------------------------------------------------------------------
# Keypoint loading
# ---------------------------------------------------------------------------
def load_raw_keypoints(npz_path):
    """Load a p1 npz file -> (motion (T,33,3) float32, frame_ids (T,) int).

    Rows are (frame, landmark, x, y, z, visibility). Frames where no person was
    detected are simply absent, so frame_ids may have gaps.
    """
    data = np.load(npz_path, allow_pickle=True)["data"].astype(np.float64)
    if len(data) == 0:
        return np.zeros((0, 33, 3), np.float32), np.zeros(0, int)
    frames = data[:, 0].astype(int)
    lms = data[:, 1].astype(int)
    frame_ids = np.unique(frames)
    index = {f: i for i, f in enumerate(frame_ids)}
    motion = np.full((len(frame_ids), 33, 3), np.nan, np.float32)
    for row, f, lm in zip(data, frames, lms):
        motion[index[f], lm] = row[2:5]
    keep = np.isfinite(motion).all(axis=(1, 2))
    return motion[keep], frame_ids[keep]


def make_windows(motion, frame_ids=None):
    """(T,33,3) -> windows (N,30,33,3) and start frame id of each window."""
    if frame_ids is None:
        frame_ids = np.arange(len(motion))
    starts = list(range(0, len(motion) - SEQ_LENGTH + 1, STRIDE))
    if not starts:
        return np.zeros((0, SEQ_LENGTH, 33, 3), np.float32), np.zeros(0, int)
    wins = np.stack([motion[s:s + SEQ_LENGTH] for s in starts]).astype(np.float32)
    return wins, np.asarray([frame_ids[s] for s in starts])


def list_class_files(kp_dir):
    """{class_name: [npz paths]} for every sub-folder of kp_dir."""
    out = {}
    if not Path(kp_dir).exists():
        return out
    for d in sorted(p for p in Path(kp_dir).iterdir() if p.is_dir()):
        files = sorted(d.glob("*.npz"))
        if files:
            out[d.name] = files
    return out


# ---------------------------------------------------------------------------
# Features (experiment options)
# ---------------------------------------------------------------------------
def shoulder_width(win):
    """win (...,T,33,3) -> median shoulder distance over the window (...,)."""
    d = np.linalg.norm(win[..., L_SHOULDER, :] - win[..., R_SHOULDER, :], axis=-1)
    return np.median(d, axis=-1)


def canonicalize(x):
    """Rotate every window about the vertical (y) axis so the hip line points along +x.

    MediaPipe world coordinates keep the CAMERA's yaw: the same pose filmed from
    the front, the side or 45 degrees gives very different x/z numbers. After this
    rotation the coordinates describe the body, not the camera.
    x (N,T,33,3) with y up.
    """
    v = np.median(x[:, :, R_HIP] - x[:, :, L_HIP], axis=1)        # (N,3)
    th = np.arctan2(v[:, 2], v[:, 0])                              # yaw of the hip line
    c, s = np.cos(th)[:, None, None], np.sin(th)[:, None, None]
    out = x.copy()
    out[..., 0] = x[..., 0] * c + x[..., 2] * s
    out[..., 2] = -x[..., 0] * s + x[..., 2] * c
    return out


def _angle(a, b, c):
    v1, v2 = a - b, c - b
    cos = (v1 * v2).sum(-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-9)
    return np.arccos(np.clip(cos, -1, 1)) / np.pi                  # 0..1


GEO_NAMES = ["knee_gap", "ankle_gap", "knee_ang_L", "knee_ang_R", "hip_ang_L", "hip_ang_R",
             "ankle_h_L", "ankle_h_R", "knee_h_L", "knee_h_R", "ankle_reach_L", "ankle_reach_R"]


def geometric_features(x):
    """View-invariant leg features per frame, x (N,T,33,3) -> (N,T,12).

    Distances are divided by shoulder width, heights are y relative to the hip
    centre, reach = horizontal ankle distance from the hip centre / thigh length.
    These are the same quantities used to define the classes (knee gap, knee
    angle, ankle height, how far the feet go forward).
    """
    sw = np.linalg.norm(x[..., L_SHOULDER, :] - x[..., R_SHOULDER, :], axis=-1)[..., None] + 1e-6
    hip = (x[..., L_HIP, :] + x[..., R_HIP, :]) / 2
    thigh = (np.linalg.norm(x[..., L_HIP, :] - x[..., L_KNEE, :], axis=-1) +
             np.linalg.norm(x[..., R_HIP, :] - x[..., R_KNEE, :], axis=-1))[..., None] / 2 + 1e-6
    f = [np.linalg.norm(x[..., L_KNEE, :] - x[..., R_KNEE, :], axis=-1)[..., None] / sw,
         np.linalg.norm(x[..., L_ANKLE, :] - x[..., R_ANKLE, :], axis=-1)[..., None] / sw,
         _angle(x[..., L_HIP, :], x[..., L_KNEE, :], x[..., L_ANKLE, :])[..., None],
         _angle(x[..., R_HIP, :], x[..., R_KNEE, :], x[..., R_ANKLE, :])[..., None],
         _angle(x[..., L_SHOULDER, :], x[..., L_HIP, :], x[..., L_KNEE, :])[..., None],
         _angle(x[..., R_SHOULDER, :], x[..., R_HIP, :], x[..., R_KNEE, :])[..., None]]
    for j in (L_ANKLE, R_ANKLE, L_KNEE, R_KNEE):
        f.append((x[..., j, 1:2] - hip[..., 1:2]) / sw)
    for j in (L_ANKLE, R_ANKLE):
        d = x[..., j, :] - hip
        f.append(np.sqrt(d[..., 0:1] ** 2 + d[..., 2:3] ** 2) / thigh)
    return np.concatenate(f, axis=-1)


def highpass_heights(geo_feat, k=9):
    """Fast up/down motion only: knee/ankle heights minus their k-frame moving average.

    Leg shaking is a 2-8 Hz oscillation; slow posture changes and slow drift are
    removed, so a still-but-jittery normal clip and a shaking clip differ more.
    geo_feat (N,T,12) -> (N,T,4)
    """
    h = geo_feat[..., 6:10]
    pad = k // 2
    hp = np.pad(h, ((0, 0), (pad, pad), (0, 0)), mode="edge")
    ker = np.ones(k) / k
    smooth = np.apply_along_axis(lambda v: np.convolve(v, ker, mode="valid"), 1, hp)
    return (h - smooth).astype(np.float32)


def build_features(windows, normalize=False, velocity=False, canonical=False, geo=False, highpass=False):
    """windows (N,30,33,3) -> features (N,30,F).

    baseline        : raw world coordinates, F = 99
    normalize=True  : divide by the window's shoulder width (body-size invariant)
    canonical=True  : rotate about the vertical axis so the hips face the same way (camera-yaw invariant)
    geo=True        : replace coordinates by 12 view-invariant leg features (angles, gaps, heights, reach)
    highpass=True   : (with geo) append high-passed knee/ankle heights = fast shaking only
    velocity=True   : append frame-to-frame difference, F doubles
    """
    x = windows.astype(np.float32).copy()
    n, t = x.shape[:2]
    if geo:
        feat = geometric_features(x)
    else:
        if canonical:
            x = canonicalize(x)
        if normalize:
            sw = shoulder_width(x)                       # (N,)
            x = x / np.maximum(sw, 1e-3)[:, None, None, None]
        feat = x.reshape(n, t, 99)
    if velocity:
        vel = np.diff(feat, axis=1, prepend=feat[:, :1])
        feat = np.concatenate([feat, vel], axis=2)
    if geo and highpass:
        feat = np.concatenate([feat, highpass_heights(geometric_features(x)) * 10], axis=2)
    return feat.astype(np.float32)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
class ActionMLP(nn.Module):
    """Same architecture as the provided baseline (p3_train_mlp.py)."""

    def __init__(self, seq_len, n_feat, num_classes):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(seq_len * n_feat, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.network(x)


class ActionCNN(nn.Module):
    """1D temporal convolution over the 30 frames."""

    def __init__(self, seq_len, n_feat, num_classes, hidden=64, dropout=0.3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_feat, hidden, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden), nn.ReLU(),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(hidden, num_classes))

    def forward(self, x):                 # x (B,T,F)
        return self.head(self.conv(x.transpose(1, 2)))


class ActionGRU(nn.Module):
    """GRU over the 30 frames, last hidden state -> class."""

    def __init__(self, seq_len, n_feat, num_classes, hidden=64, dropout=0.3):
        super().__init__()
        self.gru = nn.GRU(n_feat, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, num_classes))

    def forward(self, x):
        _, h = self.gru(x)
        return self.head(h[-1])


MODELS = {"mlp": ActionMLP, "cnn": ActionCNN, "gru": ActionGRU}


def build_model(cfg):
    return MODELS[cfg["model"]](cfg["seq_len"], cfg["n_feat"], cfg["num_classes"])


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["config"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt["config"], ckpt["labels"]


def predict_windows(model, cfg, windows, device="cpu"):
    """windows (N,30,33,3) -> softmax probabilities (N,C) as numpy."""
    if len(windows) == 0:
        return np.zeros((0, cfg["num_classes"]), np.float32)
    feats = build_features(windows, cfg["normalize"], cfg["velocity"],
                           cfg.get("canonical", False), cfg.get("geo", False),
                           cfg.get("highpass", False))
    with torch.no_grad():
        logits = model(torch.from_numpy(feats).to(device))
        return torch.softmax(logits, dim=1).cpu().numpy()
