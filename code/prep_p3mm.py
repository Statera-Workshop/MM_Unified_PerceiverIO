"""prep_p3mm.py - KITTI object RGB + projected LiDAR depth + object-presence labels -> data/kmm.npz. CPU, minutes.

    python p3/prep_p3mm.py
Frames: KITTI_5k train list (train part, at most 3000) and val list (test part, at most 1000). Each: image_2 at
96 x 320 RGB, LiDAR depth projected with the frame calibration (z-buffer, metres, 0 = no return), and multi-hot
presence of Car / Pedestrian / Cyclist from label_2 (the multimodal S task).
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p3common import DATA, Run  # noqa: E402
from prep_p3depth import DS, H, W, calib  # noqa: E402

CLASSES = ["Car", "Pedestrian", "Cyclist"]


def frame(i, root):
    ip, vp, cp, lp = (root / d / f"{i}.{e}" for d, e in (("image_2", "png"), ("velodyne", "bin"), ("calib", "txt"),
                                                          ("label_2", "txt")))
    if not all(p.exists() for p in (ip, vp, cp, lp)):
        return None
    im = Image.open(ip).convert("RGB")
    w0, h0 = im.size
    pts = np.fromfile(vp, np.float32).reshape(-1, 4)[:, :3]
    pts = pts[pts[:, 0] > 0.5]
    uvw = calib(cp) @ np.c_[pts, np.ones(len(pts))].T
    z = uvw[2]
    u = (uvw[0] / z * W / w0).astype(int)
    v = (uvw[1] / z * H / h0).astype(int)
    ok = (z > 0.5) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    d = np.full(H * W, np.inf, np.float32)
    np.minimum.at(d, v[ok] * W + u[ok], z[ok].astype(np.float32))
    d[np.isinf(d)] = 0
    y = np.zeros(3, np.uint8)
    for line in lp.read_text().splitlines():
        p = line.split()
        if p and p[0] in CLASSES:
            y[CLASSES.index(p[0])] = 1
    return np.asarray(im.resize((W, H), Image.BILINEAR)), d.reshape(H, W).astype(np.float16), y


def main():
    root = DS / "KITTI_Object" / "training"
    out = {}
    for split, lst, cap in (("train", "train.txt", 3000), ("test", "val.txt", 1000)):
        f = DS / "KITTI_5k" / "ImageSets" / lst
        if not f.exists():
            sys.exit(f"STOP: {f} not found")
        rows = [r for r in (frame(i, root) for i in f.read_text().split()[:cap]) if r is not None]
        if not rows:
            sys.exit(f"STOP: no complete frames (image, velodyne, calib, label) for {lst} under {root}")
        out[f"rgb_{split}"] = np.stack([r[0] for r in rows])
        out[f"depth_{split}"] = np.stack([r[1] for r in rows])
        out[f"y_{split}"] = np.stack([r[2] for r in rows])
    np.savez_compressed(DATA / "kmm.npz", classes=np.array(CLASSES), **out)
    prev = out["y_train"].mean(0).round(3).tolist()
    Run("prep_p3mm", "PREP", "prep", 60).finish("pass", "rgb-d + labels written", "frames",
                                                len(out["y_train"]) + len(out["y_test"]), notes=f"presence {prev}")
    print(f"PREP: OK train {len(out['y_train'])} test {len(out['y_test'])}, presence {prev} -> {DATA / 'kmm.npz'}")


if __name__ == "__main__":
    main()
