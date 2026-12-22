"""prep_p3depth.py - KITTI object images + projected LiDAR depth -> data/kobj_rgbd.npz (MultiMAE input). CPU, minutes.

    python p3/prep_p3depth.py [--n 3000]
Frames: the KITTI_5k train list (fallback: the first n velodyne files). Each image_2 frame resized to 96 x 320 RGB;
velodyne points projected with the frame's calibration (P2 * R0_rect * Tr_velo_to_cam), nearest return per
pixel kept (z-buffer), depth in metres (0 = no return).
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p3common import DATA, Run  # noqa: E402

DS = Path(os.environ.get("P3_DS", "<data_root>/Physical_AI/datasets"))
H, W = 96, 320


def calib(p):
    c = {}
    for line in p.read_text().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            c[k.strip()] = np.array([float(x) for x in v.split()])
    P2 = c["P2"].reshape(3, 4)
    R0 = np.eye(4)
    R0[:3, :3] = c["R0_rect"].reshape(3, 3)
    Tr = np.eye(4)
    Tr[:3] = c["Tr_velo_to_cam"].reshape(3, 4)
    return P2 @ R0 @ Tr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    a = ap.parse_args()
    root = DS / "KITTI_Object" / "training"
    lst = DS / "KITTI_5k" / "ImageSets" / "train.txt"
    ids = lst.read_text().split() if lst.exists() else [p.stem for p in sorted((root / "velodyne").glob("*.bin"))]
    ids = ids[: a.n]
    rgb, dep = [], []
    for i in ids:
        ip, vp, cp = root / "image_2" / f"{i}.png", root / "velodyne" / f"{i}.bin", root / "calib" / f"{i}.txt"
        if not (ip.exists() and vp.exists() and cp.exists()):
            continue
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
        rgb.append(np.asarray(im.resize((W, H), Image.BILINEAR)))
        dep.append(d.reshape(H, W).astype(np.float16))
    if not rgb:
        sys.exit(f"STOP: no frames under {root}")
    rgb, dep = np.stack(rgb), np.stack(dep)
    np.savez_compressed(DATA / "kobj_rgbd.npz", rgb=rgb, depth=dep)
    cov = float((dep > 0).mean())
    Run("prep_p3depth", "PREP", "prep", 60).finish("pass", "rgb-d written", "frames", len(rgb),
                                                   notes=f"LiDAR depth coverage {cov:.3f} of pixels")
    print(f"PREP: OK {len(rgb)} frames, depth coverage {cov:.3f} -> {DATA / 'kobj_rgbd.npz'}")


if __name__ == "__main__":
    main()
