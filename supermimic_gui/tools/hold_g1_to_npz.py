#!/usr/bin/env python3
"""Import HOLD's G1-retargeted trajectories (HDF5) as SuperMimic / mjlab motion .npz files.

HOLD (https://github.com/rai-opensource/hold, CC BY 4.0) ships Unitree G1 29-DoF trajectories retargeted from its
80%-scale mocap, so no SOMA retargeting is needed. Each .h5 file holds (see HOLD docs/g1.md):
  robot_data/trajectory_data/time                [T]          seconds (uniform, ~33.5 Hz)
  robot_data/trajectory_data/bodies/labels       ["base"]     the floating base (pelvis)
  robot_data/trajectory_data/bodies/pos_w        [T,1,3]      m, world
  robot_data/trajectory_data/bodies/quat_w       [T,1,4]      order in robot_data/meta_data/quat_order (w x y z)
  robot_data/trajectory_data/joints/labels       [29]         G1 joint names
  robot_data/trajectory_data/joints/pos          [T,29]       rad
They are resampled to --output-fps and get velocities exactly like soma_csv_to_npz.py (lerp/slerp, np.gradient).

Usage:
  python hold_g1_to_npz.py --src Data/hold/data/g1 --out-dir Data/robot_data/unitree_g1/npz/hold \
      --joint-names-json '["left_hip_pitch_joint", ...]' [--no-mirrored] [--only locomotion/walk/x]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from soma_csv_to_npz import resample, velocities  # noqa: E402

LFS_MAGIC = b"version https://git-lfs"


def is_lfs_pointer(path):
    with open(path, "rb") as f:
        return f.read(len(LFS_MAGIC)) == LFS_MAGIC


def _labels(ds):
    return [x.decode() if isinstance(x, bytes) else str(x) for x in ds[()]]


def read_hold(path):
    """Return (fps, joint_names, root_pos[T,3], root_quat_xyzw[T,4], joint_pos[T,J])."""
    import h5py
    with h5py.File(path, "r") as f:
        r = f["robot_data"]
        tr = r["trajectory_data"]
        t = np.asarray(tr["time"][()], dtype=np.float64)
        bodies = _labels(tr["bodies/labels"])
        bi = bodies.index("base") if "base" in bodies else 0
        pos = np.asarray(tr["bodies/pos_w"][()], dtype=np.float64)[:, bi]
        quat = np.asarray(tr["bodies/quat_w"][()], dtype=np.float64)[:, bi]
        order = "".join(_labels(r["meta_data/quat_order"])) if "meta_data/quat_order" in r else "wxyz"
        names = _labels(tr["joints/labels"])
        jpos = np.asarray(tr["joints/pos"][()], dtype=np.float64)
    if len(t) < 2:
        raise ValueError("fewer than 2 frames")
    dt = np.diff(t)
    if dt.min() <= 0 or (dt.max() - dt.min()) > 1e-3 * dt.mean():
        raise ValueError(f"non-uniform time steps ({dt.min():.5f}..{dt.max():.5f} s)")
    if sorted(order) != list("wxyz"):
        raise ValueError(f"unexpected quat_order {order!r}")
    xyzw = quat[:, [order.index(c) for c in "xyzw"]]
    xyzw /= np.linalg.norm(xyzw, axis=1, keepdims=True)
    return 1.0 / dt.mean(), names, pos, xyzw, jpos


def convert(h5_path, out_path, output_fps, joint_names=None):
    fps, names, root_pos, root_quat, joint_pos = read_hold(h5_path)
    if joint_names:
        missing = [n for n in joint_names if n not in names]
        if missing:
            raise ValueError(f"file lacks robot joints {missing}")
        order = [names.index(n) for n in joint_names]
        joint_pos, names = joint_pos[:, order], list(joint_names)
    pos, rots, dof = resample(root_pos, root_quat, joint_pos, fps, output_fps)
    lin, omega, dof_vel = velocities(pos, rots, dof, 1.0 / output_fps)
    wxyz = rots.as_quat()[:, [3, 0, 1, 2]]
    wxyz[wxyz[:, 0] < 0] *= -1
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp.npz")
    np.savez(tmp, fps=np.array([output_fps], dtype=np.float64), joint_names=np.array(names),
             joint_pos=dof.astype(np.float32), joint_vel=dof_vel.astype(np.float32),
             root_pos_w=pos.astype(np.float32), root_quat_w=wxyz.astype(np.float32),
             root_lin_vel_w=lin.astype(np.float32), root_ang_vel_w=omega.astype(np.float32))
    tmp.replace(out_path)
    return fps, len(pos)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", required=True, help="HOLD data/g1 folder (searched recursively for .h5)")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--output-fps", type=float, default=50.0)
    p.add_argument("--joint-names-json", help="robot joint order as a JSON list")
    p.add_argument("--subset", nargs="*", help="top-level folders to include, e.g. locomotion teleop (default all)")
    p.add_argument("--no-mirrored", action="store_true", help="skip *_mirrored files")
    p.add_argument("--only", nargs="*", help="relative paths without suffix")
    p.add_argument("--skip-existing", action="store_true")
    a = p.parse_args(argv)
    src, out_dir = Path(a.src), Path(a.out_dir)
    joint_names = json.loads(a.joint_names_json) if a.joint_names_json else None
    files = sorted(src.rglob("*.h5"))
    if a.subset:
        files = [f for f in files if f.relative_to(src).parts[0] in a.subset]
    if a.no_mirrored:
        files = [f for f in files if not f.stem.endswith("_mirrored")]
    if a.only:
        wanted = set(a.only)
        files = [f for f in files if f.relative_to(src).with_suffix("").as_posix() in wanted]
    if not files:
        print(f"[ERROR] no .h5 files under {src}. Clone HOLD first (README: 외부 데이터셋: HOLD).")
        return 1
    failed = pointers = done = 0
    for i, f in enumerate(files, 1):
        rel = f.relative_to(src).with_suffix("")
        out = out_dir / rel.with_suffix(".npz")
        if is_lfs_pointer(f):
            pointers += 1
            print(f"[{i}/{len(files)}] skip {rel}: Git LFS pointer (run: git -C Data/hold lfs pull --include=\"data/g1/**\")")
            continue
        if a.skip_existing and out.exists() and out.stat().st_mtime >= f.stat().st_mtime:
            print(f"[{i}/{len(files)}] skip (up to date) {rel}")
            done += 1
            continue
        try:
            fps, n = convert(f, out, a.output_fps, joint_names)
            done += 1
            print(f"[{i}/{len(files)}] {rel}: {fps:.2f} fps -> {n} frames @ {a.output_fps:g} fps ({n / a.output_fps:.1f} s)")
        except Exception as exc:
            failed += 1
            print(f"[{i}/{len(files)}] [ERROR] {rel}: {type(exc).__name__}: {exc}")
        sys.stdout.flush()
    print(f"[DONE] {done} ready, {failed} failed, {pointers} not downloaded (LFS pointers)")
    return 1 if failed or (pointers and not done) else 0


if __name__ == "__main__":
    sys.exit(main())
