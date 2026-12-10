#!/usr/bin/env python3
"""Convert SOMA Retargeter robot CSVs into the motion .npz that mjlab / SuperMimic train on.

SOMA CSV (soma_retargeter/io/csv.py save_csv): header row, then per frame
  Frame, root_translateX/Y/Z [cm], root_rotateX/Y/Z [deg, scipy 'xyz' euler of the xyzw root quat], joints [deg].
The frame rate is the source BVH's (read from its "Frame Time:" line), not stored in the CSV.

mjlab motion .npz (mjlab/tasks/tracking/mdp/commands.py load_clip), resampled to --output-fps like
mjlab/scripts/csv_to_npz.py (lerp / slerp, np.gradient velocities, central-difference SO(3) rate):
  fps[1], joint_names[J], joint_pos/joint_vel[T,J], root_pos_w[T,3], root_quat_w[T,4] (wxyz),
  root_lin_vel_w[T,3], root_ang_vel_w[T,3]
No Weights & Biases upload (unlike mjlab's csv_to_npz); files are written locally only.

Usage:
  python soma_csv_to_npz.py --csv-dir Data/robot_data/unitree_g1/csv --bvh-dir Data/human_soma_data \
      --out-dir Data/robot_data/unitree_g1/npz --joint-names-json '["left_hip_pitch_joint", ...]'
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

FRAME_TIME = re.compile(rb"Frame Time:\s*([0-9.eE+-]+)")


def bvh_fps(path):
    """Frame rate from a BVH header, or None if the file is missing or has no Frame Time line."""
    try:
        with open(path, "rb") as f:
            head = f.read(1 << 20)  # header sits before the motion data; 1 MB is plenty
    except OSError:
        return None
    m = FRAME_TIME.search(head)
    if not m:
        return None
    dt = float(m.group(1))
    return 1.0 / dt if dt > 0 else None


def read_soma_csv(path):
    """Return (joint_names, root_pos[T,3] m, root_quat_xyzw[T,4], joint_pos[T,J] rad)."""
    with open(path, encoding="utf-8") as f:
        header = f.readline().strip().split(",")
    if len(header) < 8 or header[0] != "Frame":
        raise ValueError(f"{path}: not a SOMA Retargeter CSV (unexpected header)")
    data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    if data.shape[1] != len(header):
        raise ValueError(f"{path}: {data.shape[1]} columns but {len(header)} header names")
    root_pos = data[:, 1:4] * 0.01
    root_quat = Rotation.from_euler("xyz", data[:, 4:7], degrees=True).as_quat()  # xyzw
    joint_pos = np.deg2rad(data[:, 7:])
    return header[7:], root_pos, root_quat, joint_pos


def resample(root_pos, root_quat_xyzw, joint_pos, input_fps, output_fps):
    """Same frame grid and blending as mjlab.scripts.csv_to_npz.MotionLoader."""
    n_in = root_pos.shape[0]
    if n_in < 2:
        raise ValueError("motion has fewer than 2 frames")
    duration = (n_in - 1) / input_fps
    out_dt = 1.0 / output_fps
    n_out = math.floor(duration / out_dt + 1e-6) + 1
    times = np.arange(n_out) * out_dt
    phase = times / duration
    i0 = np.floor(phase * (n_in - 1)).astype(int)
    i0 = np.clip(i0, 0, n_in - 1)
    i1 = np.minimum(i0 + 1, n_in - 1)
    blend = phase * (n_in - 1) - i0
    b = blend[:, None]
    pos = root_pos[i0] * (1 - b) + root_pos[i1] * b
    dof = joint_pos[i0] * (1 - b) + joint_pos[i1] * b
    in_times = np.arange(n_in) / input_fps
    slerp = Slerp(in_times, Rotation.from_quat(root_quat_xyzw))
    rots = slerp(np.clip(times, 0, in_times[-1]))
    return pos, rots, dof


def velocities(pos, rots, dof, dt):
    lin = np.gradient(pos, dt, axis=0)
    dof_vel = np.gradient(dof, dt, axis=0)
    if len(rots) >= 3:
        omega = (rots[2:] * rots[:-2].inv()).as_rotvec() / (2.0 * dt)  # world-frame rate
        omega = np.concatenate([omega[:1], omega, omega[-1:]], axis=0)
    else:
        omega = np.zeros((len(rots), 3))
    return lin, omega, dof_vel


def convert(csv_path, out_path, input_fps, output_fps, joint_names=None):
    names, root_pos, root_quat, joint_pos = read_soma_csv(csv_path)
    if joint_names:
        missing = [n for n in joint_names if n not in names]
        if missing:
            raise ValueError(f"{csv_path}: CSV lacks robot joints {missing}")
        order = [names.index(n) for n in joint_names]
        joint_pos, names = joint_pos[:, order], list(joint_names)
    pos, rots, dof = resample(root_pos, root_quat, joint_pos, input_fps, output_fps)
    lin, omega, dof_vel = velocities(pos, rots, dof, 1.0 / output_fps)
    xyzw = rots.as_quat()
    wxyz = xyzw[:, [3, 0, 1, 2]]
    wxyz[wxyz[:, 0] < 0] *= -1  # canonical hemisphere; same rotation
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp.npz")
    np.savez(
        tmp,
        fps=np.array([output_fps], dtype=np.float64),
        joint_names=np.array(names),
        joint_pos=dof.astype(np.float32),
        joint_vel=dof_vel.astype(np.float32),
        root_pos_w=pos.astype(np.float32),
        root_quat_w=wxyz.astype(np.float32),
        root_lin_vel_w=lin.astype(np.float32),
        root_ang_vel_w=omega.astype(np.float32),
    )
    tmp.replace(out_path)
    return len(pos)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv-dir", required=True, help="folder of SOMA CSVs (searched recursively)")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--bvh-dir", help="folder of the source BVHs, same relative layout; gives each clip's fps")
    p.add_argument("--input-fps", type=float, default=120.0, help="fps when the BVH is not found (default 120)")
    p.add_argument("--output-fps", type=float, default=50.0, help="SuperMimic control rate (default 50)")
    p.add_argument("--joint-names-json", help="robot joint order as a JSON list; CSV columns are reordered to it")
    p.add_argument("--only", nargs="*", help="relative CSV paths (without suffix) to convert; default all")
    p.add_argument("--skip-existing", action="store_true")
    a = p.parse_args(argv)
    csv_dir, out_dir = Path(a.csv_dir), Path(a.out_dir)
    joint_names = json.loads(a.joint_names_json) if a.joint_names_json else None
    files = sorted(csv_dir.rglob("*.csv"))
    if a.only:
        wanted = {s.replace("\\", "/") for s in a.only}
        files = [f for f in files if f.relative_to(csv_dir).with_suffix("").as_posix() in wanted]
    if not files:
        print(f"[ERROR] no CSV files under {csv_dir}")
        return 1
    failed = 0
    for i, f in enumerate(files, 1):
        rel = f.relative_to(csv_dir).with_suffix("")
        out = out_dir / rel.with_suffix(".npz")
        if a.skip_existing and out.exists() and out.stat().st_mtime >= f.stat().st_mtime:
            print(f"[{i}/{len(files)}] skip (up to date) {rel}")
            continue
        fps = bvh_fps(Path(a.bvh_dir) / rel.with_suffix(".bvh")) if a.bvh_dir else None
        src = "bvh" if fps else "default"
        fps = fps or a.input_fps
        try:
            n = convert(f, out, fps, a.output_fps, joint_names)
            print(f"[{i}/{len(files)}] {rel}: {fps:g} fps ({src}) -> {n} frames @ {a.output_fps:g} fps -> {out}")
        except Exception as exc:  # keep going; report at the end
            failed += 1
            print(f"[{i}/{len(files)}] [ERROR] {rel}: {type(exc).__name__}: {exc}")
        sys.stdout.flush()
    print(f"[DONE] {len(files) - failed} converted, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
