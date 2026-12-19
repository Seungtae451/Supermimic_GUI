#!/usr/bin/env python3
"""F26 retarget results (30 Hz) -> 50 Hz SuperMimic clips with velocity_command labels, for the GUI.

Runs with the pinned SuperMimic Python. Uses the HR2 project's own converter (supermimic-v10/prepare_motions.convert)
the same way its HOLD path does: velocity_command table + repair of contacts created by interpolation. Also copies the
SOMA CSV (cm, deg) next to it so the GUI can plot joint curves.

--source umr  : UMR qpos results (<umr>/<clip_id>.npz).
--source soma : SOMA v10 IK CSVs only (<seeds>/<clip_id>.csv: Frame, root cm, root extrinsic-xyz deg, joints deg by
                name; already Z-up in the robot's MuJoCo frame). They are written as UMR-style 30 Hz qpos files into
                --work-dir first. SOMA output is not collision-verified like UMR: when the contact repair finds a
                penetration in the source pose itself, the clip is converted without repair and flagged.

    f26_to50hz.py --hr2 <HR2> --umr <run>/umr --seeds <run>/seeds --out-dir Data/robot_data/humanoid_v10_f26/npz \
        --csv-dir Data/robot_data/humanoid_v10_f26/csv --clips-json '{"kimodo__wave_00": "kimodo/wave_00"}'
"""
import argparse
import json
import shutil
import sys
import zipfile
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--hr2", type=Path, required=True)
p.add_argument("--source", choices=("umr", "soma"), default="umr")
p.add_argument("--umr", type=Path, help="Folder of UMR <clip_id>.npz results")
p.add_argument("--work-dir", type=Path, help="--source soma: where the 30 Hz qpos files are written")
p.add_argument("--seeds", type=Path, help="Folder of SOMA seed <clip_id>.csv (optional, for plots)")
p.add_argument("--out-dir", type=Path, required=True)
p.add_argument("--csv-dir", type=Path)
p.add_argument("--clips-json", required=True, help='{"clip_id": "output/rel/path"}')
a = p.parse_args()

sys.path.insert(0, str(a.hr2 / "supermimic-v10"))
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402
from prepare_motions import convert  # noqa: E402

model = mujoco.MjModel.from_xml_path(str(a.hr2 / "soma-v10/umr-v10/v10.xml"))
names = [model.joint(j).name for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
clips = json.loads(a.clips_json)
failed, unrepaired = [], []


def soma_to_qpos(csv_path, out_path):
    """SOMA CSV -> the 30 Hz qpos layout prepare_motions.convert reads (pos m, quat wxyz, 26 joints rad)."""
    with open(csv_path, encoding="utf-8") as f:
        header = f.readline().strip().split(",")
    data = np.loadtxt(csv_path, delimiter=",", skiprows=1, ndmin=2)
    if data.shape[1] != len(header) or header[1:7] != ["root_translateX", "root_translateY", "root_translateZ",
                                                       "root_rotateX", "root_rotateY", "root_rotateZ"]:
        raise ValueError(f"{csv_path}: unexpected SOMA CSV header")
    joints = header[7:]
    if sorted(joints) != sorted(names):
        raise ValueError(f"{csv_path}: joints differ from v10.xml: {sorted(set(joints) ^ set(names))}")
    qpos = np.zeros((len(data), 33))
    qpos[:, :3] = data[:, 1:4] * 0.01
    qpos[:, 3:7] = Rotation.from_euler("xyz", data[:, 4:7], degrees=True).as_quat(scalar_first=True)
    qpos[:, 7:] = np.deg2rad(data[:, 7:])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, qpos=qpos, robot_joint_names=np.asarray(joints, dtype=object),
             frame_ids=np.arange(len(data)), fps=np.asarray(30))
    return out_path

for cid, rel in clips.items():
    dst = a.out_dir / f"{rel}.npz"
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        src = soma_to_qpos(a.seeds / f"{cid}.csv", a.work_dir / f"{cid}.npz") if a.source == "soma" \
            else a.umr / f"{cid}.npz"
        with np.load(src, allow_pickle=True) as motion:  # results written by this run only
            frames = len(motion["qpos"])
        try:
            count = convert(src, dst, names, frames, include_velocity_command=True, collision_model=model)
        except ValueError as exc:
            if a.source != "soma" or "penetration" not in str(exc) and "repair" not in str(exc):
                raise
            print(f"[F26] {rel}: contact repair not possible ({exc}); converted without repair", flush=True)
            unrepaired.append(rel)
            count = convert(src, dst, names, frames, include_velocity_command=True)
        with np.load(dst) as out:
            vx = out["velocity_command"][:, 0]
        print(f"[F26] {rel}: {frames} frames @30 Hz -> {count} @50 Hz, forward {vx.mean():.2f} m/s "
              f"(max {vx.max():.2f})", flush=True)
        if a.seeds and a.csv_dir and (a.seeds / f"{cid}.csv").is_file():
            csv_dst = a.csv_dir / f"{rel}.csv"
            csv_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(a.seeds / f"{cid}.csv", csv_dst)
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        failed.append(rel)
        dst.with_suffix(".partial.npz").unlink(missing_ok=True)  # would match *.npz in training
        print(f"[F26] {rel}: failed: {exc}", flush=True)
record = a.out_dir.parent / "retarget_methods.json"
methods = json.loads(record.read_text()) if record.is_file() else {}
methods.update({rel: {"method": a.source, "contact_repair": rel not in unrepaired}
                for rel in clips.values() if rel not in failed})
record.write_text(json.dumps(methods, indent=1, sort_keys=True) + "\n")
if unrepaired:
    print(f"[F26] {len(unrepaired)} clip(s) have self/floor contacts in the SOMA pose itself: {', '.join(unrepaired)}",
          flush=True)
if failed:
    sys.exit(f"{len(failed)} clip(s) failed: {', '.join(failed)}")
print(f"[F26] {len(clips)} clip(s) ready in {a.out_dir}", flush=True)
