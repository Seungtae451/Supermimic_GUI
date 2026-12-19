#!/usr/bin/env python3
"""F26 UMR results (30 Hz qpos) -> 50 Hz SuperMimic clips with velocity_command labels, for the GUI.

Runs with the pinned SuperMimic Python. Uses the HR2 project's own converter (supermimic-v10/prepare_motions.convert)
the same way its HOLD path does: velocity_command table + repair of contacts created by interpolation. Also copies the
SOMA seed CSV (cm, deg) next to it so the GUI can plot joint curves.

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
p.add_argument("--umr", type=Path, required=True, help="Folder of UMR <clip_id>.npz results")
p.add_argument("--seeds", type=Path, help="Folder of SOMA seed <clip_id>.csv (optional, for plots)")
p.add_argument("--out-dir", type=Path, required=True)
p.add_argument("--csv-dir", type=Path)
p.add_argument("--clips-json", required=True, help='{"clip_id": "output/rel/path"}')
a = p.parse_args()

sys.path.insert(0, str(a.hr2 / "supermimic-v10"))
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from prepare_motions import convert  # noqa: E402

model = mujoco.MjModel.from_xml_path(str(a.hr2 / "soma-v10/umr-v10/v10.xml"))
names = [model.joint(j).name for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
clips = json.loads(a.clips_json)
failed = []
for cid, rel in clips.items():
    src = a.umr / f"{cid}.npz"
    dst = a.out_dir / f"{rel}.npz"
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        with np.load(src, allow_pickle=True) as motion:  # UMR results written by this run only
            frames = len(motion["qpos"])
        count = convert(src, dst, names, frames, include_velocity_command=True, collision_model=model)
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
if failed:
    sys.exit(f"{len(failed)} clip(s) failed: {', '.join(failed)}")
print(f"[F26] {len(clips)} clip(s) ready in {a.out_dir}", flush=True)
