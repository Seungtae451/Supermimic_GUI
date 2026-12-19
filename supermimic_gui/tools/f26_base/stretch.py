"""Per-clip minimal time stretch so every F26 joint-speed ratio is <= TARGET.

factor = ceil(ratio / TARGET / 0.05) * 0.05 from the unstretched audit; if the re-measured ratio (interpolation
changes it a little) is still above TARGET, add 0.05 and convert again. Clips already <= TARGET are copied.
velocity_command is recomputed by prepare_motions.convert on the stretched time axis.
Run with the project .venv from the project root.
Usage: stretch.py AUDIT50.json UMR_FORMAT_DIR SRC_MOTIONS50 OUT_MOTIONS50 OUT_FACTORS.csv
"""
import csv
import json
import math
import shutil
import sys
from pathlib import Path

sys.path.insert(0, "supermimic-v10")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from f26 import PASSIVE_DYNAMICS, SLOTS  # noqa: E402
from prepare_motions import convert  # noqa: E402

TARGET = 0.98
audit, source, motions, out, table = (Path(a) for a in sys.argv[1:6])
model = mujoco.MjModel.from_xml_path("soma-v10/umr-v10/v10.xml")
names = [model.joint(j).name for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
limits = np.asarray(PASSIVE_DYNAMICS)[:, 2]


def ratio(path):
    with np.load(path) as m:
        n = m["joint_names"].tolist()
        return float((np.abs(m["joint_vel"][:, [n.index(s) for s in SLOTS]]) / limits).max())


assert math.ceil(1.43 / TARGET / 0.05) * 0.05 > 1.43 / TARGET
rows = []
out.mkdir(parents=True, exist_ok=True)
for clip in json.loads(audit.read_text())["clips"]:
    name, r0 = clip["clip"], clip["joint_speed_ratio_max"]
    if r0 <= TARGET:
        shutil.copy2(motions / f"{name}.npz", out / f"{name}.npz")
        rows.append({"clip": name, "ratio_before": r0, "factor": 1.0, "ratio_after": r0})
        continue
    factor = round(math.ceil(r0 / TARGET / 0.05 - 1e-9) * 0.05, 2)
    with np.load(source / f"{name}.npz", allow_pickle=True) as m:
        frames = len(m["qpos"])
    while True:
        convert(source / f"{name}.npz", out / f"{name}.npz", names, frames, include_velocity_command=True,
                duration_scale=factor, collision_model=model)
        r1 = ratio(out / f"{name}.npz")
        if r1 <= TARGET:
            break
        factor = round(factor + 0.05, 2)
    rows.append({"clip": name, "ratio_before": r0, "factor": factor, "ratio_after": round(r1, 3)})
    print(f"{name}: {r0:.2f} -> x{factor:.2f} -> {r1:.3f}", flush=True)
with table.open("w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys())
    w.writeheader()
    w.writerows(rows)
