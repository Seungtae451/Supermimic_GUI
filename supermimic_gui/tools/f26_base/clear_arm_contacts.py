"""Remove small arm-torso self-contacts from SOMA CSVs by abducting the shoulder (roll) on the offending frames.

For each frame whose arm geoms touch the body (> TOL), raise that side's shoulder-roll offset in 1 deg steps
(direction found by FK: the sign that moves the wrist away from the body midline) until the contact clears,
then spread the per-frame offsets with a max-filter + Gaussian (sigma 2 frames) so the arm moves smoothly,
and re-check. Writes fixed CSVs to OUT (all clips, unchanged ones copied) and a JSON report.
Usage (SuperMimic Python): clear_arm_contacts.py IN_DIR OUT_DIR REPORT.json
"""
import csv
import json
import shutil
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial.transform import Rotation

TOL = 0.0001
XML = Path(__import__("os").environ.get("F26_HR2") or Path.home() / "Documents/ChatGPT/Humanoid Retargeting 2") / "soma-v10/umr-v10/v10.xml"
src, dst, report_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
dst.mkdir(parents=True, exist_ok=True)
model = mujoco.MjModel.from_xml_path(str(XML))
data = mujoco.MjData(model)
ground = model.geom("ground").id
arm_body = {s: {model.body(f"{s}_{b}_link").id for b in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist")}
            for s in ("left", "right")}


def pose(row, header):
    q = np.zeros(model.nq)
    q[:3] = row[1:4] / 100
    q[3:7] = Rotation.from_euler("xyz", row[4:7], degrees=True).as_quat(scalar_first=True)
    for i, name in enumerate(header[7:], 7):
        q[model.joint(name).qposadr[0]] = np.radians(row[i])
    return q


def arm_contacts(q):
    data.qpos[:] = q
    mujoco.mj_kinematics(model, data)
    mujoco.mj_collision(model, data)
    hit = {"left": 0.0, "right": 0.0}
    for c in data.contact[:data.ncon]:
        if ground in c.geom or c.dist >= -TOL:
            continue
        bodies = {int(model.geom_bodyid[g]) for g in c.geom}
        for side, ids in arm_body.items():
            if bodies & ids:
                hit[side] = max(hit[side], -c.dist)
    return hit


# abduction sign per side: the roll direction that moves the wrist away from the midline
sign = {}
for side in ("left", "right"):
    q = np.zeros(model.nq); q[3] = 1; q[2] = 1
    y = []
    for d in (-0.2, 0.2):
        q[model.joint(f"{side}_shoulder_roll_joint").qposadr[0]] = d
        data.qpos[:] = q; mujoco.mj_kinematics(model, data)
        y.append(data.xpos[model.body(f"{side}_wrist_link").id][1])
    sign[side] = 1 if (y[1] - y[0]) * (1 if side == "left" else -1) > 0 else -1

report = {"abduction_sign": sign, "clips": {}}
for path in sorted(src.glob("*.csv")):
    rows = list(csv.reader(path.open()))
    header, values = rows[0], np.array(rows[1:], float)
    hits = [arm_contacts(pose(r, header)) for r in values]
    bad = {s: np.array([h[s] > TOL for h in hits]) for s in ("left", "right")}
    if not any(b.any() for b in bad.values()):
        shutil.copy2(path, dst / path.name)
        continue
    fixed = values.copy()
    info = {}
    for side in ("left", "right"):
        if not bad[side].any():
            continue
        col = header.index(f"{side}_shoulder_roll_joint")
        lo, hi = np.degrees(model.joint(f"{side}_shoulder_roll_joint").range)
        offset = np.zeros(len(values))
        for f in np.flatnonzero(bad[side]):
            for step in range(1, 21):
                trial = fixed[f].copy()
                trial[col] = np.clip(values[f, col] + sign[side] * step, lo, hi)
                if arm_contacts(pose(trial, header))[side] <= TOL:
                    offset[f] = step
                    break
            else:
                offset[f] = 20
        offset = gaussian_filter1d(maximum_filter1d(offset, size=5), sigma=2)
        for _ in range(6):  # smoothing lowers the peak; grow it until the side is clear
            fixed[:, col] = np.clip(values[:, col] + sign[side] * offset, lo, hi)
            if not any(arm_contacts(pose(fixed[f], header))[side] > TOL for f in np.flatnonzero(bad[side])):
                break
            offset *= 1.5
        info[side] = {"frames_touching": int(bad[side].sum()), "max_depth_mm": round(1000 * max(h[side] for h in hits), 2),
                      "max_abduction_deg": round(float(offset.max()), 2)}
    after = [arm_contacts(pose(r, header)) for r in fixed]
    info["frames_touching_after"] = int(sum(max(h.values()) > TOL for h in after))
    report["clips"][path.stem] = info
    with (dst / path.name).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in fixed:
            w.writerow([int(r[0]), *(repr(float(x)) for x in r[1:])])
    print(path.stem, json.dumps(info), flush=True)
report_path.write_text(json.dumps(report, indent=2) + "\n")
print("abduction sign", sign, "| clips fixed:", len(report["clips"]))
