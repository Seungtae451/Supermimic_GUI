"""Audit a 50 Hz motion folder like the HOLD run's audit_motion50.py, for any clip count.

Per clip: penetration (floor/self, 0.1 mm tolerance as in the HOLD audit), joint limits,
F26 joint speed ratio vs supermimic-v10/f26.PASSIVE_DYNAMICS, and the duration factor needed
so every joint stays within its speed limit (= max ratio; joint speeds scale by 1/factor).
Usage (SuperMimic python, cwd = project root): audit50.py MOTIONS_DIR ROBOT_XML OUT.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "supermimic-v10"))
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from f26 import PASSIVE_DYNAMICS, SLOTS  # noqa: E402

folder, xml, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
model = mujoco.MjModel.from_xml_path(xml)
data = mujoco.MjData(model)
ground = model.geom("ground").id
mask = model.jnt_limited.astype(bool)
addresses = model.jnt_qposadr[mask]
lower, upper = model.jnt_range[mask].T
limits = np.asarray(PASSIVE_DYNAMICS)[:, 2]
clips = []
for path in sorted(folder.glob("*.npz")):
    if path.name.endswith(".partial.npz"):
        continue
    with np.load(path) as m:
        names = m["joint_names"].tolist()
        assert set(names) == set(SLOTS) and m["fps"].item() == 50, path
        pose = np.zeros((len(m["joint_pos"]), model.nq))
        pose[:, :3], pose[:, 3:7] = m["root_pos_w"], m["root_quat_w"]
        pose[:, [int(model.joint(n).qposadr[0]) for n in names]] = m["joint_pos"]
        vel = m["joint_vel"][:, [names.index(n) for n in SLOTS]]
        scale = float(m["duration_scale"]) if "duration_scale" in m.files else 1.0
    floor_max = self_max = 0.0
    bad = 0
    for q in pose:
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_collision(model, data)
        floor = max([0.] + [-float(c.dist) for c in data.contact if ground in c.geom])
        own = max([0.] + [-float(c.dist) for c in data.contact if ground not in c.geom])
        floor_max, self_max = max(floor_max, floor), max(self_max, own)
        bad += max(floor, own) > .0001001
    ratio = np.abs(vel) / limits
    worst = int(ratio.max(0).argmax())
    clips.append({"clip": path.stem, "frames": len(pose), "duration_scale": scale,
                  "floor_depth_max_mm": round(floor_max * 1000, 3), "self_depth_max_mm": round(self_max * 1000, 3),
                  "frames_exceeding_penetration_tolerance": int(bad),
                  "joint_limit_violations": int(np.count_nonzero((pose[:, addresses] < lower - 1e-4)
                                                                 | (pose[:, addresses] > upper + 1e-4))),
                  "joint_speed_excursions": int(np.count_nonzero(ratio > 1.)),
                  "joint_speed_ratio_max": round(float(ratio.max()), 3), "worst_joint": SLOTS[worst],
                  "needed_duration_factor": round(max(1.0, float(ratio.max())) * scale, 3)})
out.write_text(json.dumps({"folder": str(folder), "clips": clips}, indent=2) + "\n")
for c in clips:
    print(f"{c['clip']:34s} pen>{c['frames_exceeding_penetration_tolerance']:4d} floor {c['floor_depth_max_mm']:6.2f}mm "
          f"self {c['self_depth_max_mm']:6.2f}mm lim {c['joint_limit_violations']:3d} speed {c['joint_speed_ratio_max']:.2f} "
          f"({c['worst_joint']}) factor {c['needed_duration_factor']:.2f}")
