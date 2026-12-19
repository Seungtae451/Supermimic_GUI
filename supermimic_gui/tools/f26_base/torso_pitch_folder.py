"""Mean robot torso (torso_roll_link) pitch vs its zero-joint pose, per 50 Hz clip, heading frame (+ = forward).
Usage (SuperMimic python, cwd supermimic-v10): torso_pitch_folder.py OUT.json DIR [DIR ...]"""
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path.cwd()))
from f26 import build_spec  # noqa: E402

m = build_spec(Path("../soma-v10/umr-v10/v10.xml").resolve(), locomotion=True).compile()
d = mujoco.MjData(m)
t, pb = m.body("torso_roll_link").id, m.body("pelvis_link").id
d.qpos[3] = 1
mujoco.mj_kinematics(m, d)
R0 = d.xmat[t].reshape(3, 3).copy()
res = {}
for folder in sys.argv[2:]:
    for p in sorted(Path(folder).glob("*.npz")):
        z = np.load(p)
        adr = [m.joint(j).qposadr[0] for j in z["joint_names"].tolist()]
        out = []
        for rp, rq, q in zip(z["root_pos_w"], z["root_quat_w"], z["joint_pos"]):
            d.qpos[:3], d.qpos[3:7], d.qpos[adr] = rp, rq, q
            mujoco.mj_kinematics(m, d)
            f = d.xmat[pb].reshape(3, 3)[:, 0].copy(); f[2] = 0; f /= np.linalg.norm(f)
            up = (d.xmat[t].reshape(3, 3) @ R0.T)[:, 2]
            out.append(np.degrees(np.arctan2(up @ f, up[2])))
        res[f"{Path(folder).parent.name}/{p.stem}"] = round(float(np.mean(out)), 2)
Path(sys.argv[1]).write_text(json.dumps(res, indent=2) + "\n")
