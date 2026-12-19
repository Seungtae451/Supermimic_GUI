"""Human knee angles (deg) per 30 Hz frame from each clip's source BVH, for the seed audit's knee-snap check.
Same frames as retarget.py: SOMA Uniform BVH, every source_frame_stride-th frame from 0.
Run with soma-v10/umr-v10/runtime.sh from the project root. Usage: human_knees.py RUN
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = ["soma-v10", "soma-v10/hold-v10", "/tmp/v10-nvidia-soma-retargeter"]
from hold_source import fk  # noqa: E402
from retarget_lafan import load_bvh, wp  # noqa: E402

run = Path(sys.argv[1])
out = {}
with wp.ScopedDevice("cpu"):
    for record in sorted((run / "source_audit").glob("*.json")):
        a = json.loads(record.read_text())
        skeleton, anim = load_bvh(a["source_path"])
        local = anim.local_transforms[::a["source_frame_stride"]]
        assert len(local) == a["frames"], record
        pos, _ = fk(skeleton.parent_indices, local)
        names = skeleton.joint_names
        for side in ("Left", "Right"):
            hip, knee, ankle = (pos[:, names.index(side + p)] for p in ("Leg", "Shin", "Foot"))
            u, l = knee - hip, ankle - knee
            c = np.sum(u * l, 1) / np.linalg.norm(u, axis=1) / np.linalg.norm(l, axis=1)
            out[f"{record.stem}/{side.lower()}"] = np.degrees(np.arccos(np.clip(c, -1, 1)))
np.savez_compressed(run / "human_knees.npz", **out)
print(len(out) // 2, "clips")
