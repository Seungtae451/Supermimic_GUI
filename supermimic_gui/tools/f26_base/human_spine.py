"""Human trunk inclination from SOMA Uniform BVH (pitch > 0 = forward lean), per clip, plus the SOMA neutral pose.
Trunk = Hips->Neck1 segment and Chest orientation; heading from the hip line. Run with umr-v10/runtime.sh.
Usage: human_spine.py SOURCE_AUDIT_DIR OUT.json [clip ...]
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = ["soma-v10", "soma-v10/hold-v10", "/tmp/v10-nvidia-soma-retargeter"]
from hold_source import fk  # noqa: E402
from retarget_lafan import load_bvh, wp  # noqa: E402
from soma_retargeter.pipelines.utils import SourceType, get_source_zero_pose_asset_path  # noqa: E402

UP = np.array([0., 1., 0.])  # SOMA Uniform is Y-up


def incline(pos, names):
    hips, neck = pos[:, names.index("Hips")], pos[:, names.index("Neck1")]
    lr = pos[:, names.index("LeftLeg")] - pos[:, names.index("RightLeg")]  # +X left
    fwd = np.cross(lr, UP)  # forward = left x up
    fwd /= np.linalg.norm(fwd, axis=1, keepdims=True)
    trunk = neck - hips
    trunk /= np.linalg.norm(trunk, axis=1, keepdims=True)
    return np.degrees(np.arctan2((trunk * fwd).sum(1), trunk @ UP))


src, out, clips = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
res = {}
with wp.ScopedDevice("cpu"):
    sk, an = load_bvh(get_source_zero_pose_asset_path(SourceType.SOMA))
    p, _ = fk(sk.parent_indices, an.local_transforms[:1])
    res["_neutral"] = round(float(incline(p, sk.joint_names)[0]), 2)
    for c in clips:
        a = json.loads((src / f"{c}.json").read_text())
        sk, an = load_bvh(a["source_path"])
        p, _ = fk(sk.parent_indices, an.local_transforms[::a["source_frame_stride"]])
        v = incline(p, sk.joint_names)
        res[c] = {"mean": round(float(v.mean()), 2), "p10": round(float(np.percentile(v, 10)), 2), "p90": round(float(np.percentile(v, 90)), 2)}
out.write_text(json.dumps(res, indent=2) + "\n")
print(json.dumps(res))
