"""Human elbow flexion (BVH Arm/ForeArm/Hand) vs robot elbow angle (SOMA CSV) per clip, same 30 Hz frames.
Also saves the per-frame series for plotting. Run with soma-v10/umr-v10/runtime.sh from the project root.
Usage: elbow_stats.py RETARGET_DIR OUT_DIR
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = ["soma-v10", "soma-v10/hold-v10", "/tmp/v10-nvidia-soma-retargeter"]
from hold_source import fk  # noqa: E402
from retarget_lafan import load_bvh, wp  # noqa: E402

run, out = Path(sys.argv[1]), Path(sys.argv[2])
rows, series = [], {}
with wp.ScopedDevice("cpu"):
    for record in sorted((run / "source_audit").glob("*.json")):
        a = json.loads(record.read_text())
        sk, anim = load_bvh(a["source_path"])
        pos, _ = fk(sk.parent_indices, anim.local_transforms[::a["source_frame_stride"]])
        n = sk.joint_names
        with open(run / "seeds" / f"{record.stem}.csv") as f:
            r = csv.reader(f); h = next(r); seed = np.array([[float(x) for x in l] for l in r])
        row = {"clip": record.stem}
        for side in ("left", "right"):
            S = side.capitalize()
            sh, el, wr = (pos[:, n.index(S + j)] for j in ("Arm", "ForeArm", "Hand"))
            u, l = el - sh, wr - el
            human = np.degrees(np.arccos(np.clip(np.sum(u * l, 1) / np.linalg.norm(u, axis=1) / np.linalg.norm(l, axis=1), -1, 1)))
            robot = -seed[:, h.index(f"{side}_elbow_joint")]
            series[f"{record.stem}/{side}/human"], series[f"{record.stem}/{side}/robot"] = human, robot
            row |= {f"{side}_human_p50": round(float(np.median(human)), 1), f"{side}_human_p90": round(float(np.percentile(human, 90)), 1),
                    f"{side}_robot_p50": round(float(np.median(robot)), 1), f"{side}_robot_p90": round(float(np.percentile(robot, 90)), 1),
                    f"{side}_robot_near0_pct": round(100 * float((robot < 2).mean()), 1),
                    f"{side}_robot_minus_human_mean": round(float((robot - human).mean()), 1)}
        rows.append(row)
np.savez_compressed(out / "elbow_series.npz", **series)
with open(out / "elbow_stats.csv", "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
for r in rows:
    print(r["clip"], *(r[k] for k in r if k != "clip"))
