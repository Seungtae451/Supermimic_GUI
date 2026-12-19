"""Per-clip check of the issues the user flagged before, and the training filter.
Reads elbow/elbow_stats.csv, seed_audit_grounded.json, human_spine.json, torso_pitch.json, audit50.json,
stretch_factors.csv and motions50/. Writes qa_report.csv and qa.json (excluded clips with reasons).
Thresholds are set from the approved 83-clip set (20261206-040000-velocity-upright-walk-combined):
waist joint per-frame accel max there 0.075 rad, knee snaps up to 8, robot torso lean 2-7 deg.
Usage (project .venv): qa.py RUN"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

run = Path(sys.argv[1])
WAIST = ("torso_yaw_joint", "torso_pitch_joint", "torso_roll_joint")
elbow = {r["clip"]: r for r in csv.DictReader(open(run / "elbow/elbow_stats.csv"))}
knees = json.load(open(run / "seed_audit_grounded.json"))["reports"]
human = json.load(open(run / "human_spine.json"))
robot = {k.split("/")[-1]: v for k, v in json.load(open(run / "torso_pitch.json")).items()}
audit = {c["clip"]: c for c in json.load(open(run / "audit50.json"))["clips"]}
factor = {r["clip"]: float(r["factor"]) for r in csv.DictReader(open(run / "stretch_factors.csv"))}

rows, excluded = [], {}
for clip in sorted(audit):
    z = np.load(run / "motions50" / f"{clip}.npz")
    names = z["joint_names"].tolist()
    accel = np.abs(np.diff(z["joint_pos"], 2, axis=0))
    waist = float(accel[:, [names.index(n) for n in WAIST]].max()) if len(accel) else 0.
    e, k, a = elbow[clip], knees[clip], audit[clip]
    under = [s for s in ("left", "right") if float(e[f"{s}_human_p50"]) >= 30 and float(e[f"{s}_robot_minus_human_mean"]) < -20]
    snaps = k["knee_snaps"]["left"] + k["knee_snaps"]["right"]
    lean = robot[clip] - human[clip]["mean"]
    reasons = []
    if under: reasons.append("elbow under-bent " + "+".join(under))
    if snaps > 8: reasons.append(f"knee snaps {snaps}")
    if lean > 8: reasons.append(f"torso lean +{lean:.1f} deg vs human")
    if waist > 0.1: reasons.append(f"waist jump {waist:.3f} rad/frame^2")
    if a["frames_exceeding_penetration_tolerance"] or a["joint_limit_violations"] or a["joint_speed_excursions"]:
        reasons.append("penetration/limit/speed audit")
    if factor.get(clip, 1.) > 2: reasons.append(f"needs {factor[clip]}x slow-down")
    if reasons: excluded[clip] = reasons
    rows.append({"clip": clip, "seconds": round(len(z["joint_pos"]) / 50, 1), "stretch": factor.get(clip, 1.),
                 "elbow_L_human_robot": f"{e['left_human_p50']}/{e['left_robot_p50']}",
                 "elbow_R_human_robot": f"{e['right_human_p50']}/{e['right_robot_p50']}",
                 "knee_snaps": snaps, "torso_robot_deg": round(robot[clip], 1), "torso_human_deg": human[clip]["mean"],
                 "waist_accel_max": round(waist, 3), "excluded": "; ".join(reasons)})
with open(run / "qa_report.csv", "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
json.dump({"clips": len(rows), "kept": len(rows) - len(excluded), "excluded": excluded}, open(run / "qa.json", "w"), indent=1)
print(f"{len(rows)} clips, kept {len(rows) - len(excluded)}, excluded {len(excluded)}")
for c, r in excluded.items():
    print(c, "|", "; ".join(r))
