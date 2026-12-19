"""Per-clip check of the issues the user flagged before, and the training filter.
Reads elbow/elbow_stats.csv, seed_audit_grounded.json, human_spine.json, torso_pitch.json, audit50.json,
stretch_factors.csv and motions50/. Writes qa_report.csv and qa.json (excluded clips with reasons).
Thresholds are set from the approved 83-clip set (20261206-040000-velocity-upright-walk-combined):
waist joint per-frame accel max there 0.075 rad, knee snaps up to 8, robot torso lean 2-7 deg.
Added for Kimodo clips (2026-12-19): exclude when the robot elbow stays >30 deg below min(human, 125 deg) for >=0.3 s
(IK flip); warn (not exclude) on uneven stride rhythm (hip-pitch peak interval CV > 0.2) or a hip swing that shrinks
below 60 % in the clip's second half.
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

ELBOW_LIMIT = 125.0  # F26 elbow range (deg); a human elbow bent past this cannot be matched
series = dict(np.load(run / "elbow/elbow_series.npz")) if (run / "elbow/elbow_series.npz").is_file() else {}


def longest_run(mask):
    best = cur = 0
    for m in mask:
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return best


def arm_drop(clip):
    """Longest stretch (s, 30 Hz seed frames) where the robot elbow is >30 deg below what it could reach of the human
    elbow. Added after Kimodo jogs: the IK flipped to a shoulder-yaw solution and the elbow fell 120 -> 70 deg."""
    worst = {}
    for side in ("left", "right"):
        h, r = series.get(f"{clip}/{side}/human"), series.get(f"{clip}/{side}/robot")
        if h is None or r is None or not len(h):
            continue
        worst[side] = longest_run(r < np.minimum(h, ELBOW_LIMIT) - 30) / 30.0
    return worst


def rhythm(joint_pos, names):
    """Gait rhythm from the hip pitch joints (no FK needed): stride-interval CV from same-leg swing peaks, and how much
    the hip swing amplitude shrinks in the second half of the clip (a run decaying into a shuffle)."""
    out = {}
    for side in ("left", "right"):
        j = f"{side}_hip_pitch_joint"
        if j not in names or len(joint_pos) < 100:
            continue
        x = joint_pos[:, names.index(j)]
        x = np.convolve(x - x.mean(), np.ones(5) / 5, mode="same")
        amp = np.percentile(x, 95) - np.percentile(x, 5)
        peaks = [i for i in range(1, len(x) - 1) if x[i] >= x[i - 1] and x[i] > x[i + 1] and x[i] > 0.25 * amp]
        merged = []
        for i in peaks:  # one peak per stride: drop peaks closer than 0.25 s
            if merged and i - merged[-1] < 12:
                if x[i] > x[merged[-1]]:
                    merged[-1] = i
            else:
                merged.append(i)
        iv = np.diff(merged) / 50.0
        half = len(x) // 2
        a1 = np.percentile(x[:half], 95) - np.percentile(x[:half], 5)
        a2 = np.percentile(x[half:], 95) - np.percentile(x[half:], 5)
        out[side] = {"cv": float(iv.std() / iv.mean()) if len(iv) >= 3 else 0.0, "amp_ratio": float(a2 / a1) if a1 > 1e-6 else 1.0}
    return out


rows, excluded, warnings = [], {}, {}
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
    drop = arm_drop(clip)
    dropped = [f"{sd} {t:.1f}s" for sd, t in drop.items() if t >= 0.3]
    if dropped: reasons.append("elbow drop vs human " + ", ".join(dropped))
    rh = rhythm(z["joint_pos"], names)
    warn = []
    cv = max((v["cv"] for v in rh.values()), default=0.0)
    amp = min((v["amp_ratio"] for v in rh.values()), default=1.0)
    if cv > 0.2: warn.append(f"uneven stride rhythm (CV {cv:.2f})")
    if amp < 0.6: warn.append(f"hip swing shrinks to {amp:.0%} in 2nd half")
    if warn: warnings[clip] = warn
    if reasons: excluded[clip] = reasons
    rows.append({"clip": clip, "seconds": round(len(z["joint_pos"]) / 50, 1), "stretch": factor.get(clip, 1.),
                 "elbow_L_human_robot": f"{e['left_human_p50']}/{e['left_robot_p50']}",
                 "elbow_R_human_robot": f"{e['right_human_p50']}/{e['right_robot_p50']}",
                 "knee_snaps": snaps, "torso_robot_deg": round(robot[clip], 1), "torso_human_deg": human[clip]["mean"],
                 "waist_accel_max": round(waist, 3),
                 "elbow_drop_s": round(max(drop.values(), default=0.0), 2), "stride_cv": round(cv, 3),
                 "hip_swing_2nd_half": round(amp, 2), "warnings": "; ".join(warn), "excluded": "; ".join(reasons)})
with open(run / "qa_report.csv", "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
json.dump({"clips": len(rows), "kept": len(rows) - len(excluded), "excluded": excluded, "warnings": warnings},
          open(run / "qa.json", "w"), indent=1)
print(f"{len(rows)} clips, kept {len(rows) - len(excluded)}, excluded {len(excluded)}")
for c, r in excluded.items():
    print(c, "|", "; ".join(r))
for c, r in warnings.items():
    print(c, "| warning:", "; ".join(r))
