#!/usr/bin/env python3
"""Kimodo style references for the F26 velocity policy: the same three outputs the original builders made
(supermimic_gui runs/20261206-215000-style-cycles: cycle_candidates.py, build_style_bins_retimed.py and
20261206-224500-style-reference-clips: build_style_refs.py), from retargeted Kimodo clips instead of BONES/HOLD.

Per 0.2 m/s bin (0.2 .. top bin) one steady gait cycle is picked (left touchdown to left touchdown; stance = sole < 2.5 cm
above its low 5 % and < 0.35 m/s; steady = speed range <= 0.15, |lateral| <= 0.2, |yaw| <= 0.3, 30-90 frames), up to
3 contiguous steady cycles are kept, time-scaled to the exact bin speed and mirrored. Picking rule per bin: clips of
that bin's pool that passed QA, then nearest measured speed, then lowest stride CV + posture distance to the old
reference ranges. selection.json records every pick; pass it back with --selection to override picks.

Outputs in OUT: bins_retimed/<bin>.npz, style_cycles.json (train_velocity.py --style-cycles), targets.json
(--gait-targets: per_bin_raw + smoothed), motions50/style_<bin>[_mirror].npz (10 s looped reference clips with
velocity_command (bin, 0, 0)), selection.json.

  python f26_style_refs.py OUT --hr2 HR2 --npz-root Data/robot_data/humanoid_v10_f26/npz \
      --pool 0.2-1.4=kimodo/ref_walk_straight --pool 1.6=kimodo/ref_run_v3      (SuperMimic python)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("out", type=Path)
p.add_argument("--hr2", type=Path, required=True)
p.add_argument("--npz-root", type=Path, required=True, help="Data/robot_data/humanoid_v10_f26/npz")
p.add_argument("--pool", action="append", required=True,
               help="BINS=REL_DIR, BINS = 0.2-1.4 or 1.6; REL_DIR is a folder under --npz-root")
p.add_argument("--top", type=float, default=1.6, help="highest bin (train_velocity needs bins up to ceil(max_speed/0.2)*0.2)")
p.add_argument("--selection", type=Path, help="selection.json from an earlier run: use these picks instead")
p.add_argument("--seconds", type=float, default=10.)
a = p.parse_args()

sys.path.insert(0, str(a.hr2 / "supermimic-v10"))
import mujoco  # noqa: E402
from f26 import PASSIVE_DYNAMICS, SLOTS, build_spec  # noqa: E402

BINS = [round(.2 * k, 1) for k in range(1, round(a.top / .2) + 1)]
WALK = dict(elbow=(-39, -24), knee=(38, 45), torso=(4, 10))  # old walking reference ranges (deg)
RUN = dict(elbow=(-124, -100), knee=(43, 53), torso=(6, 10))  # old jog reference ranges (deg)
model = build_spec((a.hr2 / "soma-v10/umr-v10/v10.xml").resolve(), locomotion=True).compile()
data = mujoco.MjData(model)
hj = [i for i in range(model.njnt) if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE]
names = [model.joint(i).name for i in hj]; qadr = [model.jnt_qposadr[i] for i in hj]
feet = [model.geom(n).id for n in ("left_ankle_roll_link_collision", "right_ankle_roll_link_collision")]
ankles = [model.body(n).id for n in ("left_ankle_roll_link", "right_ankle_roll_link")]
pelvis = model.body("pelvis_link").id
limits = np.asarray(PASSIVE_DYNAMICS)[:, 2]; slot_idx = [names.index(n) for n in SLOTS]
swap = [names.index(n.replace("left_", "TMP").replace("right_", "left_").replace("TMP", "right_")) for n in names]
data.qpos[3] = 1; mujoco.mj_kinematics(model, data)
axes = data.xaxis[hj] * [1, -1, 1]
sign = np.array([-float(axes[swap[k]] @ data.xaxis[hj[k]]) for k in range(len(hj))])
assert np.allclose(np.abs(sign), 1, atol=1e-3), "joint axes are not mirror-symmetric"
sign = np.round(sign)
mirror = lambda x: x[:, swap] * sign  # noqa: E731
assert np.allclose(mirror(mirror(np.ones((1, len(names))) * .1)), .1)
data.qpos[:] = model.qpos0; data.qpos[2], data.qpos[3] = .704, 1; mujoco.mj_kinematics(model, data)
REST_ANKLE_Z = float(data.xpos[ankles, 2].mean())
limited = np.array([bool(model.jnt_limited[i]) for i in hj]); rng = np.array([model.jnt_range[i] for i in hj])


def clip_data(path):
    z = np.load(path); o = [list(z["joint_names"]).index(k) for k in names]
    q, v, cmd = z["joint_pos"][:, o], z["joint_vel"][:, o], z["velocity_command"]; fz, fx, az = [], [], []
    for rp, rq, jq in zip(z["root_pos_w"], z["root_quat_w"], q):
        data.qpos[:3], data.qpos[3:7] = rp, rq; data.qpos[qadr] = jq; mujoco.mj_kinematics(model, data)
        f = data.xmat[pelvis].reshape(3, 3)[:, 0].copy(); f[2] = 0; f /= np.linalg.norm(f)
        fz.append(data.geom_xpos[feet].copy()); fx.append(data.xpos[ankles] @ f); az.append(data.xpos[ankles, 2].copy())
    fz = np.array(fz); h = fz[:, :, 2] - np.percentile(fz[:, :, 2], 5, axis=0)
    sp = np.linalg.norm(np.gradient(fz[:, :, :2], 1 / 50, axis=0), axis=-1)
    st = (h < .025) & (sp < .35)
    return dict(q=q, v=v, cmd=cmd, fx=np.array(fx), st=st, az=np.array(az) - REST_ANKLE_Z, z=z)


def steady(cmd, s, e):
    return 30 <= e - s <= 90 and abs(cmd[s:e, 1]).max() <= .2 and abs(cmd[s:e, 2]).max() <= .3 and np.ptp(cmd[s:e, 0]) <= .15


def touchdowns(st):
    return list(np.flatnonzero(np.diff(st[:, 0].astype(int)) == 1) + 1)


def posture(q):
    el = float(np.degrees(q[:, [names.index("left_elbow_joint"), names.index("right_elbow_joint")]]).mean())
    kn = float(np.degrees(q[:, [names.index("left_knee_joint"), names.index("right_knee_joint")]]).mean())
    return dict(elbow=el, knee=kn, torso=float(np.degrees(q[:, names.index("torso_pitch_joint")]).mean()))


def distance(post, ref):
    return sum(max(lo - post[k], post[k] - hi, 0) / ((hi - lo) / 2) for k, (lo, hi) in ref.items())


def pools():
    out = {}
    for spec in a.pool:
        bins, rel = spec.split("=")
        lo, hi = (float(x) for x in bins.split("-")) if "-" in bins else (float(bins),) * 2
        for b in BINS:
            if lo - 1e-6 <= b <= hi + 1e-6:
                out[b] = rel
    missing = [b for b in BINS if b not in out]
    assert not missing, f"no --pool for bins {missing}"
    return out


def candidates(rel, qa):
    """Per clip in the pool: the steady cycle nearest the clip middle, its speed, stride CV and posture distance."""
    res = []
    for path in sorted((a.npz_root / rel).glob("*.npz")):
        key = f"{rel}/{path.stem}"
        if qa.get(key, {}).get("qa_ok") is not True:
            continue
        d = clip_data(path); td = touchdowns(d["st"])
        cyc = [(s, e) for s, e in zip(td, td[1:]) if steady(d["cmd"], s, e)]
        if not cyc:
            continue
        mid = len(d["q"]) / 2; s, e = min(cyc, key=lambda c: abs((c[0] + c[1]) / 2 - mid))
        lengths = np.diff(td); cv = float(lengths.std() / lengths.mean()) if len(lengths) > 2 else 1.
        style = RUN if posture(d["q"])["elbow"] < -80 else WALK
        res.append(dict(clip=str(path), rel=key, start=int(s), end=int(e), speed=round(float(d["cmd"][s:e, 0].mean()), 3),
                        cv=round(cv, 3), posture={k: round(v, 1) for k, v in posture(d["q"]).items()},
                        dist=round(distance(posture(d["q"]), style), 2)))
    return res


qa = json.loads((a.npz_root.parent / "retarget_methods.json").read_text())
if a.selection:
    sel = {float(k): v for k, v in json.loads(a.selection.read_text())["picks"].items()}
    assert sorted(sel) == BINS, f"--selection must pick bins {BINS}"
else:
    sel, cache = {}, {}
    for b, rel in pools().items():
        cache.setdefault(rel, candidates(rel, qa))
        cands = cache[rel]
        assert cands, f"no QA-pass clip with a steady cycle in {rel}"
        sel[b] = min(cands, key=lambda c: (round(abs(c["speed"] - b) / .05), c["cv"] + c["dist"]))

a.out.mkdir(parents=True, exist_ok=True); (a.out / "bins_retimed").mkdir(exist_ok=True)
out_bins, targets = [], {}
for b in BINS:
    pick = sel[b]; d = clip_data(pick["clip"]); q, v, cmd, st = d["q"], d["v"], d["cmd"], d["st"]
    td = touchdowns(st); n0 = pick["end"] - pick["start"]; k = td.index(pick["start"])
    assert td[k + 1] == pick["end"], "pick is not one touchdown-to-touchdown cycle"
    ok = lambda s, e: abs((e - s) - n0) <= .15 * n0 and steady(cmd, s, e)  # noqa: E731
    cycles = [(pick["start"], pick["end"])]; lo, hi = k, k + 1
    for _ in range(2):  # grow one contiguous run of steady cycles, nearest side first, at most 3 (as the old builder)
        if hi + 1 < len(td) and ok(td[hi], td[hi + 1]):
            cycles.append((td[hi], td[hi + 1])); hi += 1
        elif lo >= 1 and ok(td[lo - 1], td[lo]):
            cycles.append((td[lo - 1], td[lo])); lo -= 1
    cycles.sort()
    seg = np.concatenate([np.arange(s, e) for s, e in cycles])
    scale = b / float(cmd[seg, 0].mean())  # time scale so the cycles run at the bin speed
    t = np.arange(len(seg)); tn = np.arange(0, len(seg) - 1, scale)
    Q = np.stack([np.interp(tn, t, q[seg, j]) for j in range(q.shape[1])], -1)
    V = np.stack([np.interp(tn, t, v[seg, j]) for j in range(v.shape[1])], -1) * scale
    QQ, VV = np.concatenate([Q, mirror(Q)]), np.concatenate([V, mirror(V)])
    ratio = float((np.abs(VV[:, slot_idx]) / limits).max())
    np.savez(a.out / "bins_retimed" / f"{b}.npz", joint_pos=QQ.astype(np.float32), joint_vel=VV.astype(np.float32),
             joint_names=np.asarray(names), source=pick["clip"], cycles=np.asarray(cycles), time_scale=scale)
    out_bins.append({"bin": b, "clip": f"bins_retimed/{b}.npz", "start": 0, "end": len(QQ)})
    swing = ~st[seg]
    spacing = [np.abs(d["fx"][s:e, 0] - d["fx"][s:e, 1]).max() for s, e in cycles]
    targets[str(b)] = {"source": pick["clip"], "cycles": [list(map(int, c)) for c in cycles], "frames_with_mirror": len(QQ),
                       "clip_speed": round(float(cmd[seg, 0].mean()) * scale, 3), "time_scale": round(scale, 3),
                       "swing_foot_height_cm": round(float(100 * np.percentile(d["az"][seg][swing], 95)), 1),
                       "step_spacing_m": round(float(np.mean(spacing)), 3), "joint_speed_ratio_max": round(ratio, 3),
                       "touchdown_interval_s": round(float(np.mean([(e - s) for s, e in cycles])) / 50 / scale, 2)}
    print(b, pick["rel"] if "rel" in pick else pick["clip"], targets[str(b)], flush=True)


def isotonic(y):  # pool-adjacent-violators, non-decreasing
    blocks = [[v, 1] for v in y]; i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            v = (blocks[i][0] * blocks[i][1] + blocks[i + 1][0] * blocks[i + 1][1]) / (blocks[i][1] + blocks[i + 1][1])
            blocks[i] = [v, blocks[i][1] + blocks[i + 1][1]]; del blocks[i + 1]; i = max(i - 1, 0)
        else:
            i += 1
    return [v for v, n in blocks for _ in range(n)]


assert isotonic([1, 3, 2, 4]) == [1, 2.5, 2.5, 4]
keys = list(targets)
spacing = isotonic([targets[k]["step_spacing_m"] for k in keys])
height = isotonic([targets[k]["swing_foot_height_cm"] for k in keys])
for i in range(1, len(height)):
    height[i] = min(height[i], height[i - 1] + 3.)
smooth = {"speeds": [float(k) for k in keys], "step_spacing_m": [round(x, 3) for x in spacing],
          "swing_height_m": [round(x / 100, 3) for x in height],
          "touchdown_interval_s": [targets[k]["touchdown_interval_s"] for k in keys], "rest_ankle_z": round(REST_ANKLE_Z, 4)}
(a.out / "style_cycles.json").write_text(json.dumps({"note": "Kimodo picks retimed to bin speeds (f26_style_refs.py)",
                                                    "bins": out_bins}, indent=1) + "\n")
(a.out / "targets.json").write_text(json.dumps({"per_bin_raw": targets, "smoothed": smooth}, indent=1) + "\n")
(a.out / "selection.json").write_text(json.dumps({"picks": {str(b): sel[b] for b in BINS}}, indent=1) + "\n")


# ---- 10 s looped reference clips (build_style_refs.py) -------------------------------------------------------------
def quat_to_euler(q):  # wxyz -> roll, pitch, yaw (ZYX)
    w, x, y, z = q.T
    return np.stack([np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)), np.arcsin(np.clip(2 * (w * y - z * x), -1, 1)),
                     np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))], -1)


def euler_to_quat(e):
    r, p_, y = (e[:, k] / 2 for k in range(3))
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p_), np.sin(p_), np.cos(y), np.sin(y)
    return np.stack([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
                     cr * cp * sy - sr * sp * cy], -1)


def close_loop(x):  # add a linear ramp so x[n] (one step past the end, extrapolated) equals x[0]
    n = len(x); nxt = x[-1] + (x[-1] - x[-2])
    return x + np.linspace(0, 1, n, endpoint=False)[:, None] * (x[0] - nxt)


def build(b):
    z = np.load(a.out / "bins_retimed" / f"{b}.npz"); half = len(z["joint_pos"]) // 2
    q = z["joint_pos"][:half].astype(float); scale = float(z["time_scale"])
    src = np.load(targets[str(b)]["source"])
    seg = np.concatenate([np.arange(s, e) for s, e in targets[str(b)]["cycles"]])
    t = np.arange(len(seg)); tn = np.arange(0, len(seg) - 1, scale)[:half]
    pos = np.stack([np.interp(tn, t, src["root_pos_w"][seg, k]) for k in range(3)], -1)
    eul = np.unwrap(quat_to_euler(src["root_quat_w"][seg]), axis=0)
    eul = np.stack([np.interp(tn, t, eul[:, k]) for k in range(3)], -1)
    dd = pos[-1, :2] - pos[0, :2]; head = np.arctan2(dd[1], dd[0]); c, s_ = np.cos(-head), np.sin(-head)
    xy = (pos[:, :2] - pos[0, :2]) @ np.array([[c, -s_], [s_, c]]).T
    eul[:, 2] -= head
    step_x = xy[-1, 0] + (xy[-1, 0] - xy[-2, 0])
    lat = close_loop(xy[:, 1:2])[:, 0]; zz = close_loop(pos[:, 2:3])[:, 0]
    eul = close_loop(eul); q = close_loop(q)
    reps = int(np.ceil(a.seconds * 50 / half))
    Q = np.tile(q, (reps, 1)); X = np.concatenate([xy[:, 0] + k * step_x for k in range(reps)])
    root = np.stack([X, np.tile(lat, reps), np.tile(zz, reps)], -1)
    return Q, root, euler_to_quat(np.tile(eul, (reps, 1)))


def finish(Q, root, quat, name, speed):
    Q = np.where(limited, np.clip(Q, rng[:, 0], rng[:, 1]), Q)
    lo = np.inf
    for pp, r, jq in zip(root, quat, Q):  # ground: lowest sole point over the clip at z = 0
        data.qpos[:3], data.qpos[3:7] = pp, r; data.qpos[qadr] = jq; mujoco.mj_kinematics(model, data)
        for g in feet:
            lo = min(lo, float((data.geom_xpos[g] - np.abs(data.geom_xmat[g].reshape(3, 3)) @ model.geom_size[g])[2]))
    root = root.copy(); root[:, 2] -= lo
    jv = np.gradient(Q, 1 / 50, axis=0); lv = np.gradient(root, 1 / 50, axis=0)
    e = np.unwrap(quat_to_euler(quat), axis=0); av = np.zeros_like(lv); av[:, 2] = np.gradient(e[:, 2], 1 / 50)
    np.savez(a.out / "motions50" / f"{name}.npz", joint_pos=Q.astype(np.float32), joint_vel=jv.astype(np.float32),
             root_pos_w=root.astype(np.float32), root_quat_w=quat.astype(np.float32), root_lin_vel_w=lv.astype(np.float32),
             root_ang_vel_w=av.astype(np.float32), velocity_command=np.tile([speed, 0., 0.], (len(Q), 1)).astype(np.float32),
             joint_names=np.asarray(names), fps=np.float32(50), duration_scale=np.float32(1.))
    return float(lv[:, 0].mean())


(a.out / "motions50").mkdir(exist_ok=True)
for b in BINS:
    Q, root, quat = build(b)
    v = finish(Q, root, quat, f"style_{b}", b)
    vm = finish(Q[:, swap] * sign, root * [1, -1, 1], quat * [1, -1, 1, -1], f"style_{b}_mirror", b)
    print(f"style_{b}: {len(Q)} frames ({len(Q) / 50:.1f} s), root speed {v:.3f}/{vm:.3f} m/s, "
          f"max joint step {np.degrees(np.abs(np.diff(Q, axis=0))).max():.1f} deg", flush=True)
print(f"done: {a.out}")
