"""Torso fix test: same as retarget_elbowfix.py, plus a stronger torso (Spine2 -> torso_roll_link) orientation
weight from the env var TORSO_R_WEIGHT (default 3.974 = unchanged), so hand/forearm position targets cannot pull
the torso forward. Original docstring follows.

planner-v10/retarget.py SOMA stage with the camdm knee fixes (as in 20261206-005000-soma-kneefix) PLUS an
elbow calibration fix.

Cause: setup_soma calibrates SOMA against the robot at q = 0 (arms hanging straight), but SOMA's neutral
pose (soma_zero_frame0.bvh) has the forearms pointing forward at ~87 deg elbow flexion. The stored
offsets therefore map an 87 deg human elbow to a straight robot elbow, so the robot elbow ends up at
roughly human flexion - 87 deg, clamped at 0 (walking: always straight; jogging: ~30 deg instead of ~110).
Fix: before computing the offsets, pose each robot arm (shoulder pitch/roll/yaw, elbow) so its upper arm
and forearm directions match the SOMA neutral pose (same idea as soma-v10/retarget_lafan.robot_reference,
which does this for the LAFAN T-pose), and store that pose as reference_joint_q.
Shared code is untouched; setup_soma is patched in memory. Run with soma-v10/umr-v10/runtime.sh,
same arguments as retarget.py (use --stage inputs).
"""
import inspect
import os
import sys
from pathlib import Path

# Kimodo_Supermimic copy: HR2 location from F26_HR2 (set by f26_backend), else the original default.
PROJECT = Path(os.environ.get("F26_HR2") or Path.home() / "Documents/ChatGPT/Humanoid Retargeting 2")
sys.path.insert(0, str(PROJECT / "planner-v10"))
import retarget as R  # noqa: E402

source = inspect.getsource(R.setup_soma)
old_config = 'config = json.loads((SOMA / "ik-optimizer-collision/candidate_preset.json").read_text())'
old_stage = "        staged_xml.replace(xml)\n"
old_fk = "    newton.eval_fk(model, model.joint_q, model.joint_qd, state)\n"
old_ref = '"reference_joint_q": list(builder.joint_q)'
for old in (old_config, old_stage, old_fk, old_ref):
    assert old in source, f"retarget.setup_soma changed; re-check this patch: {old!r}"
source = source.replace(old_config, 'config = json.loads((ROOT / "camdm-v10/soma_config.json").read_text()); '
                        'config["ik_match_table"]["Spine2"]["r_weight"] = float(__import__("os").environ.get("TORSO_R_WEIGHT", "3.974"))')
source = source.replace(old_stage, """        import xml.etree.ElementTree as ET
        tree = ET.parse(staged_xml)
        for joint in tree.getroot().iter("joint"):
            if joint.get("name", "").endswith("_knee_joint"):
                upper = ranges[joint.get("name")][1]
                ranges[joint.get("name")] = (np.radians(3.0), upper)
                joint.set("range", f"{np.radians(3.0)} {upper}")
        tree.write(staged_xml, encoding="utf-8")
        staged_xml.replace(xml)
""")
source = source.replace(old_fk, """    q_ref = fit_arms_to_neutral(builder, model, state, ranges, neutral_names, neutral_xyz)
    newton.eval_fk(model, wp.array(q_ref, dtype=wp.float32), model.joint_qd, state)
""")
source = source.replace(old_ref, '"reference_joint_q": [float(v) for v in q_ref]')


def fit_arms_to_neutral(builder, model, state, ranges, neutral_names, neutral_xyz):
    np, newton, wp, UPRIGHT = R.np, R.newton, R.wp, R.UPRIGHT
    from scipy.optimize import least_squares
    human = UPRIGHT.apply(neutral_xyz)
    body = {label.rsplit("/", 1)[-1]: i for i, label in enumerate(builder.body_label)}
    qidx = {label.rsplit("/", 1)[-1]: builder.joint_q_start[i] for i, label in enumerate(builder.joint_label)}
    q = np.asarray(builder.joint_q, dtype=np.float32).copy()

    def poses():
        newton.eval_fk(model, wp.array(q, dtype=wp.float32), model.joint_qd, state)
        return state.body_q.numpy()

    for side in ("left", "right"):
        S = side.capitalize()
        want = [human[neutral_names.index(S + b)] - human[neutral_names.index(S + a)]
                for a, b in (("Arm", "ForeArm"), ("ForeArm", "Hand"))]
        want = [w / np.linalg.norm(w) for w in want]
        names = [f"{side}_{j}_joint" for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")]
        idx = [qidx[n] for n in names]
        lo, hi = np.asarray([ranges[n] for n in names]).T
        ids = [body[f"{side}_{j}_link"] for j in ("shoulder_yaw", "elbow", "wrist")]

        def error(values):
            q[idx] = values
            seg = np.diff(poses()[ids, :3], axis=0)
            seg /= np.linalg.norm(seg, axis=1, keepdims=True)
            return np.r_[(seg - np.asarray(want)).ravel(), values * 1e-4]

        fit = least_squares(error, np.clip(np.zeros(4), lo + 1e-5, hi - 1e-5), bounds=(lo, hi), diff_step=1e-3)
        q[idx] = fit.x
        print(f"{side} arm reference q (deg):", np.degrees(fit.x).round(1).tolist(),
              "direction error:", float(np.abs(fit.fun[:6]).max().round(3)), flush=True)
    return q


R.__dict__["fit_arms_to_neutral"] = fit_arms_to_neutral
exec(compile(source, R.__file__, "exec"), R.__dict__)
R.main()
