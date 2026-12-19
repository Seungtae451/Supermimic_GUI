#!/usr/bin/env python3
"""Batch text -> SOMA BVH with NVIDIA Kimodo at chosen speeds and turn rates, for the SuperMimic GUI.

Runs inside kimodo/.venv. The Kimodo model (and its 8B text encoder) is loaded once, then every job in the spec is
generated with a dense root path constraint (Kimodo "root2d": smoothed root [x, z] plus heading [cos, sin] on every
frame) built from a target forward speed (m/s) and yaw rate (rad/s, + = turn left). This is how one walking/running
style prompt is turned into clips that cover a speed range, instead of hoping that words like "slowly" land on a
speed. `speed` is the robot speed; the path uses `path_speed` = speed / soma_scale (the GUI fills it in), because
SOMA retargeting shrinks the human root motion by soma_scale (0.703 for F26). With `trim_start` (s), that much is
generated in front of `duration` and cut from the saved BVH, so the clip has no stand-to-speed ramp.

    kimodo/.venv/bin/python supermimic_gui/tools/kimodo_batch.py --spec runs/kimodo/walk_set/spec.json

spec.json:
    {"model": "kimodo-soma-rp", "steps": 100, "postprocess": true, "out_dir": ".../Data/human_soma_data/kimodo/walk_set",
     "work_dir": ".../runs/kimodo/walk_set", "batch": "walk_set",
     "jobs": [{"name": "walk_v0.8_w+0.00", "prompt": "A person walks forward.", "duration": 6.0, "speed": 0.8,
               "yaw_rate": 0.0, "ramp": 1.0, "num_samples": 2, "seed": 1, "style": "walk"}, ...]}

Kimodo conventions (docs/source/user_guide/constraints.md): Y-up, meters, the root starts at (x, z) = (0, 0) facing +Z,
heading angle theta has facing direction (sin theta, cos theta) on the XZ plane and is stored as [cos, sin]; a
positive theta rotates +Z toward +X, i.e. counter-clockwise seen from above, so a positive yaw rate turns left.
"""
import argparse
import datetime as dt
import json
import math
import os
import sys
import traceback
from pathlib import Path


def root_path(speed, yaw_rate, n_frames, fps, ramp):
    """Smoothed root [x, z] and heading [cos, sin] per frame for a constant-speed, constant-turn-rate path.

    Speed and turn rate rise from 0 with a smoothstep over the first `ramp` seconds, so a clip starts from a
    standing body instead of mid-stride at full speed."""
    xz, head = [], []
    x = z = th = 0.0
    dt_ = 1.0 / fps
    for i in range(n_frames):
        t = i * dt_
        s = 1.0 if ramp <= 0 else min(1.0, t / ramp)
        k = s * s * (3 - 2 * s)
        xz.append([x, z])
        head.append([math.cos(th), math.sin(th)])
        th += yaw_rate * k * dt_
        x += speed * k * math.sin(th) * dt_
        z += speed * k * math.cos(th) * dt_
    return xz, head


def fail(msg, code=2):
    print(f"[KIMODO] ERROR: {msg}", flush=True)
    sys.exit(code)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--spec", required=True)
    p.add_argument("--text-encoder-cpu", action="store_true")
    a = p.parse_args()
    spec = json.loads(Path(a.spec).read_text(encoding="utf-8"))
    jobs = spec["jobs"]
    if not jobs:
        fail("The batch has no jobs.")
    if "soma" not in spec.get("model", "kimodo-soma-rp"):
        fail("Only SOMA models write BVH for retargeting (kimodo-soma-rp / kimodo-soma-seed).")
    os.environ.setdefault("TEXT_ENCODER_MODE", "local")
    if a.text_encoder_cpu:
        os.environ["TEXT_ENCODER_DEVICE"] = "cpu"

    from huggingface_hub import get_token
    if not get_token():
        fail("No Hugging Face token. Save one in the GUI (Kimodo tab).")

    import torch
    from kimodo import load_model
    from kimodo.constraints import load_constraints_lst
    from kimodo.exports.bvh import save_motion_bvh
    from kimodo.skeleton import SOMASkeleton30, global_rots_to_local_rots
    from kimodo.tools import seed_everything

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model, resolved = load_model(spec.get("model", "kimodo-soma-rp"), device=device, default_family="Kimodo",
                                 return_resolved_name=True)
    fps = float(model.fps)
    skel = model.skeleton
    out_skel = skel.somaskel77.to(device) if isinstance(skel, SOMASkeleton30) else skel
    print(f"[KIMODO] loaded {resolved} on {device}, {fps:g} fps, {len(jobs)} job(s)", flush=True)

    out = Path(spec["out_dir"])
    work = Path(spec["work_dir"])
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    saved = failed = 0
    for j, job in enumerate(jobs, 1):
        name = job["name"]
        trim = int(round(float(job.get("trim_start", 0.0)) * fps))  # start-up frames generated, then cut off
        n_frames = int(round(float(job["duration"]) * fps)) + trim
        speed, yaw = float(job.get("speed", 0.0)), float(job.get("yaw_rate", 0.0))
        path_speed = float(job.get("path_speed", speed))  # human speed; the retargeter scales it to `speed`
        print(f"[{j}/{len(jobs)}] {name}: '{job['prompt']}' {job['duration']} s, v={speed:.2f} m/s, "
              f"yaw={yaw:+.2f} rad/s (human path {path_speed:.2f} m/s), x{job.get('num_samples', 1)}", flush=True)
        try:
            xz, head = root_path(path_speed, yaw, n_frames, fps, float(job.get("ramp", 1.0)))
            cons = [{"type": "root2d", "frame_indices": list(range(n_frames)), "smooth_root_2d": xz,
                     "global_root_heading": head}]
            (work / f"{name}_constraints.json").write_text(json.dumps(cons), encoding="utf-8")
            constraint_lst = load_constraints_lst(cons, skel)
            if job.get("seed") is not None:
                seed_everything(int(job["seed"]))
            texts = [t.strip() + "." for t in job["prompt"].split(".") if t.strip()]
            frames = [n_frames // len(texts)] * len(texts)
            frames[-1] += n_frames - sum(frames)
            res = model(texts, frames, constraint_lst=constraint_lst, num_denoising_steps=int(spec.get("steps", 100)),
                        num_samples=int(job.get("num_samples", 1)), multi_prompt=True, num_transition_frames=5,
                        post_processing=bool(spec.get("postprocess", True)), return_numpy=True)
            n = int(res["posed_joints"].shape[0])
            for i in range(n):
                stem = f"{name}_{i:02d}"
                joints = torch.from_numpy(res["posed_joints"][i]).to(device)
                rots = torch.from_numpy(res["global_rot_mats"][i]).to(device)
                local = global_rots_to_local_rots(rots, out_skel)
                # keep only the steady part: the stand-to-speed ramp (and the rhythm wobble right after it) is cut
                save_motion_bvh(str(out / f"{stem}.bvh"), local[trim:], joints[trim:, out_skel.root_idx, :],
                                skeleton=out_skel, fps=fps)
                root = res["posed_joints"][i][trim:, out_skel.root_idx, :]
                dist = float(((root[-1, [0, 2]] - root[0, [0, 2]]) ** 2).sum() ** 0.5)
                record = {"generator": "NVIDIA Kimodo", "model": resolved, "prompt": job["prompt"],
                          "duration": job["duration"], "seed": job.get("seed"), "sample": i,
                          "diffusion_steps": int(spec.get("steps", 100)), "postprocess": bool(spec.get("postprocess", True)),
                          "batch": spec.get("batch"), "style": job.get("style"),
                          "target_speed": speed, "target_yaw_rate": yaw, "path_speed": path_speed,
                          "speed_scale": job.get("speed_scale", 1.0), "robot": job.get("robot"), "ramp": float(job.get("ramp", 1.0)),
                          "trim_start": trim / fps, "root_distance_m": round(dist, 3),
                          "created": dt.datetime.now().isoformat(timespec="seconds"), "file": f"{stem}.bvh",
                          "license_note": "Model weights: NVIDIA Open Model License. NVIDIA claims no ownership of outputs."}
                (out / f"{stem}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
                saved += 1
                print(f"[KIMODO] saved {out / (stem + '.bvh')} (root moved {dist:.2f} m)", flush=True)
        except Exception as exc:  # one bad job must not lose the rest of a long batch
            failed += 1
            print(f"[KIMODO] job {name} failed: {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc()
            if "out of memory" in str(exc).lower():
                torch.cuda.empty_cache()
    print(f"[KIMODO] {saved} BVH file(s) ready for retargeting, {failed} job(s) failed", flush=True)
    if not saved:
        sys.exit(1)


if __name__ == "__main__":
    main()
