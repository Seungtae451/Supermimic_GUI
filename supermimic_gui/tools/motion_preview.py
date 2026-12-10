#!/usr/bin/env python3
"""Render a retargeted robot motion (.npz, mjlab format) to an .mp4, kinematically (no physics, no policy).

Used by the GUI's retargeting step to check a clip before training. Runs in the supermimic uv environment
(mujoco + mediapy come with mjlab). Headless rendering uses EGL by default (MUJOCO_GL=egl).

  python motion_preview.py --xml mjlab_research/src/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml \
      --npz Data/robot_data/unitree_g1/npz/wave.npz --out runs/previews/wave.mp4
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")


def build_model(xml):
    import mujoco

    spec = mujoco.MjSpec.from_file(str(xml))
    spec.worldbody.add_geom(name="preview_floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05],
                            rgba=[0.30, 0.35, 0.42, 1])
    spec.worldbody.add_light(pos=[0, 0, 4], dir=[0, 0, -1], diffuse=[0.6, 0.6, 0.6])
    spec.visual.headlight.ambient = [0.45, 0.45, 0.45]
    spec.visual.headlight.diffuse = [0.6, 0.6, 0.6]
    spec.visual.rgba.fog = [0.05, 0.07, 0.09, 1]
    spec.visual.global_.offwidth = max(spec.visual.global_.offwidth, 1280)
    spec.visual.global_.offheight = max(spec.visual.global_.offheight, 720)
    return spec.compile()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--xml", required=True, help="robot MJCF with a free root joint")
    p.add_argument("--npz", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--width", type=int, default=960)
    p.add_argument("--height", type=int, default=540)
    p.add_argument("--fps", type=float, default=0, help="video fps (default: the motion's fps)")
    p.add_argument("--max-seconds", type=float, default=60, help="render at most this much of the clip (0 = all)")
    a = p.parse_args()

    import shutil

    import mediapy
    if not shutil.which("ffmpeg"):  # no system ffmpeg: use the static binary from the imageio-ffmpeg wheel
        try:
            import imageio_ffmpeg
            mediapy.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
        except ImportError:
            sys.exit("[ERROR] ffmpeg not found. Re-run scripts/setup.sh (installs imageio-ffmpeg) or: sudo apt-get install ffmpeg")
    import mujoco
    import numpy as np

    d = np.load(a.npz)
    model = build_model(a.xml)
    data = mujoco.MjData(model)
    free = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
    if not free:
        sys.exit("[ERROR] the MJCF has no free root joint")
    root_adr = model.jnt_qposadr[free[0]]
    adrs = []
    for name in d["joint_names"]:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, str(name))
        if jid < 0:
            sys.exit(f"[ERROR] joint {name} of the motion is not in {a.xml}")
        adrs.append(model.jnt_qposadr[jid])
    fps = a.fps or float(d["fps"][0])
    renderer = mujoco.Renderer(model, a.height, a.width)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.elevation, cam.azimuth = 3.2, -12.0, 135.0
    n = len(d["joint_pos"])
    if a.max_seconds > 0 and n > a.max_seconds * float(d["fps"][0]):
        n = int(a.max_seconds * float(d["fps"][0]))
        print(f"[INFO] long clip: rendering the first {a.max_seconds:g} s ({n} frames)", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    tmp = str(Path(a.out).with_suffix(".tmp.mp4"))
    writer = mediapy.VideoWriter(tmp, shape=(a.height, a.width), fps=fps)
    writer.__enter__()
    for i in range(n):
        data.qpos[root_adr:root_adr + 3] = d["root_pos_w"][i]
        data.qpos[root_adr + 3:root_adr + 7] = d["root_quat_w"][i]
        data.qpos[adrs] = d["joint_pos"][i]
        mujoco.mj_kinematics(model, data)
        cam.lookat[:] = [d["root_pos_w"][i][0], d["root_pos_w"][i][1], 0.8]
        renderer.update_scene(data, camera=cam)
        writer.add_image(renderer.render())
        if i % 50 == 0:
            print(f"[{i}/{n}] rendering", flush=True)
    writer.__exit__(None, None, None)
    Path(tmp).replace(a.out)
    print(f"[DONE] {n} frames -> {a.out}")


if __name__ == "__main__":
    main()
