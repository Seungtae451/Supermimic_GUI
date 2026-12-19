"""Play a saved v10 speed + yaw-rate policy (train_velocity_turn.py) live in MuJoCo with Viser controls.

Copy of HR2 supermimic-v10/play_velocity.py with a yaw-rate slider (± the run's max yaw rate): the command is
(vx, 0, yaw), fed to read_mujoco_actor exactly like training, so obs[92] = yaw * 0.25. + = turn left (CCW from above).
Run with cwd = HR2 supermimic-v10. CPU only.
"""
from __future__ import annotations

import sys
sys.path.insert(0, ".")  # HR2 supermimic-v10 (cwd): eval_velocity, f26, train_velocity

import argparse
from collections import deque
from pathlib import Path
from threading import Event
import time

import mujoco
import numpy as np
import torch
import viser
from mjviser import ViserMujocoScene

from eval_velocity import FPS, load_actor, policy_action
from f26 import MOTORS, build_spec, motor_targets, read_mujoco_actor, reset_to_default
from train_velocity import yaw_twist


@torch.inference_mode()
def play(args):
    torch.set_num_threads(2)
    actor, iteration, max_speed = load_actor(args.checkpoint, args.robot, "cpu")
    turn = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["job"].get("turn") or {}
    max_yaw = float(turn.get("max_yaw_rate", .8))
    model = build_spec(args.robot, locomotion=True).compile()
    data = mujoco.MjData(model)
    motors = [model.actuator(name).id for name in MOTORS]
    decimation = round(1 / (FPS * model.opt.timestep))
    server = viser.ViserServer(host="127.0.0.1", port=args.port, label="SuperMimic · v10 velocity + turn")
    server.scene.set_up_direction("+z")
    scene = ViserMujocoScene(server, model, num_envs=1)
    scene.camera_tracking_enabled = True
    scene.create_scene_gui(camera_distance=2.6, camera_azimuth=68., camera_elevation=12.)

    target_run_speed = min(3.5, max_speed)
    with server.gui.add_folder("속도 명령"):
        status = server.gui.add_html("")
        demo = server.gui.add_checkbox("걷기 → 좌회전 → 달리기 → 우회전 → 정지 반복", initial_value=True)
        slider = server.gui.add_slider("목표 전진 속도 (m/s)", min=0., max=max_speed, step=.05,
                                      initial_value=target_run_speed)
        yaw_slider = server.gui.add_slider("목표 회전 속도 (rad/s, + = 왼쪽)", min=-max_yaw, max=max_yaw, step=.05,
                                          initial_value=0.)
        pause = server.gui.add_checkbox("일시정지", initial_value=False)
        reset = server.gui.add_button("처음부터")

    restart = Event()
    reset.on_click(lambda _: restart.set())
    slider.on_update(lambda _: setattr(demo, "value", False))
    yaw_slider.on_update(lambda _: setattr(demo, "value", False))

    previous_action = torch.zeros(26)
    samples = deque(maxlen=20)
    yaw_samples = deque(maxlen=20)
    elapsed = 0.

    def reset_pose():
        nonlocal elapsed, previous_action
        reset_to_default(model, data)
        previous_action = torch.zeros(26)
        samples.clear()
        yaw_samples.clear()
        elapsed = 0.
        scene.update_from_mjdata(data)

    reset_pose()
    print(f"Ready: checkpoint {iteration}, http://127.0.0.1:{args.port}/", flush=True)
    try:
        tick = 0
        now = time.monotonic()
        while True:
            if restart.is_set():
                restart.clear()
                reset_pose()
            if server.get_clients() and not pause.value:
                if demo.value and elapsed >= 16.:
                    reset_pose()
                target = (float(np.interp(elapsed, [0., .7, 2., 3.3, 5.4, 10.5, 13., 16.],
                                         [0., 0., .9, .9, target_run_speed, target_run_speed, 0., 0.]))
                          if demo.value else float(slider.value))
                yaw_target = (float(np.interp(elapsed, [0., 2., 2.5, 4.5, 5., 7., 7.5, 10., 10.5, 16.],
                                              [0., 0., max_yaw, max_yaw, 0., 0., -max_yaw, -max_yaw, 0., 0.]))
                              if demo.value else float(yaw_slider.value))
                goal = torch.tensor([[target, 0., yaw_target]], dtype=torch.float32)
                obs = read_mujoco_actor(model, data, previous_action, goal[0]).unsqueeze(0)
                previous_action = policy_action(actor, obs, goal)[0]
                data.ctrl[motors] = motor_targets(previous_action.numpy())
                for _ in range(decimation):
                    mujoco.mj_step(model, data)
                mujoco.mj_forward(model, data)
                velocity = yaw_twist(torch.tensor(data.qpos[3:7]), torch.tensor(data.qvel[:3]),
                                     torch.zeros(3, dtype=torch.float64))[0].item()
                samples.append(velocity)
                omega = np.zeros(3)
                mujoco.mju_rotVecQuat(omega, data.qvel[3:6], data.qpos[3:7])  # free-joint angular velocity -> world
                yaw_samples.append(float(omega[2]))
                elapsed += 1 / FPS
                if tick % 2 == 0:
                    scene.update_from_mjdata(data)
                if tick % 5 == 0:
                    status.content = (f"<b>학습 {iteration:,}회 체크포인트</b><br>"
                                      f"명령 {target:.2f} m/s · 실측 {np.mean(samples):.2f} m/s<br>"
                                      f"회전 명령 {yaw_target:+.2f} rad/s · 실측 {np.mean(yaw_samples):+.2f} rad/s")
                if tick % (5 * FPS) == 0:
                    print(f"Live t={elapsed:.2f}s target={target:.2f} actual={velocity:.2f} "
                          f"yaw_target={yaw_target:+.2f} yaw_actual={np.mean(yaw_samples):+.2f}", flush=True)
                tick += 1
            now = max(now + 1 / FPS, time.monotonic())
            time.sleep(max(0., now - time.monotonic()))
    finally:
        server.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8088)
    play(parser.parse_args())


if __name__ == "__main__":
    main()
