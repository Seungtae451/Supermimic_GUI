"""Train a forward-velocity + yaw-rate (joystick) F26 actor with the pinned SuperMimic runtime.

Copy of HR2 supermimic-v10/train_velocity.py (Kimodo_Supermimic keeps HR2 unmodified) extended for turning:
- velocity rows sample (vx, 0, yaw rate): --turn-fraction of the moving schedules get a yaw rate in
  [-max_yaw_rate, max_yaw_rate] (ramped at 2.5 rad/s^2 or switched abruptly, like vx); standing schedules never turn
  (the 0 m/s gait term penalises lifting feet, which a turn in place needs).
- motion rows use the clip's labelled yaw rate (velocity_command[:, 2]) as well as its forward speed.
- obs layout and COMMAND_SCALE are unchanged: obs[90:93] = (vx, vy, yaw) * (2, 2, 0.25), so the ONNX contract
  (93 -> 26) and export_velocity_onnx.py stay as they are.
- --strong-turn-reward raises the yaw-rate tracking term from .35 * exp(-(e/.75)^2) to 1.0 * exp(-(e/.4)^2).
- style while turning: the style bins are straight-walking cycles, so when |yaw command| > 0.1 rad/s the yaw joints
  (hip yaw L/R, torso yaw) are left out of the style distance and the style reward is scaled by
  1 - 0.3 * |yaw| / max_yaw_rate: turning needs those joints, everything else still has to look like the gait.
- the replay field is "cmd_schedule" (7 values: vx, vx target, vx step, remaining, yaw, yaw target, yaw step)
  instead of "vx_schedule" (4); checkpoint FORMAT stays 1 (see FORMAT).
Run with cwd = HR2 supermimic-v10 (imports its f26.py / train.py), like train_velocity.py.
"""
from __future__ import annotations

import sys
sys.path.insert(0, ".")  # HR2 supermimic-v10 (cwd): f26.py, train.py

import argparse
from dataclasses import dataclass, fields, replace
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import time
from unittest.mock import patch

import mujoco
import numpy as np
import torch
from mjlab.managers import RewardTermCfg, TerminationTermCfg
from mjlab.tasks.tracking.mdp.commands import MotionCommand, MotionCommandCfg
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, quat_mul, yaw_quat
from supermimic.replay_buffer import FieldSpec
from supermimic.utils.gencoord_helpers import decompose_rep_state

from f26 import (COMMAND_SCALE, DEFAULT, DEFAULT_POSES, IMUS, INIT_HEIGHTS, build_spec, read_mujoco_actor,
                 set_default_pose)
from train import (BODIES, F26WorldModelEnv, create_env, f26_env_cfg, f26_hooks, imu_channels, official, setup_device,
                   sim_actor)

TASK_ID = "SuperMimic-GenCoord-HumanoidV10-F26-VelocityTurn"
MIN_HEIGHT = .45
MAX_TILT = math.pi / 4
STAND_HEIGHT = .7089731
# Checkpoint FORMAT stays 1: the replay buffer (where cmd_schedule changed) is not checkpointed and the actor/critic/WM
# tensors are unchanged, so export_velocity_onnx.py (eval_velocity.load_actor needs FORMAT 1) and --warm-start from
# forward-only runs keep working. job["turn"] records the turning setup and blocks resuming with other turn settings.
FORMAT = 1
# Turning commands (--max-yaw-rate, --turn-fraction, --strong-turn-reward).
TURN = {"max_yaw_rate": .8, "fraction": .5, "weight": .35, "sigma": .75}
YAW_JOINTS = ("left_hip_yaw_joint", "right_hip_yaw_joint", "torso_yaw_joint")
TURN_MASK = None  # per-feature style weight while turning, built on the training device
UPPER_IMU = 1  # index of ("upper_imu", "torso_roll_link") in f26.IMUS
# Basis of the velocity-row upright term: "pelvis" (original, fixed 0.35·exp(-3(1-up_z))), "torso", which rewards
# the upper IMU's gravity reading for matching the straight zero-joint pose: weight·exp(-|g - g_rest|²/sigma²),
# or "both": half the weight on each of those two terms.
UPRIGHT = {"body": "pelvis", "weight": .35, "sigma": .17}
UPPER_IMU_REST = torch.zeros(3)
# Velocity-row stand pose (0 m/s style bin and stand resets); None keeps the zero-joint default pose.
STAND = {"path": None, "joints": None, "height": STAND_HEIGHT}
# Resolved clip files the velocity style bins may draw from (--style-motions); None = every training clip.
STYLE_CLIPS = None
# Per-bin gait cycles (--style-cycles): [{"bin": speed, "clip": npz, "start": first, "end": last + 1}, ...]; None = sampled bins.
STYLE_CYCLES = None
# Gait terms (--gait-targets, off by default): speed-interpolated swing ankle height and fore-aft ankle spacing targets.
GAIT = {"height": 0., "spacing": 0., "stand": 0., "speeds": None, "swing_height": None, "step_spacing": None,
        "rest_z": 0., "height_weight": None}
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
# Joints left out of the style comparison (--style-ignore-joints); STYLE_MASK is the per-feature weight, built on the
# training device from the robot's joint order (angles then velocities).
STYLE_IGNORE: tuple = ()
STYLE_MASK = None


def configure_upright(robot: Path, body: str, weight: float, sigma: float) -> None:
    """Set the upright basis; for "torso", read the upper IMU gravity of the straight pose from MuJoCo."""
    global UPPER_IMU_REST
    if body not in ("pelvis", "torso", "both") or weight < 0 or sigma <= 0:
        raise ValueError("Invalid upright settings")
    UPRIGHT.update(body=body, weight=weight, sigma=sigma)
    if body != "pelvis":
        model = build_spec(robot, locomotion=True).compile()
        data = mujoco.MjData(model)
        data.qpos[3] = 1.
        mujoco.mj_kinematics(model, data)
        site = model.site(IMUS[UPPER_IMU][0]).id
        UPPER_IMU_REST = torch.tensor(-data.site_xmat[site].reshape(3, 3)[2], dtype=torch.float32)


def configure_stand(path: Path | None) -> None:
    """Use frame 0 of a still 50 Hz clip as the stand pose; joints by name, height lifted like STAND_HEIGHT."""
    if path is None:
        STAND.update(path=None, joints=None, height=INIT_HEIGHTS[DEFAULT["name"]])
        return
    with np.load(path) as clip:
        joints = clip["joint_pos"]
        if float(np.abs(joints - joints[0]).max()) > 1e-6 or not np.isfinite(joints).all():
            raise ValueError("--stand-pose must be a still clip with finite joints")
        names = [str(name) for name in clip["joint_names"]]
        root_z = float(clip["root_pos_w"][0, 2])
    # STAND_HEIGHT is the grounded zero pose (0.704 m) plus a 5 mm drop margin; keep that margin.
    STAND.update(path=str(path), joints=dict(zip(names, joints[0].tolist())), height=root_z + STAND_HEIGHT - .704)


def load_style_cycles(path: Path, max_speed: float) -> list[dict]:
    """Read and check --style-cycles: one cycle per 0.2 m/s bin from 0.2 up to the top bin (bin 0 is the stand pose)."""
    cycles = json.loads(Path(path).read_text())["bins"]
    expected = [round(.2 * b, 1) for b in range(1, math.ceil(max_speed / .2) + 1)]
    if [round(float(c["bin"]), 1) for c in cycles] != expected:
        raise ValueError(f"--style-cycles needs bins {expected}")
    for c in cycles:
        c["clip"] = str((Path(path).parent / c["clip"]).resolve(strict=True))
        if not 0 <= int(c["start"]) < int(c["end"]):
            raise ValueError(f"Bad cycle frames in {c}")
    return cycles


def cycle_examples(cycles: list[dict], joint_names, stand_pos: torch.Tensor) -> torch.Tensor:
    """Style bins from whole gait cycles: every frame of each bin's cycle, padded by repeating its last frame.
    Repeats do not change the nearest-example reward, so bins may hold cycles of different length."""
    bins = [torch.cat((stand_pos / .25, torch.zeros_like(stand_pos)))[None]]
    for c in cycles:
        with np.load(c["clip"]) as clip:
            order = [list(clip["joint_names"]).index(name) for name in joint_names]
            if int(c["end"]) > len(clip["joint_pos"]):
                raise ValueError(f"Cycle {c} runs past the clip")
            frames = slice(int(c["start"]), int(c["end"]))
            q = torch.as_tensor(clip["joint_pos"][frames][:, order], dtype=stand_pos.dtype)
            v = torch.as_tensor(clip["joint_vel"][frames][:, order], dtype=stand_pos.dtype)
        bins.append(torch.cat((q / .25, v / 3.5), dim=-1).to(stand_pos.device))
    size = max(len(b) for b in bins)
    return torch.stack([torch.cat((b, b[-1:].expand(size - len(b), -1))) for b in bins])


def configure_gait(path: Path | None, height: float, spacing: float, stand: float) -> None:
    """Load smoothed targets (targets_*.json "smoothed": speeds, swing_height_m, step_spacing_m, rest_ankle_z, and
    optionally height_weight: a per-speed swing-height weight that replaces the scalar `height`)."""
    if path is None:
        GAIT.update(height=0., spacing=0., stand=0., speeds=None, swing_height=None, step_spacing=None, rest_z=0.,
                    height_weight=None)
        return
    t = json.loads(Path(path).read_text())["smoothed"]
    speeds, swing, step = (torch.tensor(t[k], dtype=torch.float32) for k in ("speeds", "swing_height_m", "step_spacing_m"))
    if min(height, spacing, stand) < 0 or len(speeds) < 2 or not (speeds.diff() > 0).all() \
            or (swing <= 0).any() or (step <= 0).any() or not len(speeds) == len(swing) == len(step):
        raise ValueError("Invalid gait targets or weights")
    schedule = None
    if "height_weight" in t:
        schedule = torch.tensor(t["height_weight"], dtype=torch.float32)
        if len(schedule) != len(speeds) or (schedule < 0).any():
            raise ValueError("Invalid gait height_weight schedule")
        height = float(schedule.max())  # the reward bound (max_velocity_reward) uses the largest weight
    GAIT.update(height=height, spacing=spacing, stand=stand, speeds=speeds, swing_height=swing, step_spacing=step,
                rest_z=float(t["rest_ankle_z"]), height_weight=schedule)


def interp(x: torch.Tensor, xs: torch.Tensor, ys: torch.Tensor) -> torch.Tensor:
    """Piecewise-linear table lookup, clamped at both ends."""
    xs, ys = xs.to(x), ys.to(x)
    x = x.clamp(xs[0], xs[-1])
    i = torch.searchsorted(xs, x.contiguous(), right=True).clamp(1, len(xs) - 1)
    w = (x - xs[i - 1]) / (xs[i] - xs[i - 1])
    return torch.lerp(ys[i - 1], ys[i], w)


def gait_reward(command_vx: torch.Tensor, feet: tuple) -> torch.Tensor:
    """Smooth anti-shuffle terms. feet = (ankle height above its grounded rest height (N, 2), ankle forward speed in the
    heading frame (N, 2), fore-aft ankle spacing (N,)). Walking terms fade in over 0-0.2 m/s; below that, lifting a
    foot is penalised."""
    lift, forward, spacing = feet
    walk = (command_vx / .2).clamp(0, 1)
    target_h = interp(command_vx, GAIT["speeds"], GAIT["swing_height"]).unsqueeze(-1)
    swing = torch.sigmoid((forward - .3) / .1)
    height = (swing * (lift / target_h).clamp(0, 1)).mean(-1)
    step = (spacing / interp(command_vx, GAIT["speeds"], GAIT["step_spacing"])).clamp(0, 1)
    still = (lift / .05).clamp(0, 1).mean(-1)
    w_height = GAIT["height"] if GAIT["height_weight"] is None else interp(command_vx, GAIT["speeds"], GAIT["height_weight"])
    return walk * (w_height * height + GAIT["spacing"] * step) - (1 - walk) * GAIT["stand"] * still


def feet_terms(foot_pos, foot_vel, root_quat, ground_z) -> tuple:
    x_axis = torch.zeros_like(root_quat[..., :3])
    x_axis[..., 0] = 1.  # built from the input tensor: no host->device copy inside the captured WM step
    forward = quat_apply(yaw_quat(root_quat), x_axis)
    lift = foot_pos[..., 2] - ground_z.unsqueeze(-1) - GAIT["rest_z"]
    speed = (foot_vel * forward.unsqueeze(-2)).sum(-1)
    spacing = ((foot_pos[:, 0] - foot_pos[:, 1]) * forward).sum(-1).abs()
    return lift, speed, spacing


def sim_feet(env) -> tuple:
    robot = env.command_manager.get_term("motion").robot
    ids = [robot.body_names.index(name) for name in FEET]
    return feet_terms(robot.data.body_link_pos_w[:, ids], robot.data.body_link_lin_vel_w[:, ids],
                      robot.data.root_link_quat_w, env.scene.env_origins[:, 2])


def wm_feet(representation, rep_state, aux_state, joint_state) -> tuple:
    """Same terms from the imagined state: FK bodies (BODIES order) with the predicted root; ground = root z - height."""
    height, _, v_b, w_b, _, _ = decompose_rep_state(rep_state)
    qj, vj = joint_state.chunk(2, dim=-1)
    quat = aux_state[..., 3:7]
    pos, _, vel, _ = representation.fk(aux_state[..., :3], quat, qj, quat_apply(quat, v_b), quat_apply(quat, w_b), vj)
    ids = [BODIES.index(name) for name in FEET]
    return feet_terms(pos[:, ids], vel[:, ids], quat, aux_state[..., 2] - height.squeeze(-1))


def max_velocity_reward() -> float:
    upright = .35 if UPRIGHT["body"] == "pelvis" else UPRIGHT["weight"]
    return 5.4 - .35 + TURN["weight"] + upright + GAIT["height"] + GAIT["spacing"]


def forward_command(vx: torch.Tensor) -> torch.Tensor:
    zero = torch.zeros_like(vx)
    return torch.stack((vx, zero, zero), dim=-1)


def schedule_command(schedule: torch.Tensor) -> torch.Tensor:
    """(vx, 0, yaw rate) from a 7-value command schedule."""
    return torch.stack((schedule[..., 0], torch.zeros_like(schedule[..., 0]), schedule[..., 4]), dim=-1)


def table_command(table: torch.Tensor) -> torch.Tensor:
    """Motion-row goal from a clip's velocity_command rows: forward speed and yaw rate (no lateral)."""
    return torch.stack((table[..., 0], torch.zeros_like(table[..., 0]), table[..., 2]), dim=-1)


def yaw_twist(quat: torch.Tensor, linear: torch.Tensor, angular: torch.Tensor) -> torch.Tensor:
    xy = quat_apply_inverse(yaw_quat(quat), linear)[..., :2]
    return torch.cat((xy, angular[..., 2:3]), dim=-1)


def fall_margin(height: torch.Tensor, quat: torch.Tensor) -> torch.Tensor:
    up_z = 1 - 2 * quat[..., 1:3].square().sum(dim=-1)
    return torch.maximum((MIN_HEIGHT - height) / .035, (math.cos(MAX_TILT) - up_z) / .08)


def new_schedule(like: torch.Tensor, max_speed: float) -> torch.Tensor:
    # 25% stops, a balance of abrupt changes and 1.25 m/s² ramps, then .9–3 s at speed. --turn-fraction of the
    # moving schedules also get a yaw rate (2.5 rad/s² ramps or abrupt); stops never turn.
    random = torch.rand(*like.shape[:-1], 7, device=like.device)
    target = torch.where(random[..., 0] < .25, 0., random[..., 1] * max_speed)
    rate = torch.where(random[..., 2] < .5, .025, max_speed)
    remaining = (45. + 105. * random[..., 3]).round()
    turning = (random[..., 4] < TURN["fraction"]) & (target >= .2)
    yaw_target = torch.where(turning, (2. * random[..., 5] - 1.) * TURN["max_yaw_rate"], 0.)
    yaw_rate = torch.where(random[..., 6] < .5, .05, 2. * TURN["max_yaw_rate"])
    return torch.stack((like[..., 0], target, rate, remaining, like[..., 4], yaw_target, yaw_rate), dim=-1)


def advance_command(schedule: torch.Tensor, max_speed: float) -> torch.Tensor:
    vx, target, rate, remaining, yaw, yaw_target, yaw_rate = schedule.unbind(dim=-1)
    difference = target - vx
    vx = torch.where(difference.abs() <= rate, target, vx + difference.sign() * rate)
    turn = yaw_target - yaw
    yaw = torch.where(turn.abs() <= yaw_rate, yaw_target, yaw + turn.sign() * yaw_rate)
    remaining = remaining - ((vx == target) & (yaw == yaw_target)).to(remaining.dtype)
    updated = torch.stack((vx, target, rate, remaining, yaw, yaw_target, yaw_rate), dim=-1)
    return torch.where((remaining <= 0).unsqueeze(-1), new_schedule(updated, max_speed), updated)


def load_tables(paths: list[str]) -> tuple[np.ndarray, list[int]]:
    tables = []
    lengths = []
    for path in paths:
        with np.load(path) as clip:
            n = len(clip["joint_pos"])
            if float(clip["fps"].item()) != 50 or n < 2:
                raise ValueError(f"{path} must contain at least 2 frames at 50 Hz")
            if "velocity_command" not in clip:
                raise ValueError(f"{path} is missing velocity_command")
            command = np.asarray(clip["velocity_command"], dtype=np.float32)
            if command.shape != (n, 3) or not np.isfinite(command).all():
                raise ValueError(f"{path} needs a finite velocity_command array of shape ({n}, 3)")
            tables.append(command)
            lengths.append(n)
    return np.concatenate(tables), lengths


def reference_goal(motion, frames, _aux_state=None) -> torch.Tensor:
    return table_command(motion.velocity_table[frames])


def style_examples(motion, stand_pos: torch.Tensor, max_speed: float, frames=None) -> torch.Tensor:
    """Collect 16 representative joint poses/twists per 0.2 m/s speed bin, optionally only from masked frames."""
    feats = torch.cat((motion.joint_pos / .25, motion.joint_vel / 3.5), dim=-1)
    labels = motion.velocity_table[:, 0]
    eligible = (labels >= .07) & (motion.velocity_table[:, 1].abs() <= .4)
    eligible &= motion.velocity_table[:, 2].abs() <= .75
    if frames is not None:
        eligible &= frames
    eligible_ids = eligible.nonzero().flatten()
    if not len(eligible_ids):
        raise ValueError("Dataset has no forward locomotion style frames")
    order = labels[eligible_ids].argsort()
    eligible_ids = eligible_ids[order]
    ordered = labels[eligible_ids]
    stand = torch.cat((stand_pos / .25, torch.zeros_like(stand_pos))).expand(16, -1)
    examples = [stand]
    for bucket in range(1, math.ceil(max_speed / .2) + 1):
        center = .2 * bucket
        lo, hi = torch.searchsorted(ordered, labels.new_tensor([center - .15, center + .15])).tolist()
        if hi - lo < 16:
            middle = (lo + hi) // 2
            lo, hi = max(0, middle - 8), min(len(ordered), middle + 8)
        take = torch.linspace(lo, hi - 1, 16, device=labels.device).long()
        examples.append(feats[eligible_ids[take]])
    return torch.stack(examples)


def velocity_reward(twist, command, height, quat, joints, action, last_action,
                    style, soft_limits, upper_gravity=None, feet=None) -> torch.Tensor:
    """Yaw-frame velocity tracking and phase-independent v10 gait style."""
    error = twist - command
    # A broad kernel retains gradients after a large speed change.
    speed_reward = 3.0 / (1.0 + (error[..., 0] / .45).square())
    lateral_reward = .55 * torch.exp(-(error[..., 1] / .35).square())
    turn_reward = TURN["weight"] * torch.exp(-(error[..., 2] / TURN["sigma"]).square())
    up_z = 1 - 2 * quat[..., 1:3].square().sum(dim=-1)
    pelvis_upright = torch.exp(-3. * (1. - up_z))
    if UPRIGHT["body"] == "pelvis":
        upright = .35 * pelvis_upright
    else:
        deviation = (upper_gravity - UPPER_IMU_REST.to(upper_gravity)).square().sum(dim=-1)
        torso_upright = torch.exp(-deviation / UPRIGHT["sigma"] ** 2)
        upright = UPRIGHT["weight"] * (torso_upright if UPRIGHT["body"] == "torso"
                                       else .5 * (pelvis_upright + torso_upright))
    posture = upright + .25 * torch.exp(-((height - .69) / .18).square())
    qj, vj = joints.chunk(2, dim=-1)
    phase_features = torch.cat((qj / .25, vj / 3.5), dim=-1)
    # Blend adjacent speed bins so the style target evolves through a transition.
    pace = ((.65 * twist[..., 0] + .35 * command[..., 0]).detach() / .2).clamp(0, len(style) - 1)
    lower = pace.long()
    upper = (lower + 1).clamp(max=len(style) - 1)
    turning = command[..., 2].abs() > .1  # straight-gait style bins: free the yaw joints while turning

    def distance(examples, bin_index):
        square = (phase_features.unsqueeze(-2) - examples).square()
        base = torch.ones_like(TURN_MASK) if STYLE_MASK is None else STYLE_MASK
        # Ignored joints still count in the 0 m/s (stand) bin, so the standing pose keeps them.
        mask = torch.where((bin_index == 0).unsqueeze(-1), torch.ones_like(base), base)
        mask = torch.where(turning.unsqueeze(-1), mask * TURN_MASK, mask)
        return (square * mask.unsqueeze(-2)).sum(-1).amin(-1) / mask.sum(-1)
    similar_lower = torch.exp(-distance(style[lower], lower))
    similar_upper = torch.exp(-distance(style[upper], upper))
    turn_scale = 1. - .3 * (command[..., 2].abs() / TURN["max_yaw_rate"]).clamp(max=1.)
    style_reward = 1.25 * turn_scale * torch.lerp(similar_lower, similar_upper, pace - lower)
    joint_lo, joint_hi = soft_limits.unbind(dim=-1)
    joint_limit = ((joint_lo - qj).relu() + (qj - joint_hi).relu()).sum(dim=-1)
    action_rate = (action - last_action).square().sum(dim=-1)
    gait = gait_reward(command[..., 0], feet) if GAIT["speeds"] is not None else 0.
    return (speed_reward + lateral_reward + turn_reward + posture + style_reward + gait
            - .1 * action_rate - 2. * joint_limit)


@dataclass(kw_only=True)
class VelocityMotionCfg(MotionCommandCfg):
    max_speed: float
    motion_fraction: float
    evaluation: bool = False

    def build(self, env):
        return VelocityMotion(self, env)


class VelocityMotion(MotionCommand):
    def __init__(self, cfg: VelocityMotionCfg, env):
        super().__init__(cfg, env)
        paths = cfg.motion_file
        table, lengths = load_tables(paths)
        if [Path(p).stem for p in paths] != self.motion.motion_names:
            raise ValueError("Velocity table clip order differs from MotionLoader")
        if np.cumsum(lengths).tolist() != self.motion.motion_ends.tolist():
            raise ValueError("Velocity table clip boundaries differ from MotionLoader")
        self.motion.velocity_table = torch.as_tensor(table, device=self.device)
        global STYLE_MASK
        if STYLE_IGNORE:
            unknown = set(STYLE_IGNORE) - set(self.robot.joint_names)
            if unknown:
                raise ValueError(f"--style-ignore-joints: unknown joints {sorted(unknown)}")
            keep = torch.tensor([name not in STYLE_IGNORE for name in self.robot.joint_names], dtype=torch.float32,
                                device=self.device)
            STYLE_MASK = torch.cat((keep, keep))
        else:
            STYLE_MASK = None
        global TURN_MASK
        free = torch.tensor([name not in YAW_JOINTS for name in self.robot.joint_names], dtype=torch.float32,
                            device=self.device)
        TURN_MASK = torch.cat((free, free))
        self.style_frames = None
        if STYLE_CLIPS is not None:
            chosen = [Path(path).resolve() in STYLE_CLIPS for path in paths]
            if not any(chosen):
                raise ValueError("--style-motions matches none of the training clips")
            self.style_frames = torch.as_tensor(np.repeat(chosen, lengths), device=self.device)
        self.rows = torch.arange(self.num_envs, device=self.device)
        self.motion_count = round(self.num_envs * cfg.motion_fraction)
        self.velocity_row = self.rows >= self.motion_count
        self.schedule = torch.zeros(self.num_envs, 7, device=self.device)
        self.manual_command = torch.zeros(self.num_envs, 3, device=self.device)
        self._style = None

    @property
    def style(self):
        if self._style is None:
            if STYLE_CYCLES is not None:
                self._style = cycle_examples(STYLE_CYCLES, self.robot.joint_names, self.stand_joint_pos)
            else:
                self._style = style_examples(self.motion, self.stand_joint_pos, self.cfg.max_speed, self.style_frames)
        return self._style

    @property
    def stand_joint_pos(self) -> torch.Tensor:
        default = self.robot.data.default_joint_pos[0]
        if STAND["joints"] is None:
            return default
        return default.new_tensor([STAND["joints"][name] for name in self.robot.joint_names])

    @property
    def actor_command(self):
        if self.cfg.evaluation:
            return self.manual_command
        return torch.where(self.velocity_row.unsqueeze(-1), schedule_command(self.schedule),
                           reference_goal(self.motion, self.time_steps))

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        velocity_ids = env_ids[self.velocity_row[env_ids]]
        if not len(velocity_ids):
            return
        candidate = new_schedule(self.schedule[velocity_ids], self.cfg.max_speed)
        stand = torch.rand_like(candidate[:, 0]) < .35
        # Non-standing resets get the reference's physical state and an independent command.
        candidate[:, 0] = torch.where(stand, 0., candidate[:, 1])
        candidate[:, 4] = torch.where(stand, 0., candidate[:, 5])
        self.schedule[velocity_ids] = candidate
        stand_ids = velocity_ids if self.cfg.evaluation else velocity_ids[stand]
        if len(stand_ids):
            root_pos = self._env.scene.env_origins[stand_ids].clone()
            root_pos[:, 2] += STAND["height"]
            root_quat = root_pos.new_zeros(len(stand_ids), 4)
            root_quat[:, 0] = 1.
            zero_twist = torch.zeros_like(root_pos)
            joint_pos = self.stand_joint_pos.expand(len(stand_ids), -1).clone()
            self._write_reference_state_to_sim(stand_ids, root_pos, root_quat, zero_twist, zero_twist,
                                               joint_pos, torch.zeros_like(joint_pos))

    def _update_command(self, env_ids=None):
        ids = self.rows if env_ids is None else env_ids
        ref_ids = ids[~self.velocity_row[ids]]
        super()._update_command(ref_ids)
        if not self.cfg.evaluation:
            velocity_ids = ids[self.velocity_row[ids]]
            # On automatic resets the episode clock is zero, so leave the new command intact.
            velocity_ids = velocity_ids[self._env.episode_length_buf[velocity_ids] > 0]
            self.schedule[velocity_ids] = advance_command(self.schedule[velocity_ids], self.cfg.max_speed)


def velocity_sensor(env, noisy: bool) -> torch.Tensor:
    command = env.command_manager.get_term("motion").actor_command
    return sim_actor(env, noisy, command=command)


def motion_only(term):
    def masked(env, **params):
        velocity_row = env.command_manager.get_term("motion").velocity_row
        result = term(env, **params)
        return torch.where(velocity_row, torch.zeros_like(result), result)
    return masked


def velocity_fall(env):
    motion = env.command_manager.get_term("motion")
    robot = motion.robot.data
    height = robot.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    return motion.velocity_row & (fall_margin(height, robot.root_link_quat_w) > 0.)


def sim_velocity_reward(env):
    motion = env.command_manager.get_term("motion")
    robot = motion.robot.data
    twist = yaw_twist(robot.root_link_quat_w, robot.root_link_lin_vel_w, robot.root_link_ang_vel_w)
    height = robot.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    score = velocity_reward(twist, motion.actor_command, height, robot.root_link_quat_w,
                            torch.cat((robot.joint_pos, robot.joint_vel), dim=-1),
                            env.action_manager.action, env.action_manager.prev_action,
                            motion.style, robot.soft_joint_pos_limits[0], sim_upper_gravity(env),
                            sim_feet(env) if GAIT["speeds"] is not None else None)
    return torch.where(motion.velocity_row, score, 0.)


def sim_upper_gravity(env) -> torch.Tensor:
    robot = env.command_manager.get_term("motion").robot
    site = robot.site_names.index(IMUS[UPPER_IMU][0])
    quat = robot.data.site_quat_w[:, site]
    return imu_channels(quat, torch.zeros_like(quat[..., :3]))[1]


def wm_upper_gravity(representation, rep_state, aux_state, joint_state) -> torch.Tensor:
    """Upper IMU gravity from the predicted root pose and joints, exactly as imagined_actor builds it."""
    _, _, v_b, w_b, _, _ = decompose_rep_state(rep_state)
    qj, vj = joint_state.chunk(2, dim=-1)
    quat = aux_state[..., 3:7]
    _, bodies_quat, _, _ = representation.fk(
        aux_state[..., :3], quat, qj, quat_apply(quat, v_b), quat_apply(quat, w_b), vj)
    imu_quat = quat_mul(bodies_quat[:, representation._imu_parents[UPPER_IMU]],
                        representation._imu_rotation[UPPER_IMU].expand(qj.shape[0], -1))
    return imu_channels(imu_quat, torch.zeros_like(imu_quat[..., :3]))[1]


def velocity_env_cfg(robot, paths, max_speed, motion_fraction, seed, *, evaluation=False, check=False):
    cfg = f26_env_cfg(robot, paths[0], play=evaluation, locomotion=True)
    cfg.seed = seed
    base = cfg.commands["motion"]
    params = {field.name: getattr(base, field.name) for field in fields(MotionCommandCfg)}
    params.update(motion_file=paths, sampling_mode="uniform")
    if check or evaluation:
        params.update(pose_range={}, velocity_range={}, joint_position_range=(0., 0.))
    cfg.commands["motion"] = VelocityMotionCfg(**params, max_speed=max_speed,
                                               motion_fraction=motion_fraction, evaluation=evaluation)
    term = cfg.observations["actor"].terms["f26"]
    term.func, term.params = velocity_sensor, {"noisy": not (check or evaluation)}
    if evaluation:
        cfg.events = {}
        cfg.terminations = {}
        cfg.rewards = {}
        cfg.auto_reset = False
    else:
        # Remove reference-dependent objectives and early exits only for velocity rows.
        for name in ("motion_end", "anchor_pos", "anchor_ori"):
            cfg.terminations[name].func = motion_only(cfg.terminations[name].func)
        cfg.terminations["velocity_fall"] = TerminationTermCfg(func=velocity_fall)
        for term in cfg.rewards.values():
            term.func = motion_only(term.func)
        cfg.rewards["velocity"] = RewardTermCfg(func=sim_velocity_reward, weight=1.)
    return cfg


class VelocityWorldModel(F26WorldModelEnv):
    def __init__(self, dynamics, representation, env, task_specs, history_length, termination_softness):
        super().__init__(dynamics, representation, env, task_specs, history_length, termination_softness)
        term = env.unwrapped.command_manager.get_term("motion")
        self.style = term.style
        self.motion_fraction = term.cfg.motion_fraction
        self.max_speed = term.cfg.max_speed
        self.soft_limits = term.robot.data.soft_joint_pos_limits[0].clone()
        self.max_step_reward = max(self.max_step_reward, max_velocity_reward() * representation.dt)
        # Keep the rest reading on the training device: a CPU->GPU copy inside the captured WM step fails.
        global UPPER_IMU_REST, TURN_MASK
        UPPER_IMU_REST = UPPER_IMU_REST.to(term.device)
        TURN_MASK = TURN_MASK.to(term.device)
        for key in ("speeds", "swing_height", "step_spacing", "height_weight"):
            if GAIT[key] is not None:
                GAIT[key] = GAIT[key].to(term.device)

    def reset(self, batch):
        self.schedule = batch["cmd_schedule"]
        n = batch.shape[0]
        self.motion_count = round(n * self.motion_fraction)
        return super().reset(batch)

    def _update_goal(self):
        super()._update_goal()
        i = self.motion_count
        self._task_goal_obs["velocity"] = torch.cat(
            (self._task_goal_obs["velocity"][:i], schedule_command(self.schedule[i:])), dim=0)
        # The critic learns from velocity commands and simulated state in the free slots.
        c = self._task_goal_obs["velocity"][i:]
        self._wm_goal_obs = torch.cat(
            (self._wm_goal_obs[:i], torch.nn.functional.pad(c, (0, self._wm_goal_obs.shape[-1] - 3))),
            dim=0)

    def _compute_commands(self):
        self.schedule = advance_command(self.schedule, self.max_speed)
        super()._compute_commands()

    def _synth_sensor(self):
        return self.representation.imagined_actor(
            self.rep_state, self.aux_state, self.joint_state, self.last_actions,
            self.motion, self.motion_times, noisy=True, command=self._task_goal_obs["velocity"],
        )

    def step(self, actions):
        """Score the post-step state under the same command the actor used."""
        self.aux_state, self.rep_state = self.dynamics(self.rep_state, actions, self.aux_state, self.sim_ctx)
        self.joint_state = self.representation.joint_state(self.rep_state)
        i = self.motion_count
        motion_reference = tuple(value[:i] for value in self._ref_body_state)
        motion_term = self._compute_term_prob(self.aux_state[:i], *motion_reference[:2])
        motion_reward = self.representation.compute_wm_reward_from_reference(
            self.rep_state[:i], self.aux_state[:i], self.joint_state[:i], actions[:i],
            self.last_actions[:i], *motion_reference)
        height, _, v_b, w_b, _, _ = decompose_rep_state(self.rep_state[i:])
        quat = self.aux_state[i:, 3:7]
        twist = yaw_twist(quat, quat_apply(quat, v_b), quat_apply(quat, w_b))
        reward = velocity_reward(twist, self._task_goal_obs["velocity"][i:], height.squeeze(-1), quat,
                                 self.joint_state[i:], actions[i:], self.last_actions[i:],
                                 self.style, self.soft_limits,
                                 wm_upper_gravity(self.representation, self.rep_state[i:], self.aux_state[i:],
                                                  self.joint_state[i:]),
                                 wm_feet(self.representation, self.rep_state[i:], self.aux_state[i:], self.joint_state[i:])
                                 if GAIT["speeds"] is not None else None)
        term_prob = torch.sigmoid(8. * fall_margin(height.squeeze(-1), quat))
        self.last_actions = actions
        self._compute_commands()
        self._latest_sensor = self._synth_sensor()
        return (self.get_observations(), torch.cat((motion_reward, self.representation.dt * reward)),
                torch.cat((motion_term, term_prob)))


def velocity_hooks():
    hooks = f26_hooks()
    resolve = official.resolve_task_specs

    def resolve_velocity(*args, **kwargs):
        motion, velocity = resolve(*args, **kwargs)
        return [motion, replace(velocity, extract_training_goal=reference_goal,
                                precompute_replay_goal=lambda m: table_command(m.velocity_table))]

    hooks.enter_context(patch.object(official, "resolve_task_specs", resolve_velocity))
    hooks.enter_context(patch.object(official, "WorldModelEnv", VelocityWorldModel))
    return hooks


class VelocityRunner(official.SuperMimicRunner):
    def _buffer_schema(self):
        return super()._buffer_schema() | {"cmd_schedule": FieldSpec(7)}

    def _step_and_store(self, actions, curr_states, actor_td, extra_fields):
        extra_fields["cmd_schedule"] = self.motion_cmd.schedule.clone()
        return super()._step_and_store(actions, curr_states, actor_td, extra_fields)

    def _build_sim_obs_td(self, rep_state, aux_state, sim_actor_obs, motion_times, sim_ctx):
        obs = super()._build_sim_obs_td(rep_state, aux_state, sim_actor_obs, motion_times, sim_ctx)
        obs["goal_velocity"] = self.motion_cmd.actor_command
        return obs

    def step(self):
        # Collection stays stock. The local loop writes its own compact real-environment metrics.
        result = super().step()
        self.logger.ep_extras.clear()
        return result

    def sample_policy_start(self):
        # Replay rows retain their own slot's data distribution and schedule.
        replay = self.replay_buffer
        total = self.cfg.policy.batch_size
        n = round(total * self.motion_cmd.cfg.motion_fraction)
        sim_motion_count = self.motion_cmd.motion_count
        env_ids = torch.cat((
            torch.randint(sim_motion_count, (n,), device=self.device),
            torch.randint(sim_motion_count, replay.num_envs, (total - n,), device=self.device),
        ))
        times = torch.randint(replay.num_transitions, (total,), device=self.device)
        return replay._storage[env_ids, times]

    def training_metrics(self):
        obs = self.env.get_observations()["full_state"]
        data = self.motion_cmd.robot.data
        i = self.motion_cmd.motion_count
        command = self.motion_cmd.actor_command[i:, 0]
        yaw_command = self.motion_cmd.actor_command[i:, 2]
        twist = yaw_twist(data.root_link_quat_w[i:], data.root_link_lin_vel_w[i:], data.root_link_ang_vel_w[i:])
        return {
            "velocity_mae_mps": (twist[:, 0] - command).abs().mean(),
            "yaw_rate_mae_rps": (twist[:, 2] - yaw_command).abs().mean(),
            "yaw_rate_command_abs_rps": yaw_command.abs().mean(),
            "velocity_command_mps": command.mean(),
            "velocity_realized_mps": twist[:, 0].mean(),
            "velocity_zero_fraction": (command == 0.).float().mean(),
            "velocity_falls": self.env.unwrapped.termination_manager.get_term("velocity_fall")[i:].sum(),
            "state_finite": torch.isfinite(obs).all(),
        }


def config_for_training(args):
    cfg = official.SuperMimicRunnerCfg(
        actor_obs="proprio", history_length=1, max_iterations=args.iterations,
        save_interval=args.save_interval, log_interval=args.log_interval, sampling_mode="uniform",
        slot_mix={"motion": 1. - args.velocity_fraction, "velocity": args.velocity_fraction},
        latent_bc_weight=0., run_name="v10-hold-forward",
    )
    cfg.wm.batch_size, cfg.wm.num_batches = args.wm_batch, args.wm_batches
    cfg.policy.batch_size, cfg.policy.horizon = args.policy_batch, args.horizon
    if args.smoke:
        cfg.wm.batch_size, cfg.wm.num_batches, cfg.wm.horizon = 16, 1, 3
        cfg.policy.batch_size, cfg.policy.horizon = 16, 4
        cfg.log_interval = 1
    return cfg


def sha256(path: Path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def atomic_save(value, path: Path):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as file:
        torch.save(value, file)
        file.flush()
        os.fsync(file.fileno())
    temp.replace(path)


def checkpoint(runner, iteration, updates, job):
    policy = runner.policy_learner
    return {
        "format": FORMAT, "iteration": iteration, "updates": updates, "job": job,
        "actor": policy.actor.state_dict(), "critic": policy.critic.state_dict(),
        "world_model": runner._wm.bundle(), "rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(runner.device) if torch.device(runner.device).type == "cuda" else None,
        "optimizer": {
            "actor": [opt.state_dict() for opt in policy.actor_optimizers],
            "critic": [opt.state_dict() for opt in policy.critic_optimizers],
            "world_model": [opt.state_dict() for opt in runner.world_model_learner.optimizers],
        },
    }


def warm_start(runner, source: Path):
    device = runner.device
    actor = runner.policy_learner.actor
    if source.is_file():
        saved = torch.load(source, map_location="cpu", weights_only=True)
        if saved["format"] != FORMAT:
            raise ValueError("Warm-start checkpoint format does not match")
        actor.load_state_dict(saved["actor"], strict=True)
        runner._wm.load_bundle(saved["world_model"])
        print(f"Warm start loaded actor and WM from iteration {saved['iteration']} at {source}.", flush=True)
        return {str(source): sha256(source)}

    weights = torch.load(source / "actor.pt", map_location=device, weights_only=True)
    weights = {key: value for key, value in weights.items() if ".velocity." not in key}
    missing, unexpected = actor.load_state_dict(weights, strict=False)
    if unexpected or set(missing) != {key for key in actor.state_dict() if ".velocity." in key}:
        raise RuntimeError(f"Incompatible F26 actor: missing={missing}, unexpected={unexpected}")
    runner._wm.load_bundle(torch.load(source / "world_model.pt", map_location=device, weights_only=True))
    print(f"Warm start loaded WM and motion actor weights from {source}; velocity encoder starts fresh.", flush=True)
    return {str(source / name): sha256(source / name) for name in ("actor.pt", "world_model.pt")}


def validate_resume_job(previous, current):
    # The sim and replay buffer are rebuilt on resume. Trainable tensors and
    # optimizer state depend on the model and learner batch, not the env count.
    if previous | {"envs": current["envs"]} != current:
        raise ValueError("Resume checkpoint training configuration does not match")


def resume(runner, saved, job):
    if saved["format"] != FORMAT:
        raise ValueError("Resume checkpoint format does not match")
    validate_resume_job(saved["job"], job)
    runner._wm.load_bundle(saved["world_model"])
    policy = runner.policy_learner
    policy.actor.load_state_dict(saved["actor"])
    policy.critic.load_state_dict(saved["critic"])
    groups = {"actor": policy.actor_optimizers, "critic": policy.critic_optimizers,
              "world_model": runner.world_model_learner.optimizers}
    for name, optimizers in groups.items():
        for optimizer, state in zip(optimizers, saved["optimizer"][name], strict=True):
            optimizer.load_state_dict(state)
    torch.set_rng_state(saved["rng"].cpu())
    if saved["cuda_rng"] is not None:
        torch.cuda.set_rng_state(saved["cuda_rng"].cpu(), runner.device)
    return saved["iteration"], saved["updates"]


def train(runner, args, job, *, milestones=()):
    cfg = runner.cfg
    directory = args.training_dir
    path = directory / "checkpoint.pt"
    if args.resume:
        saved = torch.load(path, map_location=runner.device, weights_only=True)
        first_iteration, updates = resume(runner, saved, job)
        configuration = directory / "run_config.json"
        run_config = json.loads(configuration.read_text())
        old_envs = saved["job"]["envs"]
        if old_envs != job["envs"]:
            run_config.setdefault("environment_count_history", []).append(
                {"after_iteration": first_iteration, "previous": old_envs, "envs": job["envs"]}
            )
            print(f"Rebuilding simulation and replay with {job['envs']} environments "
                  f"from iteration {first_iteration} ({old_envs} environments).", flush=True)
        run_config.update(job, target_iterations=cfg.max_iterations)
        configuration.write_text(json.dumps(run_config, indent=2) + "\n")
        del saved
    else:
        initialization = None
        if args.warm_start:
            source = args.warm_start.resolve(strict=True)
            initialization = warm_start(runner, source)
        first_iteration, updates = 0, 0
        run_config = job | {"target_iterations": cfg.max_iterations, "warm_start": initialization}
        (directory / "run_config.json").write_text(json.dumps(run_config, indent=2) + "\n")
    if first_iteration >= cfg.max_iterations:
        print(f"Checkpoint already completed {first_iteration} iterations.", flush=True)
        return

    stop = False

    def request_stop(_signum, _frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    runner.env.reset()
    ratio = official.Ratio(runner.env.num_envs / cfg.wm.num_batches / cfg.wm.batch_size
                           / cfg.wm.horizon * cfg.replay_ratio)
    losses = {}
    started = time.monotonic()
    print(f"Starting at iteration {first_iteration} with target {cfg.max_iterations}.", flush=True)
    with (directory / "metrics.jsonl").open("a", buffering=1) as log:
        for iteration in range(first_iteration + 1, cfg.max_iterations + 1):
            runner.step()
            for _ in range(ratio(iteration)):
                if runner.replay_buffer.num_transitions < cfg.wm.horizon:
                    continue
                wm_batches = (runner.replay_buffer.sample(cfg.wm.horizon, cfg.wm.batch_size)
                              for _ in range(cfg.wm.num_batches))
                losses.update(runner.world_model_learner.update(wm_batches))
                if iteration > args.warmup:
                    starts = (runner.sample_policy_start() for _ in range(cfg.policy.num_batches))
                    losses.update(runner.policy_learner.update(starts))
                updates += 1

            milestone = iteration in milestones
            save = stop or milestone or iteration == cfg.max_iterations or iteration % cfg.save_interval == 0
            if save or iteration == first_iteration + 1 or iteration % cfg.log_interval == 0:
                metrics = {key: float(value) for key, value in (runner.training_metrics() | losses).items()}
                if not all(map(math.isfinite, metrics.values())) or not metrics["state_finite"]:
                    raise RuntimeError(f"Non-finite training at iteration {iteration}: {metrics}")
                record = {"iteration": iteration, "updates": updates,
                          "seconds": round(time.monotonic() - started, 2), **metrics}
                log.write(json.dumps(record) + "\n")
                print(json.dumps(record), flush=True)
            if save:
                atomic_save(checkpoint(runner, iteration, updates, job), path)
                if milestone:
                    os.link(path, directory / f"checkpoint-{iteration:05d}.pt")
                print(f"Saved iteration {iteration} to {path}", flush=True)
            if stop:
                return


def check_observations(runner, robot: Path):
    obs, _ = runner.env.reset()
    base = runner.env.unwrapped
    term = runner.motion_cmd
    if STAND["joints"] is not None:
        # The 0 m/s style bin and stand resets use the stand clip, matched to the robot by joint name.
        stand = term.stand_joint_pos
        torch.testing.assert_close(term.style[0, 0, :len(stand)], stand / .25)
        ids = term.rows[term.velocity_row][:1]
        term.cfg.evaluation = True  # evaluation resets every velocity row to the stand pose
        try:
            term._resample_command(ids)
        finally:
            term.cfg.evaluation = False
        torch.testing.assert_close(term.robot.data.joint_pos[ids[0]], stand, rtol=0., atol=1e-5)
        torch.testing.assert_close(term.robot.data.root_link_pos_w[ids[0], 2] - base.scene.env_origins[ids[0], 2],
                                   stand.new_tensor(STAND["height"]), rtol=0., atol=1e-5)
    # Include an unclipped high-speed value and an exact stop.
    term.schedule[term.motion_count:, 0] = torch.linspace(0., 2.7, base.num_envs - term.motion_count,
                                                        device=base.device)
    term.schedule[term.motion_count:, 4] = torch.linspace(-1., 1., base.num_envs - term.motion_count,
                                                        device=base.device)  # include both turn directions
    sensor = velocity_sensor(base, noisy=False)
    state = obs["full_state"]
    rep = runner._representation.represent(state)
    aux = runner._representation.extract_aux_state(state)
    ctx = runner._sim_context.read(base)
    tf = runner._build_sim_obs_td(rep, aux, sensor, term.time_steps, ctx)
    torch.testing.assert_close(tf["goal_velocity"], sensor[:, 90:] / sensor.new_tensor(COMMAND_SCALE),
                               rtol=0., atol=1e-6)
    wm = runner.wm_env
    imagined = wm.reset(tf.select().update({
        "state": state, "prev_action": base.action_manager.action, "sim_ctx": ctx,
        "motion_time": term.time_steps, "cmd_schedule": term.schedule,
    }))
    torch.testing.assert_close(imagined["goal_velocity"], tf["goal_velocity"], rtol=0., atol=1e-6)
    torch.testing.assert_close(imagined["history"][:, 0, 90:], sensor[:, 90:], rtol=0., atol=1e-6)
    kin = runner._representation.imagined_actor(rep, aux, wm.joint_state, base.action_manager.action,
                                                term.motion, term.time_steps, noisy=False,
                                                command=tf["goal_velocity"])
    torch.testing.assert_close(kin, sensor, rtol=3e-4, atol=3e-4)
    torch.testing.assert_close(wm_upper_gravity(runner._representation, rep, aux, wm.joint_state),
                               sim_upper_gravity(base), rtol=3e-4, atol=3e-4)
    if GAIT["speeds"] is not None:
        for imagined_term, sim_term in zip(wm_feet(runner._representation, rep, aux, wm.joint_state), sim_feet(base)):
            torch.testing.assert_close(imagined_term, sim_term, rtol=1e-3, atol=1e-3)
    native_model = build_spec(robot, locomotion=True).compile()
    native = mujoco.MjData(native_model)
    for i, command in enumerate(tf["goal_velocity"].cpu()):
        native.qpos[:] = base.sim.data.qpos[i].cpu().numpy()
        native.qvel[:] = base.sim.data.qvel[i].cpu().numpy()
        mujoco.mj_forward(native_model, native)
        native_actor = read_mujoco_actor(native_model, native, torch.zeros(26), command)
        torch.testing.assert_close(native_actor, sensor[i].cpu(), rtol=3e-4, atol=3e-4)
    with torch.no_grad():
        actor = runner.policy_learner.actor.eval()
        action = actor(tf)
        following, reward, done = wm.step(action)
        assert base.step_dt == .02 and sensor.shape == (base.num_envs, 93) and action.shape[-1] == 26
        assert torch.isfinite(reward).all() and torch.isfinite(done).all()
        torch.testing.assert_close(following["history"][:, 0, 90:] /
                                   sensor.new_tensor(COMMAND_SCALE), following["goal_velocity"],
                                   rtol=0., atol=1e-6)
        stepped, sim_reward, _, _ = runner.env.step(action)
        sim_command = stepped["actor"][:, 90:] / sensor.new_tensor(COMMAND_SCALE)
        torch.testing.assert_close(sim_command, term.actor_command, rtol=0., atol=1e-6)
        assert torch.isfinite(sim_reward).all()
    print(f"Verified command and 93→26 F26 parity across Warp, world model, and native MuJoCo "
          f"for {len(term.motion.motion_names)} clips.", flush=True)


def main():
    global STYLE_CLIPS, STYLE_CYCLES, STYLE_IGNORE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", required=True, type=Path)
    parser.add_argument("--motions", required=True, type=Path, help="A directory of labeled 50 Hz NPZ clips.")
    parser.add_argument("--training-dir", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--envs", default=512, type=int)
    parser.add_argument("--iterations", default=100_000, type=int)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--velocity-fraction", default=.5, type=float)
    parser.add_argument("--max-speed", type=float, default=1.5, help="Maximum sampled forward speed in m/s.")
    parser.add_argument("--max-yaw-rate", type=float, default=.8, help="Maximum sampled |yaw rate| in rad/s.")
    parser.add_argument("--turn-fraction", type=float, default=.5, help="Share of moving schedules that also turn.")
    parser.add_argument("--strong-turn-reward", action="store_true",
                        help="Yaw-rate tracking term 1.0*exp(-(e/.4)^2) instead of .35*exp(-(e/.75)^2).")
    parser.add_argument("--wm-batch", default=1024, type=int)
    parser.add_argument("--wm-batches", default=4, type=int)
    parser.add_argument("--policy-batch", default=1024, type=int)
    parser.add_argument("--horizon", default=24, type=int)
    parser.add_argument("--warmup", default=500, type=int, help="Initial world-model-only iterations.")
    parser.add_argument("--save-interval", default=500, type=int)
    parser.add_argument("--log-interval", default=100, type=int)
    init = parser.add_mutually_exclusive_group()
    init.add_argument("--warm-start", type=Path, help="F26 checkpoint file or original checkpoint directory.")
    init.add_argument("--resume", action="store_true", help="Continue from checkpoint.pt in the same run directory.")
    parser.add_argument("--upright-body", choices=("pelvis", "torso", "both"), default="pelvis",
                        help="Velocity-row upright reward basis: pelvis orientation (original), the upper IMU, or both (half weight each).")
    parser.add_argument("--upright-weight", default=.35, type=float, help="Upright weight with --upright-body torso or both.")
    parser.add_argument("--upright-sigma", default=.17, type=float,
                        help="Kernel width on |g - g_rest| (≈ tilt in rad) with --upright-body torso or both.")
    parser.add_argument("--stand-pose", type=Path, help="Still 50 Hz clip used as the 0 m/s stand pose.")
    parser.add_argument("--style-motions", type=Path,
                        help="Folder of clips (also in --motions, symlinks allowed) the velocity style bins use.")
    parser.add_argument("--style-cycles", type=Path,
                        help="JSON of one gait cycle per speed bin (clip, start, end) used as the velocity style bins.")
    parser.add_argument("--gait-targets", type=Path, help="targets JSON (smoothed swing height / step spacing per speed).")
    parser.add_argument("--gait-height-weight", default=.5, type=float)
    parser.add_argument("--gait-spacing-weight", default=.5, type=float)
    parser.add_argument("--gait-stand-weight", default=.25, type=float)
    parser.add_argument("--style-ignore-joints", default="",
                        help="Comma-separated joints left out of the style comparison, e.g. left_wrist_joint,right_wrist_joint")
    parser.add_argument("--default-pose", choices=tuple(DEFAULT_POSES), default="zero",
                        help="Init pose; actor motor positions and motor targets are relative to it.")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not (0 < args.max_yaw_rate <= 3 and 0 <= args.turn_fraction <= 1):
        parser.error("--max-yaw-rate must be in (0, 3] and --turn-fraction in [0, 1]")
    TURN.update(max_yaw_rate=args.max_yaw_rate, fraction=args.turn_fraction,
                **({"weight": 1., "sigma": .4} if args.strong_turn_reward else {}))
    if args.smoke:
        args.warmup = 0
    if not args.check and args.training_dir is None:
        parser.error("--training-dir is required for training")
    if args.training_dir:
        args.training_dir = args.training_dir.resolve()
        if args.resume and not (args.training_dir / "checkpoint.pt").is_file():
            parser.error("Resume requires checkpoint.pt in --training-dir")
        if not args.resume and not args.check and args.training_dir.exists():
            if (args.training_dir / "run_config.json").exists() or (args.training_dir / "checkpoint.pt").exists():
                parser.error("Use a new training directory, or --resume")
    args.robot = args.robot.resolve(strict=True)
    try:
        set_default_pose(args.default_pose)
        configure_upright(args.robot, args.upright_body, args.upright_weight, args.upright_sigma)
        configure_stand(args.stand_pose.resolve(strict=True) if args.stand_pose else None)
        configure_gait(args.gait_targets.resolve(strict=True) if args.gait_targets else None,
                       args.gait_height_weight, args.gait_spacing_weight, args.gait_stand_weight)
        if args.style_motions:
            STYLE_CLIPS = {path.resolve() for path in args.style_motions.resolve(strict=True).glob("*.npz")}
            if not STYLE_CLIPS:
                raise ValueError(f"No NPZ clips in {args.style_motions}")
    except ValueError as error:
        parser.error(str(error))
    src = args.motions.resolve(strict=True)
    paths = sorted(str(path) for path in src.glob("*.npz")) if src.is_dir() else [str(src)]
    if not paths:
        parser.error(f"No motion NPZ files found in {src}")
    table, _ = load_tables(paths)
    positive = table[:, 0][table[:, 0] > .07]
    if not len(positive):
        parser.error("No forward-moving labels found")
    upper = float(np.quantile(positive, .99))
    max_speed = upper if args.max_speed is None else args.max_speed
    if not math.isfinite(max_speed) or not 0. <= max_speed <= float(positive.max()) or max_speed < .15:
        parser.error(f"--max-speed must be between 0.15 and {positive.max():.3f} m/s for these motions")
    STYLE_IGNORE = tuple(name for name in args.style_ignore_joints.split(",") if name)
    if args.style_cycles:
        if args.style_motions:
            parser.error("Use --style-cycles or --style-motions, not both")
        try:
            STYLE_CYCLES = load_style_cycles(args.style_cycles.resolve(strict=True), max_speed)
        except (ValueError, KeyError, FileNotFoundError) as error:
            parser.error(str(error))
    if args.check:
        args.envs = 4
    cfg = config_for_training(args)
    frac = 1. - args.velocity_fraction
    if not (0. < frac < 1.) or any(not 1 <= round(size * frac) < size
                                   for size in (args.envs, cfg.policy.batch_size)):
        parser.error("Both slots need at least one sim environment and policy batch row")
    if args.warmup < 0 or min(cfg.save_interval, cfg.log_interval, cfg.max_iterations, cfg.wm.num_batches,
           cfg.wm.batch_size, cfg.policy.horizon) < 1 or cfg.policy.horizon * cfg.policy.batch_size < 4:
        parser.error("Invalid batch size, horizon, iteration count or save/log interval")

    device = setup_device(args.device)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    env = create_env(velocity_env_cfg(args.robot, paths, max_speed, frac, args.seed, check=args.check),
                     args.envs, device)
    env.clip_actions = 100.
    try:
        with velocity_hooks():
            runner = VelocityRunner(env, cfg, TASK_ID, None, device)
        if args.check:
            check_observations(runner, args.robot)
            return
        directory = args.training_dir
        directory.mkdir(parents=True, exist_ok=True)
        job = {
            "format": FORMAT, "seed": args.seed, "envs": args.envs, "max_speed": max_speed, "turn": dict(TURN),
            "slot_mix": cfg.slot_mix, "latent_dim": cfg.latent_dim, "actor_hidden_dims": list(cfg.actor_hidden_dims),
            "motion_goal_dim": runner.policy_learner.actor.task_specs[0].goal_dim,
            "wm_batch": cfg.wm.batch_size, "wm_batches": cfg.wm.num_batches, "wm_horizon": cfg.wm.horizon,
            "policy_batch": cfg.policy.batch_size, "policy_horizon": cfg.policy.horizon,
            "world_model_only_iterations": args.warmup,
            "robot_sha256": sha256(args.robot),
            "motion_sha256": {Path(path).name: sha256(Path(path)) for path in paths},
            # Only non-default upright settings are recorded, so older runs still resume unchanged.
            **({"upright": {"body": UPRIGHT["body"], "weight": UPRIGHT["weight"], "sigma": UPRIGHT["sigma"]}}
               if UPRIGHT["body"] != "pelvis" else {}),
            **({"style_motions": str(args.style_motions.resolve()), "style_clips": len(STYLE_CLIPS)}
               if STYLE_CLIPS is not None else {}),
            **({"style_cycles": {"path": str(args.style_cycles.resolve()), "sha256": sha256(args.style_cycles.resolve()),
                                 "bins": STYLE_CYCLES}} if STYLE_CYCLES is not None else {}),
            **({"gait": {"targets": str(args.gait_targets.resolve()), "sha256": sha256(args.gait_targets.resolve()),
                         "height": GAIT["height"], "spacing": GAIT["spacing"], "stand": GAIT["stand"],
                         **({"height_weight": GAIT["height_weight"].tolist()} if GAIT["height_weight"] is not None else {})}}
               if GAIT["speeds"] is not None else {}),
            **({"style_ignore_joints": list(STYLE_IGNORE)} if STYLE_IGNORE else {}),
            **({"default_pose": DEFAULT["name"]} if DEFAULT["name"] != "zero" else {}),
            **({"stand_pose": {"path": STAND["path"], "sha256": sha256(Path(STAND["path"])), "height": STAND["height"]}}
               if STAND["path"] else {}),
        }
        train(runner, args, job)
    finally:
        env.close()


if __name__ == "__main__":
    main()
