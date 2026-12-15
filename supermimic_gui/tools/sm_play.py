#!/usr/bin/env python3
"""Play a SuperMimic policy trained by sm_train.py in the MuJoCo-Warp simulator, without W&B.

Same as the upstream supermimic/src/supermimic/scripts/play.py, but the run config and checkpoints come from a
local run folder (run_config.json, world_model.pt, actor.pt) and the Viser web viewer binds to a chosen
host/port so the GUI can embed it.

  uv run --project supermimic python supermimic_gui/tools/sm_play.py --run-dir runs/my_run --port 8090
"""
import argparse
import glob
import json
import os
from pathlib import Path


def motion_list(spec):
    if spec is None:
        return []
    if isinstance(spec, list):
        return [os.path.expanduser(s) for s in spec]
    spec = os.path.expanduser(str(spec))
    if "," in spec:
        return [s.strip() for s in spec.split(",") if s.strip()]
    if any(c in spec for c in "*?[]"):
        return sorted(glob.glob(spec))
    if os.path.isdir(spec):
        return sorted(glob.glob(os.path.join(spec, "**", "*.npz"), recursive=True))
    return [spec]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--checkpoint", help="folder with world_model.pt + actor.pt (default: the run folder = latest)")
    p.add_argument("--motion-file", help="npz file, folder, glob or comma list (default: the training motions)")
    p.add_argument("--viewer", choices=["viser", "native"], default="viser")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8090)
    p.add_argument("--device")
    p.add_argument("--initial-task", choices=["motion", "velocity"], default="motion")
    p.add_argument("--num-steps-rollout", type=int, default=1000000)
    a = p.parse_args()

    run_dir = Path(a.run_dir).resolve()
    ckpt = Path(a.checkpoint).resolve() if a.checkpoint else run_dir
    run_cfg = json.loads((run_dir / "run_config.json").read_text())
    task_id = run_cfg["task_id"]

    import mjlab.tasks  # noqa: F401
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg
    from mjlab.utils.torch import configure_torch_backends

    import supermimic.tasks  # noqa: F401
    from supermimic.runners.run_config import check_representation_matches, load_runner_cfg
    from supermimic.runners.supermimic_runner import build_actor, build_world_model
    from supermimic.scripts.viewers import SuperMimicNativeViewer, SuperMimicViserViewer, create_wm_vis_model

    configure_torch_backends()
    device = a.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    runner_cfg = load_runner_cfg(run_cfg)
    check_representation_matches(task_id, runner_cfg.representation)

    env_cfg = load_env_cfg(task_id, play=True)
    env_cfg.scene.num_envs = 1
    env_cfg.observations["actor"].enable_corruption = True  # as upstream play.py
    files = motion_list(a.motion_file) or motion_list(run_cfg.get("motion_file"))
    missing = [f for f in files if not os.path.exists(f)]
    if not files or missing:
        raise SystemExit(f"[ERROR] motion files not found: {missing or a.motion_file or run_cfg.get('motion_file')}")
    env_cfg.commands["motion"].motion_file = files
    motion_names = [Path(f).stem for f in files]
    print(f"[INFO] {task_id}: {len(files)} motion(s), checkpoint {ckpt}, device {device}")

    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device=device))
    wm = build_world_model(runner_cfg, env, device)
    try:
        wm.load_bundle(torch.load(ckpt / "world_model.pt", map_location=device))
        actor = build_actor(runner_cfg, wm, device)
        actor.load_state_dict(torch.load(ckpt / "actor.pt", map_location=device))
    except RuntimeError as exc:
        if "size mismatch" not in str(exc) and "Missing key" not in str(exc):
            raise
        raise SystemExit(
            f"[ERROR] {ckpt} does not fit the installed SuperMimic version.\n"
            "        SuperMimic 2026-12-09 (278681e) changed the actor input, so runs trained with the earlier\n"
            "        version (5fb9229) no longer load. Train a new run, or play this one with the old code:\n"
            "        git -C supermimic checkout 5fb9229  (back to the current version: git submodule update)"
        ) from None
    wm.dynamics.eval()
    actor.eval()
    wm_vis_model = create_wm_vis_model(env.unwrapped.sim.mj_model)
    common = dict(env=env, actor=actor, dynamics=wm.dynamics, representation=wm.representation,
                  wm_vis_model=wm_vis_model, num_steps_rollout=a.num_steps_rollout, sim_context=wm.sim_context,
                  task_specs=actor.task_specs, initial_task=a.initial_task)
    if a.viewer == "native":
        print("[INFO] Starting native MuJoCo viewer window")
        SuperMimicNativeViewer(**common).run()
    else:
        import viser

        server = viser.ViserServer(host=a.host, port=a.port, label="SuperMimic")
        print(f"[INFO] Viser viewer: http://{a.host}:{a.port}", flush=True)
        SuperMimicViserViewer(motion_names=motion_names, viser_server=server, **common).run()
    env.close()


if __name__ == "__main__":
    main()
