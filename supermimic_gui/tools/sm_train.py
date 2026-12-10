#!/usr/bin/env python3
"""Run the official SuperMimic trainer (supermimic/src/supermimic/scripts/train.py) for the GUI, fully local.

Run inside the supermimic uv environment, e.g.
  uv run --project supermimic python supermimic_gui/tools/sm_train.py --run-dir runs/my_run -- \
      SuperMimic-GenCoord-G1 --motion-file "Data/robot_data/unitree_g1/npz/*.npz" --num-envs 4096

What this wrapper adds on top of the upstream trainer (which is left unmodified):
  * Weights & Biases runs offline (WANDB_MODE=offline, files under <run-dir>/wandb); nothing is uploaded and no
    W&B account is needed. The upstream checkpoint-artifact upload is replaced by a local snapshot copy.
  * Checkpoints go to <run-dir>/ (world_model.pt, actor.pt, critic.pt, *.onnx) instead of logs/<task>/<time>/,
    with snapshots in <run-dir>/checkpoints/iter_<N>/ (last --keep snapshots kept).
  * <run-dir>/run_config.json holds the task id, the runner config and the motion files, so sm_play.py can
    rebuild the policy without W&B.
  * Every logged row is appended to <run-dir>/metrics.jsonl for the GUI's live curves.
"""
import argparse
import dataclasses
import json
import os
import shutil
import sys
import time
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--keep", type=int, default=5, help="checkpoint snapshots to keep (0 = only the latest files)")
    p.add_argument("rest", nargs=argparse.REMAINDER, help="-- <TASK_ID> [train.py args]")
    a = p.parse_args()
    rest = a.rest[1:] if a.rest[:1] == ["--"] else a.rest
    if not rest:
        p.error("give the task id and train.py arguments after --")
    run_dir = Path(a.run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("WANDB_MODE", "offline")
    os.environ.setdefault("WANDB_DIR", str(run_dir))
    os.environ.setdefault("WANDB_SILENT", "true")

    import wandb
    from supermimic.runners import supermimic_runner as R

    state = {"step": 0}
    metrics_path = run_dir / "metrics.jsonl"
    snapshots = []

    def create_log_dir(self):
        print(f"[INFO] Logging to {run_dir}")
        return run_dir

    orig_init = R.SuperMimicRunner._init_wandb

    def init_wandb(self, log_dir):
        motion = self.env.cfg.commands["motion"].motion_file
        cfg = {"task_id": self.task_id, "runner_cfg": dataclasses.asdict(self.cfg), "motion_file": motion,
               "num_envs": getattr(self.env, "num_envs", None), "started": time.strftime("%Y-%m-%d %H:%M:%S")}
        (run_dir / "run_config.json").write_text(json.dumps(cfg, indent=2, default=str))
        orig_init(self, log_dir)
        state["orig_log"] = wandb.log  # wandb.init rebinds wandb.log to the run's log; wrap that one
        wandb.log = log

    state["orig_log"] = wandb.log

    def log(row, step=None, *args, **kwargs):
        if step is not None:
            state["step"] = int(step)
        clean = {"step": state["step"], "time": round(time.time(), 1)}
        for k, v in row.items():
            try:
                clean[k] = float(v)
            except (TypeError, ValueError):
                pass
        with open(metrics_path, "a") as f:
            f.write(json.dumps(clean) + "\n")
        return state["orig_log"](row, step, *args, **kwargs)

    def save_snapshot(files, **_):
        if a.keep <= 0:
            return
        dst = run_dir / "checkpoints" / f"iter_{state['step']:07d}"
        dst.mkdir(parents=True, exist_ok=True)
        for f in files:
            shutil.copy2(f, dst / Path(f).name)
        snapshots.append(dst)
        while len(snapshots) > a.keep:
            shutil.rmtree(snapshots.pop(0), ignore_errors=True)
        print(f"[INFO] Checkpoint snapshot: {dst}")

    R.SuperMimicRunner._create_log_dir = create_log_dir
    R.SuperMimicRunner._init_wandb = init_wandb
    R.log_model_artifact = save_snapshot
    wandb.log = log

    from supermimic.scripts import train

    sys.argv = ["train.py", *rest]
    train.main()


if __name__ == "__main__":
    main()
