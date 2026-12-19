# SuperMimic Trainer GUI — design

## Intent
One local GUI for the whole loop on one RTX 4090: SOMA human motion (BVH) → robot motion (retargeting) →
SuperMimic training → watch the policy in simulation. Same look and run model as subtask_labeling_gui.

## Decisions
- **Robot**: Unitree G1 first (user's choice, 2026-12-10). Both upstreams support G1 out of the box, so all three
  steps run without new robot assets. RB-Y1 later; robot data lives in one `ROBOTS` table.
- **Upstream code as pinned git submodules, unmodified**: `supermimic` (HybridRobotics, official, mjlab-based),
  `mjlab_research` (its required sibling), `soma-retargeter` (NVIDIA, v0.2.1). The unofficial Isaac Lab
  reproduction (zita-ch/supermimic_vibed) was not used: it needs Docker + Isaac Lab and is G1/LAFAN1-specific.
- **Run model**: stdlib `http.server` on 127.0.0.1, HTML in `page.html`; heavy work runs as subprocesses inside each
  upstream's own uv environment (SOMA: Python 3.12; SuperMimic: Python 3.13), so their pinned deps never mix.
  Jobs are line-logged and stoppable (SIGINT → SIGTERM → SIGKILL on the process group).
- **Data hand-off**: SOMA CSV (cm, deg, euler xyz) → mjlab motion npz via our own converter, which reproduces
  mjlab's `csv_to_npz` resampling and velocities but skips its mandatory W&B upload and reads fps from the BVH.
- **No W&B account needed**: `sm_train.py` patches the runner at import time (offline mode, fixed run folder,
  `run_config.json`, `metrics.jsonl`, local snapshots instead of artifact upload). `sm_play.py` rebuilds the
  policy from that folder and serves Viser on a fixed port the page embeds in an iframe.

- **F26 (2026-12-19)**: second `ROBOTS` entry with `kind: f26`, backed by `f26_backend.py`. It does not reimplement F26:
  it runs the user's HR2 scripts (planner-v10/retarget.py, prepare_motions.convert, train_velocity.py,
  export_velocity_onnx.py, play_velocity.py) with paths from `f26_settings.json`. Kimodo clips join the velocity
  policy as reference clips (user's choice); the deliverable is one ONNX per run.

## Verified here (no GPU in the build container)
- Converter on all 10 bundled G1 CSVs; `motion_preview.py` renders a correct G1 pose (OSMesa).
- GUI selftest and a browser walk-through of all three tabs with a fake `uv`.

## Open risks
- Not yet run end to end on the 4090: SOMA batch, SuperMimic training (memory at 4096 envs), Viser embedding.
- `sm_train.py` / `sm_play.py` depend on SuperMimic internals (`_create_log_dir`, `_init_wandb`,
  `log_model_artifact`, viewer kwargs); a submodule bump must recheck them.
