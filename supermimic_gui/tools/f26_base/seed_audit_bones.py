"""Run camdm-v10/seed_audit.audit_clip on BONES SOMA CSVs. Its source loader only knows 100STYLE/LAFAN, so the
human knee angles come from human_knees.npz (tools/human_knees.py, same 30 Hz frames as the seeds).
Run with the SuperMimic Python from the project root. Usage: seed_audit_bones.py RUN CSV_DIR OUT.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = ["camdm-v10"]
import seed_audit  # noqa: E402

run, csv_dir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
knees = np.load(run / "human_knees.npz")
seed_audit.human_knees = lambda audit: {s: knees[f"{audit['clip_id']}/{s}"] for s in ("left", "right")}
model = seed_audit.mujoco.MjModel.from_xml_path(str(seed_audit.PROJECT / "soma-v10/umr-v10/v10.xml"))
manifest = json.loads((seed_audit.ARM / "reference-manifest.json").read_text())
limits = dict(zip(manifest["joint_names"], manifest["f26_joint_speed_limits_rad_s"], strict=True))
speed_limits = np.array([limits[n] for n in seed_audit.joint_order(model)])
reports = {}
for seed in sorted(csv_dir.glob("*.csv")):
    audit = json.loads((run / "source_audit" / f"{seed.stem}.json").read_text())
    r = reports[seed.stem] = seed_audit.audit_clip(model, seed_audit.seed_track(seed, model), audit, speed_limits)
    print(f"{seed.stem:20s} lim {r['joint_limit_frames']:3d} speed x{r['max_joint_speed_ratio']:.2f} "
          f"floor {r['floor_penetration']['max_mm']:5.1f} self {r['self_penetration']['max_mm']:4.1f} "
          f"snaps L{r['knee_snaps']['left']} R{r['knee_snaps']['right']}", flush=True)
out.write_text(json.dumps({"clips": len(reports), "reports": reports}, indent=2) + "\n")
