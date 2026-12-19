#!/usr/bin/env python3
"""F26 "soma" (base pipeline) run folder -> the GUI's robot_data folders, plus retarget_methods.json.

After f26_base/qa.py: copies <run>/motions50/<clip_id>.npz (50 Hz, velocity_command, stretched) to
<out-dir>/<rel>.npz and the grounded SOMA CSV to <csv-dir>/<rel>.csv. Clips that QA excluded are still copied so
they can be viewed, but are recorded with qa_ok=false; the GUI leaves them out of F26 training.

    f26_publish.py --run runs/f26_retarget/<stamp> --out-dir Data/robot_data/humanoid_v10_f26/npz \
        --csv-dir Data/robot_data/humanoid_v10_f26/csv --clips-json '{"kimodo__wave_00": "kimodo/wave_00"}'
"""
import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--run", type=Path, required=True)
p.add_argument("--out-dir", type=Path, required=True)
p.add_argument("--csv-dir", type=Path, required=True)
p.add_argument("--clips-json", required=True, help='{"clip_id": "output/rel/path"}')
a = p.parse_args()

clips = json.loads(a.clips_json)
qa = json.loads((a.run / "qa.json").read_text())
conversion_failed = json.loads((a.run / "conversion_failed.json").read_text())
factor = {r["clip"]: float(r["factor"]) for r in csv.DictReader(open(a.run / "stretch_factors.csv"))}
record = a.out_dir.parent / "retarget_methods.json"
methods = json.loads(record.read_text()) if record.is_file() else {}
failed = []
for cid, rel in clips.items():
    src = a.run / "motions50" / f"{cid}.npz"
    if not src.is_file():
        failed.append(rel)
        print(f"[F26] {rel}: failed: {conversion_failed.get(cid, 'no 50 Hz clip produced')}", flush=True)
        continue
    dst = a.out_dir / f"{rel}.npz"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    csv_dst = a.csv_dir / f"{rel}.csv"
    csv_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(a.run / "grounded" / f"{cid}.csv", csv_dst)
    reasons = qa["excluded"].get(cid, [])
    methods[rel] = {"method": "soma", "pipeline": "base (torsofix + arm-contact clear + grounding + stretch + QA)",
                    "contact_repair": True, "stretch": factor.get(cid, 1.0), "qa_ok": not reasons,
                    "qa_reasons": reasons, "qa_warnings": qa.get("warnings", {}).get(cid, []), "run": str(a.run)}
    print(f"[F26] {rel}: QA {'ok' if not reasons else 'EXCLUDED from training: ' + '; '.join(reasons)}"
          f" | stretch x{factor.get(cid, 1.0):.2f}", flush=True)
record.write_text(json.dumps(methods, indent=1, sort_keys=True) + "\n")
if failed:
    sys.exit(f"{len(failed)} clip(s) failed: {', '.join(failed)}")
print(f"[F26] {len(clips)} clip(s) ready in {a.out_dir}", flush=True)
