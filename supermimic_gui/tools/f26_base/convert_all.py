"""prepare_motions.py --hold-source, but one clip at a time: a clip whose own (grounded) source pose still
penetrates is skipped and listed in conversion_failed.json instead of aborting the whole folder.
Run with the project .venv from the project root. Usage: convert_all.py UMR_FORMAT_DIR OUT_DIR FAILED.json"""
import json
import sys
from pathlib import Path

sys.path.insert(0, "supermimic-v10")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from prepare_motions import convert  # noqa: E402

src, out, failed_path = (Path(a) for a in sys.argv[1:4])
model = mujoco.MjModel.from_xml_path("soma-v10/umr-v10/v10.xml")
names = [model.joint(j).name for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
out.mkdir(parents=True, exist_ok=True)
failed, frames50 = {}, 0
for path in sorted(src.glob("*.npz")):
    with np.load(path) as m:
        n = len(m["qpos"])
    try:
        frames50 += convert(path, out / path.name, names, n, include_velocity_command=True,
                            duration_scale=1., collision_model=model)
    except ValueError as e:
        failed[path.stem] = str(e)
        (out / path.name).unlink(missing_ok=True)
        print(path.stem, "FAILED:", e, flush=True)
failed_path.write_text(json.dumps(failed, indent=1) + "\n")
print(f"{len(list(out.glob('*.npz')))} converted, {len(failed)} failed, {frames50 / 180000:.3f} h at 50 Hz")
