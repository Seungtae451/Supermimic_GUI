#!/usr/bin/env python3
"""F26 velocity training set with Kimodo style references: the base motions50 set (bones547-88x3-style30) with its
old style copies (s01..s17 x style18) replaced by copies of the new style clips (f26_style_refs.py motions50), sized
to keep the same style frame share (default: the old set's 29.7 %), plus QA-pass Kimodo clips as ordinary motions.
Writes OUT/motions50 (symlinks, names as train_velocity.py sees them) and OUT/manifest.json.

  python f26_motion_set.py OUT --base BASE/motions50 --style runs/f26_style/<stamp>/motions50 \
      --npz-root Data/robot_data/humanoid_v10_f26/npz --kimodo kimodo/ref_walk_turn --kimodo kimodo/ref_walk_straight
"""
import argparse
import json
import os
import re
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("out", type=Path)
p.add_argument("--base", type=Path, required=True)
p.add_argument("--style", type=Path, required=True)
p.add_argument("--npz-root", type=Path, required=True)
p.add_argument("--kimodo", action="append", default=[], help="folder under --npz-root; its QA-pass clips are added")
p.add_argument("--style-share", type=float, help="style frame share (default: the share of s* copies in --base)")
a = p.parse_args()

frames = lambda path: len(np.load(path)["joint_pos"])  # noqa: E731
OLD_STYLE = re.compile(r"^s\d\d_")
base = sorted(x for x in a.base.glob("*.npz") if not x.name.endswith(".partial.npz"))
old_style = [x for x in base if OLD_STYLE.match(x.name)]
keep = [x for x in base if not OLD_STYLE.match(x.name)]
qa = json.loads((a.npz_root.parent / "retarget_methods.json").read_text())
kimodo = []
for rel_dir in a.kimodo:
    for x in sorted((a.npz_root / rel_dir).glob("*.npz")):
        rel = f"{rel_dir}/{x.stem}"
        if qa.get(rel, {}).get("qa_ok") is True:
            kimodo.append((rel.replace("/", "__") + ".npz", x))  # = f26_backend.clip_id, so GUI picks dedupe
style = sorted(a.style.glob("*.npz"))
if not style or not keep:
    raise SystemExit("empty --style or --base")
f_keep = sum(map(frames, keep)) + sum(frames(x) for _, x in kimodo)
f_style = sum(map(frames, style))
share = a.style_share if a.style_share is not None else sum(map(frames, old_style)) / sum(map(frames, base))
copies = max(1, round(share * f_keep / ((1 - share) * f_style)))
out = a.out / "motions50"
out.mkdir(parents=True, exist_ok=False)
links = [(x.name, x) for x in keep] + kimodo + [(f"s{c:02d}_{x.name}", x) for c in range(1, copies + 1) for x in style]
names = [n for n, _ in links]
assert len(set(names)) == len(names), "duplicate clip names"
for name, src in links:
    os.symlink(src.resolve(), out / name)
total = f_keep + copies * f_style
manifest = {"base": str(a.base.resolve()), "style": str(a.style.resolve()), "kimodo": a.kimodo,
            "clips": len(links), "base_kept": len(keep), "old_style_removed": len(old_style), "kimodo_clips": len(kimodo),
            "style_clips": len(style), "style_copies": copies, "style_share_target": round(share, 4),
            "style_share": round(copies * f_style / total, 4), "minutes": round(total / 50 / 60, 1)}
(a.out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
print(json.dumps(manifest))
