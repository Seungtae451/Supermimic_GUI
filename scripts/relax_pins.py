#!/usr/bin/env python3
"""Make a pinned constraints file installable from the package index this machine can actually reach.

setup.sh installs each environment with the exact versions of the upstream lockfiles (as uv constraints). Company
PyPI mirrors are often behind or filtered, so some of those exact versions may not exist there ("No solution found
... there is no version of setuptools==82.0.0"). This script asks uv, before installing, which pinned versions the
index (plus wheels/ find-links) can serve:

  1. resolve every pin on its own (`uv pip compile --no-deps`, Linux x86_64, the env's Python version);
  2. each pin uv reports as unavailable is removed from the constraints and written to an overrides file as the bare
     "name<=pinned", which replaces the exact pin everywhere (the project's own pyproject pin included), so uv picks
     the newest version the index has that is not newer than the tested one (mirrors lag behind PyPI);
  3. repeat until everything that is left resolves.

Prints what was relaxed. Exit 1 if a package that must stay exact (torch in CUDA 12 mode) is unavailable.

  python3 scripts/relax_pins.py --cons cons.txt --overrides ov.txt --python 3.13 [--keep torch] -- <extra uv args>
"""
import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

NAME = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)(\[[^\]]*\])?\s*==")
_PKG = r"([A-Za-z0-9][A-Za-z0-9._-]*)(?:\[[^\]]*\])?(?:\{[^}]*\})?"  # name[extras]{markers}, as uv prints it
MISSING = [
    re.compile(r"there is no version of " + _PKG + r"\s*==", re.I),
    re.compile(r"no version of " + _PKG + r"\s*==", re.I),
    re.compile(_PKG + r"==\S+ (?:was|were) not found in the (?:package registry|provided package locations)", re.I),
    re.compile(r"hint: `([A-Za-z0-9][A-Za-z0-9._-]*)` was filtered by", re.I),
    re.compile(r"only " + _PKG + r"\s*[<>=!~]", re.I),
]


def norm(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def pins(lines):
    out = {}
    for i, line in enumerate(lines):
        m = NAME.match(line)
        if m:
            out.setdefault(norm(m.group(1)), []).append(i)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cons", required=True, help="constraints file, rewritten in place")
    p.add_argument("--overrides", required=True, help="overrides file; relaxed names are appended")
    p.add_argument("--python", required=True, help="Python version of the target env, e.g. 3.13")
    p.add_argument("--uv", default="uv")
    p.add_argument("--keep", nargs="*", default=[], help="packages whose exact pin must not be relaxed")
    p.add_argument("uv_args", nargs="*", help="extra uv args after --, e.g. --index-url ... --find-links ...")
    a = p.parse_args()

    cons = Path(a.cons)
    lines = cons.read_text().splitlines()
    keep = {norm(k) for k in a.keep}
    relaxed = []
    for _ in range(400):
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as req:
            req.write("\n".join(lines) + "\n")
        cmd = [a.uv, "pip", "compile", "--quiet", "--no-deps", "--no-header", "--python-version", a.python,
               "--python-platform", "x86_64-manylinux_2_28", "-o", "/dev/null", req.name, *a.uv_args]
        r = subprocess.run(cmd, capture_output=True, text=True)
        Path(req.name).unlink(missing_ok=True)
        if r.returncode == 0:
            break
        text = r.stderr + r.stdout
        index = pins(lines)
        bad = next((norm(m.group(1)) for rx in MISSING for m in rx.finditer(text) if norm(m.group(1)) in index), None)
        if bad is None:
            print(text.strip())
            print("[relax_pins] uv could not resolve the pins and the reason is not a missing version (see above).")
            return 1
        if bad in keep:
            print(text.strip())
            print(f"[relax_pins] {bad} must stay at its pinned version but the package index does not have it.")
            return 1
        pinned = [lines[i].split(";")[0].strip() for i in index[bad]]
        lines = [l for i, l in enumerate(lines) if i not in set(index[bad])]
        relaxed.append((bad, pinned[0]))
    else:
        print("[relax_pins] gave up after 400 rounds")
        return 1

    cons.write_text("\n".join(lines) + "\n")
    if relaxed:
        with open(a.overrides, "a") as f:
            for name, pin in relaxed:
                f.write(f"{name}<={pin.split('==', 1)[1].strip()}\n")
        print(f"[relax_pins] {len(relaxed)} pinned version(s) are not on this package index; using the newest older version instead:")
        for name, pin in relaxed:
            print(f"    {pin}")
    else:
        print("[relax_pins] all pinned versions are available")
    return 0


if __name__ == "__main__":
    sys.exit(main())
