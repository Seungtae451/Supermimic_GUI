#!/usr/bin/env python3
"""SuperMimic Trainer GUI: SOMA human motion -> robot retargeting -> SuperMimic training -> simulation viewer.

Run (from the repository root, after scripts/setup.sh):
    python3 supermimic_gui/supermimic_gui.py            # opens http://127.0.0.1:7870/
Only the Python standard library is needed for the GUI itself. The heavy work runs as subprocesses in the
upstream projects' own uv environments:
    soma-retargeter/   NVIDIA SOMA Retargeter       (BVH -> robot CSV)
    supermimic/        HybridRobotics SuperMimic     (+ sibling mjlab_research/; training and play)
    kimodo/            NVIDIA Kimodo                 (text -> SOMA BVH; optional)
Serves on 127.0.0.1 only.
"""
import argparse
import ast
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import webbrowser
import zipfile
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import f26_backend as F26

GUI_DIR = Path(__file__).resolve().parent
ROOT = GUI_DIR.parent
TOOLS = GUI_DIR / "tools"
SOMA = ROOT / "soma-retargeter"
SUPERMIMIC = ROOT / "supermimic"
MJLAB = ROOT / "mjlab_research"
KIMODO = ROOT / "kimodo"
KIMODO_PY = KIMODO / ".venv" / "bin" / "python"


def kimodo_py():
    """Kimodo's python: the repo's kimodo/.venv, or kimodo_python from f26_settings.json (e.g. an ARM64 install)."""
    if KIMODO_PY.exists():
        return KIMODO_PY
    try:
        return F26.paths()["kimodo_python"]
    except (ValueError, OSError):
        return KIMODO_PY
HUMAN_DIR = ROOT / "Data" / "human_soma_data"
ROBOT_DIR = ROOT / "Data" / "robot_data"
RUNS = ROOT / "runs"
KIMODO_OUT = HUMAN_DIR / "kimodo"
HOLD_G1 = ROOT / "Data" / "hold" / "data" / "g1"  # git clone of rai-opensource/hold (README)
KIMODO_MODELS = {"kimodo-soma-rp": "SOMA-RP v1.2 (권장)", "kimodo-soma-seed": "SOMA-SEED v1.1"}
HF_TOKEN_OK = re.compile(r"^hf_[A-Za-z0-9]{20,}$")
PREVIEWS = RUNS / "previews"
RESERVED = ("previews", "stage", "configs", "kimodo", "f26_retarget", "trash")  # runs/ folders that are not training runs
LOCK = threading.RLock()
NAME_OK = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,80}$")
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\r")

G1_JOINTS = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint", "right_hip_pitch_joint", "right_hip_roll_joint",
    "right_hip_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint", "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint", "left_wrist_roll_joint",
    "left_wrist_pitch_joint", "left_wrist_yaw_joint", "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]

# One entry per robot. Adding a robot (e.g. RB-Y1) = a SOMA Retargeter target (manifest + configs, see
# soma-retargeter/documentation/robot-configurator.md), a registered SuperMimic/mjlab task, its MJCF and joint order.
ROBOTS = {
    "unitree_g1": {
        "label": "Unitree G1 (29 DoF)",
        "soma_target": "unitree_g1",
        "tasks": ["SuperMimic-GenCoord-G1", "SuperMimic-MaxCoord-G1"],
        "xml": MJLAB / "src/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml",
        "joints": G1_JOINTS,
        "plot": ["left_hip_pitch_joint", "left_knee_joint", "waist_yaw_joint", "left_shoulder_pitch_joint",
                 "left_elbow_joint", "right_shoulder_pitch_joint", "right_elbow_joint"],
    },
    # Custom F26 (Humanoid v10): retargeting, training and ONNX export run the user's HR2 tooling (f26_backend.py).
    F26.ROBOT: {
        "label": "F26 (Humanoid v10, 26 DoF)",
        "kind": "f26",
        "tasks": ["F26 속도 정책 (train_velocity → ONNX)"],
        "joints": F26.JOINTS,
        "plot": F26.PLOT,
    },
}
APP = {"port": 0, "gpu": None}


def rel_ok(base, rel):
    """Resolve base/rel and refuse anything that escapes base."""
    path = (base / rel).resolve()
    if path != base.resolve() and base.resolve() not in path.parents:
        raise ValueError("Path outside the allowed folder.")
    return path


def robot_cfg(name):
    if name not in ROBOTS:
        raise ValueError(f"Unknown robot: {name}")
    return ROBOTS[name]


def robot_paths(robot):
    base = ROBOT_DIR / robot
    return base / "csv", base / "npz"


def uv_bin():
    return shutil.which("uv") or next((str(p) for p in (Path.home() / ".local/bin/uv", Path.home() / ".cargo/bin/uv")
                                       if p.exists()), None)


def uv_run(project, *args):
    uv = uv_bin()
    if not uv:
        raise ValueError("uv not found. Run scripts/setup.sh first (it installs uv).")
    return [uv, "run", "--project", str(project), "python", *map(str, args)]


# ----------------------------------------------------------------------------- file info

def bvh_info(path):
    try:
        with open(path, "rb") as f:
            head = f.read(1 << 20)
    except OSError:
        return {}
    if head.startswith(b"version https://git-lfs"):
        return {"lfs": True}
    frames = re.search(rb"Frames:\s*(\d+)", head)
    dt = re.search(rb"Frame Time:\s*([0-9.eE+-]+)", head)
    out = {}
    if frames:
        out["frames"] = int(frames.group(1))
    if dt and float(dt.group(1)) > 0:
        out["fps"] = round(1.0 / float(dt.group(1)), 3)
        if frames:
            out["duration"] = round(out["frames"] / out["fps"], 2)
    return out


def npy_header(zf, name):
    with zf.open(name) as f:
        magic = f.read(8)
        if magic[:6] != b"\x93NUMPY":
            raise ValueError("bad npy")
        hlen = int.from_bytes(f.read(2 if magic[6] == 1 else 4), "little")
        header = ast.literal_eval(f.read(hlen).decode("latin1"))
        return header, f.read(16)


def npz_info(path):
    """Frame count / fps of an mjlab motion .npz using only the standard library."""
    try:
        with zipfile.ZipFile(path) as zf:
            hdr, _ = npy_header(zf, "joint_pos.npy")
            fhdr, raw = npy_header(zf, "fps.npy")
            fps = None
            if fhdr["descr"] in ("<f8", "<f4"):
                import struct
                fps = struct.unpack("<d" if fhdr["descr"] == "<f8" else "<f", raw[:8 if fhdr["descr"] == "<f8" else 4])[0]
            frames = hdr["shape"][0]
            return {"frames": frames, "fps": fps, "duration": round(frames / fps, 2) if fps else None,
                    "dofs": hdr["shape"][1] if len(hdr["shape"]) > 1 else None}
    except (OSError, KeyError, ValueError, zipfile.BadZipFile, SyntaxError):
        return {"error": "unreadable"}


_CMD_CACHE = {}


def npz_command(path):
    """Steady-state forward speed (m/s) and yaw rate (rad/s) of a labeled F26 clip: the mean of its velocity_command
    table over 25-90 % of the clip, skipping the start-up ramp and the end. Standard library only."""
    try:
        key = (str(path), path.stat().st_mtime)
    except OSError:
        return None
    if key in _CMD_CACHE:
        return _CMD_CACHE[key]
    import array
    val = None
    try:
        with zipfile.ZipFile(path) as zf:
            if "velocity_command.npy" in zf.namelist():
                with zf.open("velocity_command.npy") as f:
                    magic = f.read(8)
                    hlen = int.from_bytes(f.read(2 if magic[6] == 1 else 4), "little")
                    hdr = ast.literal_eval(f.read(hlen).decode("latin1"))
                    code = {"<f4": "f", "<f8": "d"}.get(hdr["descr"])
                    shape = hdr["shape"]
                    if code and len(shape) == 2 and shape[1] >= 3 and not hdr.get("fortran_order") and shape[0]:
                        a = array.array(code)
                        a.frombytes(f.read())
                        n, c = shape
                        lo, hi = (int(n * 0.25), max(int(n * 0.25) + 1, int(n * 0.9))) if n >= 20 else (0, n)
                        rows = range(lo, hi)
                        val = {"vx": round(sum(a[i * c] for i in rows) / len(rows), 3),
                               "yaw": round(sum(a[i * c + 2] for i in rows) / len(rows), 3)}
    except (OSError, KeyError, ValueError, zipfile.BadZipFile, SyntaxError, IndexError):
        val = None
    _CMD_CACHE[key] = val
    return val


def list_bvh(robot):
    csv_dir, npz_dir = robot_paths(robot)
    qa = F26.methods_record(npz_dir) if is_f26(robot) else {}
    out = []
    for p in sorted(HUMAN_DIR.rglob("*.bvh")):
        rel = p.relative_to(HUMAN_DIR).with_suffix("").as_posix()
        info = bvh_info(p)
        meta = p.with_suffix(".json")
        if meta.exists():
            m = read_json(meta)
            info["prompt"] = m.get("prompt")
            for k in ("target_speed", "target_yaw_rate", "style", "batch"):
                if m.get(k) is not None:
                    info[k] = m[k]
        npz = npz_dir / f"{rel}.npz"
        item = {"rel": rel, **info, "csv": (csv_dir / f"{rel}.csv").exists(), "npz": npz.exists(),
                "preview": (PREVIEWS / robot / f"{rel}.mp4").exists()}
        if is_f26(robot) and item["npz"]:
            item["meas"] = npz_command(npz)
            if rel in qa:
                item["qa_ok"] = qa[rel].get("qa_ok")
                item["qa_reasons"] = qa[rel].get("qa_reasons")
                item["qa_warnings"] = qa[rel].get("qa_warnings")
        out.append(item)
    return out


def list_motions(robot):
    _, npz_dir = robot_paths(robot)
    out = []
    for p in sorted(npz_dir.rglob("*.npz")) if npz_dir.exists() else []:
        rel = p.relative_to(npz_dir).with_suffix("").as_posix()
        out.append({"rel": rel, "path": str(p), **npz_info(p),
                    "preview": (PREVIEWS / robot / f"{rel}.mp4").exists()})
    return out


def csv_plot(robot, rel, max_points=600):
    csv_dir, _ = robot_paths(robot)
    path = rel_ok(csv_dir, f"{rel}.csv")
    with open(path, encoding="utf-8") as f:
        header = f.readline().strip().split(",")
        rows = [line.split(",") for line in f if line.strip()]
    if not rows:
        raise ValueError("Empty CSV.")
    step = max(1, len(rows) // max_points)
    rows = rows[::step]
    want = ["root_translateZ"] + [j for j in robot_cfg(robot)["plot"] if j in header]
    series = {}
    for name in want:
        i = header.index(name)
        series[name] = [round(float(r[i]) / (100.0 if name == "root_translateZ" else 1.0), 4) for r in rows]
    return {"frames": len(rows) * step, "step": step, "series": series,
            "units": {"root_translateZ": "m", "_": "deg"}}


# ----------------------------------------------------------------------------- runs

class MetricsCache:
    def __init__(self):
        self.files = {}

    def rows(self, path):
        st = path.stat()
        ent = self.files.get(path)
        if ent is None or st.st_size < ent["offset"]:
            ent = self.files[path] = {"offset": 0, "rows": []}
        if st.st_size > ent["offset"]:
            with open(path, "rb") as f:
                f.seek(ent["offset"])
                chunk = f.read()
            cut = chunk.rfind(b"\n") + 1
            for line in chunk[:cut].splitlines():
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict):
                    if "step" not in row and "iteration" in row:  # F26 train_velocity.py metrics
                        row["step"] = row.pop("iteration")
                    ent["rows"].append(row)
            ent["offset"] += cut
        return ent["rows"]


METRICS = MetricsCache()


def run_info(d):
    cfg = {}
    try:
        cfg = json.loads((d / "run_config.json").read_text())
    except (OSError, ValueError):
        pass
    metrics = d / "metrics.jsonl"
    last = {}
    if metrics.exists():
        rows = METRICS.rows(metrics)
        last = rows[-1] if rows else {}
    snaps = sorted(p.name for p in (d / "checkpoints").glob("iter_*") if (p / "actor.pt").exists()) \
        if (d / "checkpoints").exists() else []
    f26 = read_json(d / "gui_request.json").get("robot") == F26.ROBOT
    motion = cfg.get("motion_file")
    n_motion = len(motion) if isinstance(motion, list) else (len(str(motion).split(",")) if motion else 0)
    job = JOBS.get("train")
    running = bool(job and job.running() and job.meta.get("run") == d.name)
    return {"name": d.name, "task": cfg.get("task_id") or read_json(d / "gui_request.json").get("task"),
            "robot": read_json(d / "gui_request.json").get("robot"),
            "started": cfg.get("started"), "step": last.get("step"),
            "reward": last.get("Train/mean_reward", last.get("velocity_mae_mps")),
            "has_ckpt": (d / "checkpoint.pt").exists() if f26 else (d / "actor.pt").exists() and (d / "world_model.pt").exists(),
            "snapshots": F26.checkpoints(d)[1:] if f26 else snaps,
            "motions": len(read_json(d / "gui_request.json").get("motion_files") or []) if f26 else n_motion,
            "running": running, "onnx": F26.onnx_files(d) if f26 else [],
            "updated": max((p.stat().st_mtime for p in (d / "actor.pt", d / "checkpoint.pt", metrics) if p.exists()),
                           default=None)}


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def list_runs():
    if not RUNS.exists():
        return []
    dirs = [d for d in RUNS.iterdir() if d.is_dir() and d.name not in RESERVED]
    return sorted((run_info(d) for d in dirs), key=lambda r: r["updated"] or 0, reverse=True)


def run_metrics(name, max_points=1500):
    path = rel_ok(RUNS, name) / "metrics.jsonl"
    if not path.exists():
        return {"keys": [], "rows": []}
    rows = METRICS.rows(path)
    keys = sorted({k for r in rows[-200:] for k in r if k not in ("step", "time")})
    step = max(1, len(rows) // max_points)
    return {"keys": keys, "rows": rows[::step] + ([rows[-1]] if rows and (len(rows) - 1) % step else []),
            "count": len(rows)}


# ----------------------------------------------------------------------------- jobs

class Job:
    """A sequence of subprocess steps with a shared, line-numbered log."""

    def __init__(self, kind, steps, meta=None, log_file=None):
        self.kind, self.steps, self.meta = kind, steps, meta or {}
        self.lines = deque(maxlen=5000)
        self.count = 0
        self.state = "running"
        self.step = 0
        self.proc = None
        self.stop_flag = False
        self.started = time.time()
        self.ended = None
        self.log_file = log_file
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def running(self):
        return self.state == "running"

    def emit(self, text):
        with LOCK:
            for line in text.splitlines() or [""]:
                line = ANSI.sub("", line)
                self.count += 1
                self.lines.append((self.count, line))
                if self.log_file:
                    try:
                        with open(self.log_file, "a", encoding="utf-8") as f:
                            f.write(line + "\n")
                    except OSError:
                        pass

    def _run(self):
        try:
            for i, step in enumerate(self.steps):
                if self.stop_flag:
                    break
                self.step = i
                if callable(step.get("before")):
                    step["before"]()
                self.emit(f"$ {' '.join(shlex.quote(c) for c in step['cmd'])}")
                env = {**os.environ, "PYTHONUNBUFFERED": "1", **step.get("env", {})}
                for key in step.get("unset", ()):
                    env.pop(key, None)
                self.proc = subprocess.Popen(step["cmd"], cwd=step.get("cwd", ROOT), env=env, stdout=subprocess.PIPE,
                                             stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                             start_new_session=True)
                buf = b""
                while True:
                    chunk = self.proc.stdout.read1(65536) if hasattr(self.proc.stdout, "read1") else self.proc.stdout.readline()
                    if not chunk:
                        break
                    buf += chunk
                    parts = re.split(rb"\n|\r(?!\n)", buf)
                    buf = parts.pop()
                    for part in parts:
                        self.emit(part.decode("utf-8", "replace"))
                if buf:
                    self.emit(buf.decode("utf-8", "replace"))
                code = self.proc.wait()
                if self.stop_flag:
                    break
                if code != 0 and not step.get("allow_fail"):
                    self.emit(f"[GUI] step failed with exit code {code}")
                    self.state = "failed"
                    return
            self.state = "stopped" if self.stop_flag else "done"
            self.emit(f"[GUI] {self.state}")
        except Exception as exc:  # report, never kill the server
            self.state = "failed"
            self.emit(f"[GUI] {type(exc).__name__}: {exc}")
        finally:
            self.ended = time.time()

    def stop(self):
        self.stop_flag = True
        proc = self.proc
        if proc and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGINT)  # lets training / viewers shut down cleanly
            except ProcessLookupError:
                return

            def hard_kill():
                for sig, wait in ((signal.SIGTERM, 8), (signal.SIGKILL, 5)):
                    try:
                        proc.wait(timeout=wait)
                        return
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(proc.pid, sig)
                        except ProcessLookupError:
                            return
            threading.Thread(target=hard_kill, daemon=True).start()

    def snapshot(self, since=0):
        with LOCK:
            lines = [l for n, l in self.lines if n > since]
            return {"kind": self.kind, "state": self.state, "count": self.count, "lines": lines[-2000:],
                    "meta": self.meta, "step": self.step, "steps": len(self.steps), "started": self.started,
                    "ended": self.ended}


JOBS = {}


def start_job(kind, steps, meta=None, log_file=None):
    with LOCK:
        cur = JOBS.get(kind)
        if cur and cur.running():
            raise ValueError(f"A {kind} job is already running. Stop it first.")
        JOBS[kind] = Job(kind, steps, meta, log_file)
        return JOBS[kind].snapshot()


def gpu_env():
    return {"CUDA_VISIBLE_DEVICES": str(APP["gpu"])} if APP["gpu"] is not None else {}


# ----------------------------------------------------------------------------- actions

def hf_token_file():
    home = os.environ.get("HF_HOME") or os.path.join(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache",
                                                     "huggingface")
    return Path(home) / "token"


def hf_token_present():
    return bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")) or hf_token_file().exists()


def act_hf_token(req):
    token = (req.get("token") or "").strip()
    if not HF_TOKEN_OK.match(token):
        raise ValueError("Hugging Face 토큰 형식이 아닙니다 (hf_ 로 시작).")
    path = hf_token_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(token)
    os.chmod(path, 0o600)
    return {"ok": True, "path": str(path)}


def kimodo_rels(name, n):
    return [f"kimodo/{name}"] if n == 1 else [f"kimodo/{name}_{i:02d}" for i in range(n)]


def act_kimodo(req):
    kpy = kimodo_py()
    if not Path(kpy).exists():
        raise ValueError("Kimodo 환경이 없습니다. scripts/setup.sh 를 실행하거나 f26_settings.json 의 kimodo_python 을 지정하세요.")
    prompt = " ".join((req.get("prompt") or "").split())
    if not prompt:
        raise ValueError("동작 설명(prompt)을 입력하세요.")
    if len(prompt) > 2000:
        raise ValueError("Prompt가 너무 깁니다.")
    name = (req.get("name") or "").strip() or f"kimodo_{time.strftime('%Y%m%d_%H%M%S')}"
    if not NAME_OK.match(name):
        raise ValueError("이름: 영문/숫자/_ . - 만 사용하세요.")
    model = req.get("model") or "kimodo-soma-rp"
    if model not in KIMODO_MODELS:
        raise ValueError("Unknown Kimodo model.")
    n = int(req.get("num_samples", 1))
    steps = int(req.get("steps", 100))
    durations = str(req.get("duration", "5")).split()
    if not (1 <= n <= 16 and 10 <= steps <= 1000 and durations
            and all(re.fullmatch(r"\d+(\.\d+)?", d) and 0.5 <= float(d) <= 60 for d in durations)):
        raise ValueError("샘플 1–16개, 길이 0.5–60초, diffusion steps 10–1000 범위로 입력하세요.")
    rels = kimodo_rels(name, n)
    if any((HUMAN_DIR / f"{r}.bvh").exists() for r in rels) and not req.get("overwrite"):
        raise ValueError(f"'{name}' 이(가) 이미 있습니다. 다른 이름을 쓰세요.")
    args = [kpy, TOOLS / "kimodo_gen.py", "--name", name, "--prompt", prompt, "--duration", " ".join(durations),
            "--num-samples", n, "--steps", steps, "--model", model, "--work-dir", RUNS / "kimodo" / name,
            "--out-dir", KIMODO_OUT]
    if str(req.get("seed", "")).strip():
        args += ["--seed", int(req["seed"])]
    if req.get("text_encoder_cpu"):
        args.append("--text-encoder-cpu")
    if req.get("no_postprocess"):
        args.append("--no-postprocess")
    return start_job("kimodo", [{"cmd": [str(a) for a in args], "env": gpu_env()}],
                     {"name": name, "rels": rels, "prompt": prompt, "auto_retarget": bool(req.get("auto_retarget"))})


def num_list(text, lo, hi, what):
    vals = []
    for t in str(text or "").replace(",", " ").split():
        try:
            v = float(t)
        except ValueError:
            raise ValueError(f"{what}: 숫자를 공백으로 나눠 입력하세요 ({t})")
        if not lo <= v <= hi:
            raise ValueError(f"{what}: {lo}–{hi} 범위로 입력하세요 ({t})")
        vals.append(v)
    return vals


def act_kimodo_batch(req):
    """Prompts x speeds x yaw rates -> one Kimodo process (model loaded once) with a root-path constraint per job."""
    kpy = kimodo_py()
    if not Path(kpy).exists():
        raise ValueError("Kimodo 환경이 없습니다. scripts/setup.sh 를 실행하거나 f26_settings.json 의 kimodo_python 을 지정하세요.")
    batch = (req.get("name") or "").strip() or f"batch_{time.strftime('%Y%m%d_%H%M%S')}"
    if not NAME_OK.match(batch):
        raise ValueError("배치 이름: 영문/숫자/_ . - 만 사용하세요.")
    prompts = [" ".join(l.split()) for l in str(req.get("prompts") or "").splitlines() if l.strip()]
    if not prompts or any(len(x) > 500 for x in prompts):
        raise ValueError("프롬프트를 한 줄에 하나씩 입력하세요 (줄당 500자 이하).")
    speeds = num_list(req.get("speeds"), 0.0, 4.0, "속도") or [0.0]
    yaws = num_list(req.get("yaw_rates", "0"), -3.0, 3.0, "yaw rate") or [0.0]
    duration = float(req.get("duration", 6))
    ramp = float(req.get("ramp", 1.0))
    # cut the ramp plus 0.5 s from the saved clip (the rhythm wobbles right after the ramp); duration = kept length
    trim = round(ramp + 0.5, 3) if req.get("trim_start", True) else 0.0
    n = int(req.get("num_samples", 1))
    steps = int(req.get("steps", 100))
    model = req.get("model") or "kimodo-soma-rp"
    if model not in KIMODO_MODELS:
        raise ValueError("Unknown Kimodo model.")
    if not (1 <= n <= 8 and 10 <= steps <= 1000 and 1 <= duration <= 30 and 0 <= ramp <= duration / 2):
        raise ValueError("샘플 1–8개, 길이 1–30초, ramp 0–길이/2, diffusion steps 10–1000 범위로 입력하세요.")
    total = len(prompts) * len(speeds) * len(yaws) * n
    if total > 400:
        raise ValueError(f"한 번에 최대 400개까지 생성합니다 (지금 {total}개).")
    out_dir = KIMODO_OUT / batch
    if out_dir.exists() and any(out_dir.glob("*.bvh")) and not req.get("overwrite"):
        raise ValueError(f"배치 '{batch}' 가 이미 있습니다. 다른 이름을 쓰세요.")
    # speeds are robot speeds; the human path Kimodo follows is scaled up by the retargeter's root scale
    robot = req.get("robot", "unitree_g1")
    scale = float(F26.settings()["soma_scale"]) if is_f26(robot) else 1.0
    if not 0.2 <= scale <= 2.0:
        raise ValueError("soma_scale 설정값이 이상합니다.")
    if max(speeds) / scale > 4.5:
        raise ValueError(f"사람 속도로 {max(speeds) / scale:.1f} m/s 가 됩니다. 로봇 속도를 낮추세요.")
    seed0 = int(req["seed"]) if str(req.get("seed", "")).strip() else int(time.time()) % 100000
    style = (req.get("style") or "").strip()[:40] or None
    jobs, rels = [], []
    for pi, prompt in enumerate(prompts):
        for v in speeds:
            for w in yaws:
                tag = f"p{pi}_v{v:.2f}_y{w:+.2f}".replace("+", "p").replace("-", "m")
                jobs.append({"name": tag, "prompt": prompt, "duration": duration, "speed": v, "path_speed": round(v / scale, 4),
                             "speed_scale": scale, "robot": robot, "yaw_rate": w,
                             "ramp": ramp, "trim_start": trim, "num_samples": n, "seed": seed0 + len(jobs), "style": style})
                rels += [f"kimodo/{batch}/{tag}_{i:02d}" for i in range(n)]
    work = RUNS / "kimodo" / batch
    spec = {"model": model, "steps": steps, "postprocess": not req.get("no_postprocess"), "batch": batch,
            "out_dir": str(out_dir), "work_dir": str(work), "jobs": jobs}

    def prepare():
        work.mkdir(parents=True, exist_ok=True)
        (work / "spec.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    args = [kpy, TOOLS / "kimodo_batch.py", "--spec", work / "spec.json"]
    if req.get("text_encoder_cpu"):
        args.append("--text-encoder-cpu")
    return start_job("kimodo", [{"before": prepare, "cmd": [str(a) for a in args], "env": gpu_env()}],
                     {"name": batch, "rels": rels, "prompt": " / ".join(prompts), "batch": True,
                      "auto_retarget": bool(req.get("auto_retarget"))})


def hold_status(robot):
    """What is in Data/hold for this robot: HOLD ships G1 trajectories only."""
    if robot != "unitree_g1":
        return {"supported": False}
    files = sorted(HOLD_G1.rglob("*.h5")) if HOLD_G1.exists() else []
    real = []
    for f in files:
        try:
            with open(f, "rb") as fh:
                if not fh.read(24).startswith(b"version https://git-lfs"):
                    real.append(f)
        except OSError:
            pass
    _, npz_dir = robot_paths(robot)
    subsets = {}
    for f in files:
        sub = f.relative_to(HOLD_G1).parts[0]
        ent = subsets.setdefault(sub, {"files": 0, "downloaded": 0})
        ent["files"] += 1
        ent["downloaded"] += f in real
    imported = len(list((npz_dir / "hold").rglob("*.npz"))) if (npz_dir / "hold").exists() else 0
    return {"supported": True, "cloned": HOLD_G1.exists(), "files": len(files), "downloaded": len(real),
            "subsets": subsets, "imported": imported}


def act_hold_import(req):
    robot = req.get("robot", "unitree_g1")
    cfg = robot_cfg(robot)
    st = hold_status(robot)
    if not st["supported"]:
        raise ValueError("HOLD에는 G1 궤적만 있습니다.")
    if not st["files"]:
        raise ValueError("Data/hold 가 없습니다. README의 HOLD 다운로드 명령으로 먼저 받으세요.")
    if not st["downloaded"]:
        raise ValueError('G1 궤적이 아직 LFS 포인터입니다: git -C Data/hold lfs pull --include="data/g1/**"')
    subsets = [str(x) for x in req.get("subsets") or []]
    if not subsets or any(x not in st["subsets"] for x in subsets):
        raise ValueError("가져올 폴더(locomotion / teleop)를 고르세요.")
    _, npz_dir = robot_paths(robot)
    args = [TOOLS / "hold_g1_to_npz.py", "--src", HOLD_G1, "--out-dir", npz_dir / "hold",
            "--output-fps", float(req.get("output_fps", 50)), "--joint-names-json", json.dumps(cfg["joints"]),
            "--subset", *subsets]
    if not req.get("mirrored", True):
        args.append("--no-mirrored")
    if not req.get("overwrite"):
        args.append("--skip-existing")
    return start_job("retarget", [{"cmd": uv_run(SUPERMIMIC, *args)}], {"robot": robot, "hold": subsets})


def act_retarget(req):
    robot = req.get("robot", "unitree_g1")
    cfg = robot_cfg(robot)
    rels = [str(r) for r in req.get("rels") or []]
    if not rels:
        raise ValueError("Select at least one BVH file.")
    for r in rels:
        if not rel_ok(HUMAN_DIR, f"{r}.bvh").exists():
            raise ValueError(f"Missing BVH: {r}")
    if is_f26(robot):
        return act_retarget_f26(robot, rels, req)
    if not (SOMA / "app" / "bvh_to_csv_converter.py").exists():
        hint = (" 이 PC에서는 위쪽 로봇 선택을 F26으로 바꾸면 SOMA(v10 IK)로 리타게팅합니다."
                if F26.status().get("f26_retarget") else "")
        raise ValueError("soma-retargeter/ is empty. Run scripts/setup.sh (git submodule update --init)." + hint)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    stage = RUNS / "stage" / f"retarget_{stamp}"
    csv_dir, npz_dir = robot_paths(robot)
    conf_path = RUNS / "configs" / f"retarget_{stamp}.json"

    def prepare():
        for r in rels:
            dst = stage / f"{r}.bvh"
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(rel_ok(HUMAN_DIR, f"{r}.bvh"), dst)
        csv_dir.mkdir(parents=True, exist_ok=True)
        conf_path.parent.mkdir(parents=True, exist_ok=True)
        conf_path.write_text(json.dumps({
            "import_folder": str(stage), "export_folder": str(csv_dir),
            "batch_size": max(1, int(req.get("batch_size", 10))), "retargeter": "Newton",
            "retarget_source": "soma", "retarget_target": cfg["soma_target"],
            "retarget_source_facing_direction": "Mujoco",
            "extra_robot_paths": [str(SOMA / "assets" / "robotics")]}, indent=2))

    steps = [{"before": prepare, "cmd": uv_run(SOMA, SOMA / "app/bvh_to_csv_converter.py", "--config", conf_path),
              "cwd": SOMA, "env": gpu_env()},
             {"cmd": uv_run(SUPERMIMIC, TOOLS / "soma_csv_to_npz.py", "--csv-dir", csv_dir, "--out-dir", npz_dir,
                            "--bvh-dir", HUMAN_DIR, "--input-fps", float(req.get("input_fps", 120)),
                            "--output-fps", float(req.get("output_fps", 50)),
                            "--joint-names-json", json.dumps(cfg["joints"]), "--only", *rels)}]
    for r in rels[: max(0, int(req.get("previews", 0)))]:
        steps.append(preview_step(robot, r, allow_fail=True))
    steps.append({"cmd": ["rm", "-rf", str(stage)], "allow_fail": True})
    return start_job("retarget", steps, {"robot": robot, "rels": rels})


def act_retarget_f26(robot, rels, req):
    """SOMA BVH -> F26 with the user's HR2 planner-v10 pipeline (SOMA IK seed + UMR), then 50 Hz labeled clips."""
    csv_dir, npz_dir = robot_paths(robot)
    run_dir = RUNS / "f26_retarget" / time.strftime("%Y%m%d_%H%M%S")
    if run_dir.exists():
        raise ValueError("A retarget run was started this second. Try again.")
    steps = F26.retarget_steps(rels, HUMAN_DIR, run_dir, csv_dir, npz_dir, jobs=int(req.get("jobs", 3)),
                               device=req.get("device", "cuda"), method=req.get("method", "soma"))
    for s in steps:
        s["env"] = {**gpu_env(), **s.get("env", {})}
    for r in rels[: max(0, int(req.get("previews", 0)))]:
        steps.append(preview_step(robot, r, allow_fail=True))
    return start_job("retarget", steps, {"robot": robot, "rels": rels, "run": str(run_dir.relative_to(ROOT))},
                     log_file=None)


def act_delete_clip(req):
    """Move generated Kimodo clips (BVH + prompt json + every robot's csv/npz/preview) to runs/trash/<stamp>/.

    Moved, not unlinked, so a mistaken delete can be undone by moving the files back."""
    rels = [str(r) for r in req.get("rels") or []]
    if not rels:
        raise ValueError("삭제할 클립을 고르세요.")
    for r in rels:
        if not r.startswith("kimodo/"):
            raise ValueError(f"생성한 클립(kimodo/)만 삭제할 수 있습니다: {r}")
        if not rel_ok(HUMAN_DIR, f"{r}.bvh").is_file():
            raise ValueError(f"Missing BVH: {r}")
    for kind in ("kimodo", "retarget"):
        job = JOBS.get(kind)
        if job and job.running():
            raise ValueError("생성/리타게팅 작업이 끝난 뒤에 삭제하세요.")
    trash = RUNS / "trash" / time.strftime("%Y%m%d_%H%M%S")
    moved = []

    def move(src, dst):
        if src.exists() or src.is_symlink():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
            moved.append(str(dst.relative_to(ROOT)))
    for r in rels:
        for ext in (".bvh", ".json"):
            move(rel_ok(HUMAN_DIR, r + ext), trash / "human_soma_data" / (r + ext))
        for robot in ROBOTS:
            csv_dir, npz_dir = robot_paths(robot)
            move(rel_ok(csv_dir, f"{r}.csv"), trash / "robot_data" / robot / "csv" / f"{r}.csv")
            move(rel_ok(npz_dir, f"{r}.npz"), trash / "robot_data" / robot / "npz" / f"{r}.npz")
            move(rel_ok(PREVIEWS / robot, f"{r}.mp4"), trash / "previews" / robot / f"{r}.mp4")
    return {"ok": True, "trash": str(trash.relative_to(ROOT)), "moved": moved}


def act_convert(req):
    robot = req.get("robot", "unitree_g1")
    cfg = robot_cfg(robot)
    if is_f26(robot):
        raise ValueError("F26은 리타게팅 단계에서 바로 50 Hz npz를 만듭니다. 다시 리타게팅하세요.")
    csv_dir, npz_dir = robot_paths(robot)
    args = [TOOLS / "soma_csv_to_npz.py", "--csv-dir", csv_dir, "--out-dir", npz_dir, "--bvh-dir", HUMAN_DIR,
            "--input-fps", float(req.get("input_fps", 120)), "--output-fps", float(req.get("output_fps", 50)),
            "--joint-names-json", json.dumps(cfg["joints"])]
    if req.get("rels"):
        args += ["--only", *map(str, req["rels"])]
    return start_job("retarget", [{"cmd": uv_run(SUPERMIMIC, *args)}], {"robot": robot})


def is_f26(robot):
    return robot_cfg(robot).get("kind") == "f26"


def preview_step(robot, rel, allow_fail=False):
    cfg = robot_cfg(robot)
    _, npz_dir = robot_paths(robot)
    npz = rel_ok(npz_dir, f"{rel}.npz")
    out = rel_ok(PREVIEWS / robot, f"{rel}.mp4")
    if is_f26(robot):
        p = F26.paths()
        return {"cmd": [str(p["sm_python"]), str(TOOLS / "motion_preview.py"), "--xml", str(p["robot_xml"]),
                        "--npz", str(npz), "--out", str(out)], "allow_fail": allow_fail, "unset": F26.NO_PYTHONPATH}
    return {"cmd": uv_run(SUPERMIMIC, TOOLS / "motion_preview.py", "--xml", cfg["xml"], "--npz", npz, "--out", out),
            "allow_fail": allow_fail}


def act_preview(req):
    robot = req.get("robot", "unitree_g1")
    rels = [str(r) for r in req.get("rels") or []]
    if not rels:
        raise ValueError("Select a motion first.")
    _, npz_dir = robot_paths(robot)
    missing = [r for r in rels if not rel_ok(npz_dir, f"{r}.npz").exists()]
    if missing:
        raise ValueError(f"Retarget first, no robot motion for: {', '.join(missing[:3])}")
    return start_job("retarget", [preview_step(robot, r, allow_fail=True) for r in rels], {"robot": robot})


def act_soma_viewer(req):
    robot = robot_cfg(req.get("robot", "unitree_g1"))
    if robot.get("kind") == "f26":
        raise ValueError("F26 타깃은 SOMA 뷰어에 등록돼 있지 않습니다 (HR2 soma-v10/open_official_gui.sh 사용).")
    conf = RUNS / "configs" / "soma_viewer.json"
    conf.parent.mkdir(parents=True, exist_ok=True)
    conf.write_text(json.dumps({
        "import_folder": str(HUMAN_DIR), "export_folder": str(ROBOT_DIR / req.get("robot", "unitree_g1") / "csv"),
        "batch_size": 10, "retargeter": "Newton", "retarget_source": "soma",
        "retarget_target": robot["soma_target"], "retarget_source_facing_direction": "Mujoco",
        "extra_robot_paths": [str(SOMA / "assets" / "robotics")]}, indent=2))
    return start_job("soma_viewer", [{"cmd": uv_run(SOMA, SOMA / "app/bvh_to_csv_converter.py", "--config", conf,
                                                    "--viewer", "gl"), "cwd": SOMA, "env": gpu_env()}])


def act_import_samples(req):
    src = SOMA / "assets" / "motions" / "bvh"
    files = sorted(src.glob("*.bvh")) if src.exists() else []
    real = [f for f in files if not bvh_info(f).get("lfs")]
    if not files:
        raise ValueError("No sample BVHs: soma-retargeter/ is not checked out. Run scripts/setup.sh.")
    if not real:
        raise ValueError("Sample BVHs are Git LFS pointers. Run: git -C soma-retargeter lfs pull")
    dst = HUMAN_DIR / "soma_samples"
    dst.mkdir(parents=True, exist_ok=True)
    for f in real:
        if not (dst / f.name).exists():
            shutil.copy2(f, dst / f.name)
    return {"copied": len(real), "folder": str(dst.relative_to(ROOT))}


def act_train(req):
    robot = req.get("robot", "unitree_g1")
    cfg = robot_cfg(robot)
    task = req.get("task") or cfg["tasks"][0]
    if task not in cfg["tasks"]:
        raise ValueError("Unknown task for this robot.")
    name = (req.get("name") or "").strip() or f"{robot}_{time.strftime('%Y%m%d_%H%M%S')}"
    if not NAME_OK.match(name) or name in RESERVED:
        raise ValueError("Run name: letters, digits, _ . - only.")
    run_dir = RUNS / name
    if (run_dir / "metrics.jsonl").exists() and not req.get("overwrite"):
        raise ValueError(f"Run '{name}' already exists. Pick another name.")
    _, npz_dir = robot_paths(robot)
    rels = [str(r) for r in req.get("rels") or []]
    files = [rel_ok(npz_dir, f"{r}.npz") for r in rels] if rels else sorted(npz_dir.rglob("*.npz"))
    files = [f for f in files if f.exists()]
    if is_f26(robot):
        return act_train_f26(robot, task, name, run_dir, npz_dir, files, req)
    if not files:
        raise ValueError("No robot motions. Retarget some SOMA data first (step 1).")
    num_envs, iters = int(req.get("num_envs", 4096)), int(req.get("max_iterations", 20000))
    save = int(req.get("save_interval", 1000))
    if num_envs < 1 or iters < 1 or save < 1:
        raise ValueError("Numbers must be positive.")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "gui_request.json").write_text(json.dumps({**req, "robot": robot, "task": task, "name": name,
                                                          "motion_files": [str(f) for f in files]}, indent=2))
    args = [TOOLS / "sm_train.py", "--run-dir", run_dir, "--keep", int(req.get("keep", 5)), "--", task,
            "--motion-file", ",".join(str(f) for f in files) if len(files) > 1 else str(files[0]),
            "--num-envs", num_envs, "--runner.run-name", name, "--runner.max-iterations", iters,
            "--runner.save-interval", save]
    args += shlex.split(req.get("extra") or "")
    return start_job("train", [{"cmd": uv_run(SUPERMIMIC, *args), "cwd": SUPERMIMIC, "env": gpu_env()}],
                     {"run": name, "robot": robot, "task": task, "motions": len(files)},
                     log_file=run_dir / "stdout.log")


def act_train_f26(robot, task, name, run_dir, npz_dir, files, req):
    """F26 velocity policy: chosen clips (+ base reference set) -> train_velocity.py -> policy.onnx."""
    if (run_dir / "run_config.json").exists() or (run_dir / "checkpoint.pt").exists():
        raise ValueError(f"Run '{name}' already exists. Pick another name.")
    files = [f for f in files if not f.name.endswith(".partial.npz")]
    rejected = F26.qa_excluded(npz_dir)  # failed the base-pipeline QA: viewable, but not trained on
    files = [f for f in files if f.relative_to(npz_dir).with_suffix("").as_posix() not in rejected]
    if not files and not req.get("include_base", True):
        raise ValueError("학습할 F26 모션이 없습니다. 리타게팅하거나 '기본 레퍼런스 세트 포함'을 켜세요.")
    own = [(f.relative_to(npz_dir).with_suffix("").as_posix(), f) for f in files]
    req = {**req, "extra_args": shlex.split(req.get("extra") or "")}
    steps = F26.train_steps(run_dir, own, req)
    steps[0].setdefault("env", gpu_env())
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "gui_request.json").write_text(json.dumps(
        {**{k: v for k, v in req.items() if k != "extra_args"}, "robot": robot, "task": task, "name": name,
         "motion_files": [str(f) for f in files], "settings": F26.settings()}, indent=2, ensure_ascii=False))
    return start_job("train", steps, {"run": name, "robot": robot, "task": task, "motions": len(files)},
                     log_file=run_dir / "stdout.log")


def act_f26_onnx(req):
    """Export a run's checkpoint (latest or a snapshot) to ONNX while or after training."""
    run_dir = rel_ok(RUNS, req.get("run") or "")
    ckpt = req.get("checkpoint") or "checkpoint.pt"
    if ckpt not in F26.checkpoints(run_dir):
        raise ValueError("이 run에는 그 체크포인트가 없습니다 (저장 간격 이후 생깁니다).")
    return start_job("onnx", [F26.onnx_step(run_dir, rel_ok(run_dir, ckpt))], {"run": run_dir.name})


def act_play(req):
    name = req.get("run") or ""
    run_dir = rel_ok(RUNS, name)
    if read_json(run_dir / "gui_request.json").get("robot") == F26.ROBOT:
        ckpt = req.get("checkpoint") or "latest"
        ckpt = "checkpoint.pt" if ckpt == "latest" else ckpt
        if ckpt not in F26.checkpoints(run_dir):
            raise ValueError("No checkpoint yet. train_velocity.py writes checkpoint.pt every 500 iterations.")
        port = int(req.get("port", 8090))
        return start_job("play", [F26.play_step(run_dir, ckpt, port)], {"run": name, "port": port, "viewer": "viser"})
    if not (run_dir / "run_config.json").exists():
        raise ValueError("This run has no run_config.json yet (training has not started properly).")
    args = [TOOLS / "sm_play.py", "--run-dir", run_dir, "--viewer", req.get("viewer", "viser"),
            "--port", int(req.get("port", 8090))]
    ckpt = req.get("checkpoint")
    if ckpt and ckpt != "latest":
        args += ["--checkpoint", rel_ok(run_dir / "checkpoints", ckpt)]
    elif not (run_dir / "actor.pt").exists():
        raise ValueError("No checkpoint yet. The first one is written after save_interval iterations.")
    robot = read_json(run_dir / "gui_request.json").get("robot", "unitree_g1")
    _, npz_dir = robot_paths(robot)
    if req.get("motions") == "all":
        args += ["--motion-file", str(npz_dir)]
    elif req.get("motion"):
        args += ["--motion-file", rel_ok(npz_dir, f"{req['motion']}.npz")]
    return start_job("play", [{"cmd": uv_run(SUPERMIMIC, *args), "cwd": SUPERMIMIC, "env": gpu_env()}],
                     {"run": name, "port": int(req.get("port", 8090)), "viewer": req.get("viewer", "viser")})


def default_robot():
    """G1 needs the soma-retargeter submodule; on a machine that only has the F26 pipeline, start in F26 mode."""
    if not (SOMA / "app" / "bvh_to_csv_converter.py").exists() and F26.status().get("f26_retarget"):
        return F26.ROBOT
    return next(iter(ROBOTS))


def env_status():
    def lfs_ok():
        """True once `git lfs pull` replaced the SOMA G1 model pointer with the real file."""
        probe = SOMA / "soma_retargeter/assets/robotics/unitree/g1/desc/mjcf/g1_29dof_rev_1_0.xml"
        try:
            with open(probe, "rb") as f:
                return not f.read(64).startswith(b"version https://git-lfs")
        except OSError:
            return False
    gpu = None
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            out = subprocess.run([smi, "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
            gpu = [dict(zip(("name", "mem_used", "mem_total", "util"), [s.strip() for s in l.split(",")]))
                   for l in out.strip().splitlines()]
        except (OSError, subprocess.TimeoutExpired):
            gpu = None
    return {"uv": bool(uv_bin()), "gpu": gpu,
            "soma": (SOMA / "app").exists(), "soma_env": (SOMA / ".venv").exists(), "soma_lfs": lfs_ok(),
            "supermimic": (SUPERMIMIC / "src").exists() and (MJLAB / "src").exists(),
            "supermimic_env": (SUPERMIMIC / ".venv").exists(),
            "kimodo": (KIMODO / "kimodo").exists() or Path(kimodo_py()).exists(), "kimodo_env": Path(kimodo_py()).exists(),
            "hf_token": hf_token_present(), **F26.status()}


# ----------------------------------------------------------------------------- http

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def reply(self, data, status=200):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def host_ok(self):
        # Blocks DNS rebinding: only requests addressed to this machine's loopback are served.
        return self.headers.get("Host", "").split(":")[0] in ("127.0.0.1", "localhost")

    def do_GET(self):
        if not self.host_ok():
            return self.reply({"error": "Forbidden"}, 403)
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if url.path == "/":
                body = PAGE.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif url.path == "/api/state":
                self.reply({"robots": {k: {"label": v["label"], "tasks": v["tasks"], "kind": v.get("kind", "mjlab")}
                                       for k, v in ROBOTS.items()},
                            "f26": {k: str(v) for k, v in F26.settings().items()},
                            "kimodo_models": KIMODO_MODELS, "default_robot": default_robot(),
                            "env": env_status(), "port": APP["port"], "root": str(ROOT),
                            "human_dir": str(HUMAN_DIR.relative_to(ROOT)), "robot_dir": str(ROBOT_DIR.relative_to(ROOT))})
            elif url.path == "/api/bvh":
                self.reply({"files": list_bvh(q.get("robot", "unitree_g1"))})
            elif url.path == "/api/hold":
                self.reply(hold_status(q.get("robot", "unitree_g1")))
            elif url.path == "/api/motions":
                self.reply({"files": list_motions(q.get("robot", "unitree_g1"))})
            elif url.path == "/api/csv":
                self.reply(csv_plot(q.get("robot", "unitree_g1"), q["rel"]))
            elif url.path == "/api/runs":
                self.reply({"runs": list_runs()})
            elif url.path == "/api/metrics":
                self.reply(run_metrics(q["run"]))
            elif url.path == "/api/job":
                job = JOBS.get(q["kind"])
                self.reply(job.snapshot(int(q.get("since", 0))) if job else {"kind": q["kind"], "state": "idle",
                                                                             "count": 0, "lines": []})
            elif url.path == "/onnx":
                run_dir = rel_ok(RUNS, q["run"])
                if q["file"] not in F26.onnx_files(run_dir):
                    raise FileNotFoundError(q["file"])
                self.send_file(run_dir / q["file"], "application/octet-stream", download=q["file"])
            elif url.path == "/bvh":
                path = rel_ok(HUMAN_DIR, f"{q['rel']}.bvh")
                if not path.is_file():
                    raise FileNotFoundError(q["rel"])
                self.send_file(path, "text/plain; charset=utf-8")
            elif url.path == "/preview":
                robot = q.get("robot", "unitree_g1")
                robot_cfg(robot)
                self.send_file(rel_ok(PREVIEWS / robot, f"{q['rel']}.mp4"), "video/mp4")
            else:
                self.reply({"error": "Not found"}, 404)
        except (KeyError, ValueError, TypeError, FileNotFoundError) as exc:
            self.reply({"error": f"{type(exc).__name__}: {exc}"}, 400)

    def send_file(self, path, ctype, download=None):
        size = path.stat().st_size
        start, end = 0, size - 1
        rng = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
        if rng and (rng.group(1) or rng.group(2)):
            if rng.group(1):
                start = int(rng.group(1))
                end = min(int(rng.group(2)), size - 1) if rng.group(2) else size - 1
            else:
                start = max(0, size - int(rng.group(2)))
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(200)
        self.send_header("Content-Type", ctype)
        if download:
            self.send_header("Content-Disposition", f'attachment; filename="{download}"')
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        with open(path, "rb") as f:
            f.seek(start)
            left = end - start + 1
            try:
                while left > 0:
                    chunk = f.read(min(left, 1 << 20))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def do_POST(self):
        if not self.host_ok() or self.headers.get("Content-Type", "").split(";")[0] != "application/json":
            return self.reply({"error": "Forbidden"}, 403)
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            path = urlparse(self.path).path
            actions = {"/api/retarget": act_retarget, "/api/convert": act_convert, "/api/preview": act_preview,
                       "/api/soma_viewer": act_soma_viewer, "/api/import_samples": act_import_samples,
                       "/api/train": act_train, "/api/play": act_play, "/api/kimodo": act_kimodo,
                       "/api/hf_token": act_hf_token, "/api/hold_import": act_hold_import,
                       "/api/f26_onnx": act_f26_onnx, "/api/delete_clip": act_delete_clip,
                       "/api/kimodo_batch": act_kimodo_batch}
            if path in actions:
                return self.reply(actions[path](req))
            if path == "/api/stop":
                job = JOBS.get(req["kind"])
                if job and job.running():
                    job.stop()
                return self.reply({"ok": True})
            self.reply({"error": "Not found"}, 404)
        except (KeyError, ValueError, TypeError, OSError) as exc:
            self.reply({"error": f"{type(exc).__name__}: {exc}" if not isinstance(exc, ValueError) else str(exc)}, 400)


def selftest():
    """Offline checks of the pure helpers (no GPU, no uv)."""
    tmp = Path(tempfile.mkdtemp())
    (tmp / "a").mkdir()
    assert rel_ok(tmp, "a") == (tmp / "a").resolve()
    try:
        rel_ok(tmp, "../x")
        raise AssertionError("escape allowed")
    except ValueError:
        pass
    bvh = tmp / "m.bvh"
    bvh.write_text("HIERARCHY\nROOT Hips\n{\n}\nMOTION\nFrames: 240\nFrame Time: 0.00833333\n0 0 0\n")
    info = bvh_info(bvh)
    assert info["frames"] == 240 and abs(info["fps"] - 120) < 0.01 and abs(info["duration"] - 2.0) < 0.01, info
    assert NAME_OK.match("g1_run-1.a") and not NAME_OK.match("../x") and not NAME_OK.match("")
    assert kimodo_rels("w", 1) == ["kimodo/w"] and kimodo_rels("w", 2) == ["kimodo/w_00", "kimodo/w_01"]
    assert HF_TOKEN_OK.match("hf_" + "a1" * 15) and not HF_TOKEN_OK.match("hf_x; rm -rf /")
    job = Job("t", [{"cmd": ["sh", "-c", "echo one; printf 'two\\rthree\\n'; exit 0"]}])
    job.thread.join(10)
    snap = job.snapshot()
    assert snap["state"] == "done" and "one" in snap["lines"] and "three" in snap["lines"], snap
    job = Job("t", [{"cmd": ["sh", "-c", "exit 3"]}, {"cmd": ["sh", "-c", "echo never"]}])
    job.thread.join(10)
    assert job.state == "failed" and "never" not in job.snapshot()["lines"]
    job = Job("t", [{"cmd": ["sleep", "30"]}])
    time.sleep(0.3)
    job.stop()
    job.thread.join(15)
    assert job.state == "stopped", job.state
    m = tmp / "metrics.jsonl"
    m.write_text('{"step": 1, "Train/mean_reward": 0.5}\n{"step": 2')
    assert len(METRICS.rows(m)) == 1
    with open(m, "a") as f:
        f.write(', "Train/mean_reward": 0.7}\n')
    assert [r["step"] for r in METRICS.rows(m)] == [1, 2]
    m.write_text('{"iteration": 100, "velocity_mae_mps": 0.3}\n')
    METRICS.files.pop(m, None)
    assert METRICS.rows(m)[0]["step"] == 100, "F26 metrics use 'iteration'"
    assert F26.clip_id("kimodo/wave_00") == "kimodo__wave_00"
    try:
        F26.clip_id("a b/c")
        raise AssertionError("unsafe clip id allowed")
    except ValueError:
        pass
    F26.write_manifest(tmp / "f26" / "manifest.csv", ["kimodo/wave_00"])
    import csv as _csv
    with open(tmp / "f26" / "manifest.csv", encoding="utf-8-sig", newline="") as f:
        assert list(_csv.DictReader(f)) == [{"후보 ID": "kimodo__wave_00", "SOMA Uniform 원본 경로": "kimodo/wave_00.bvh"}]
    (tmp / "f26" / "checkpoint.pt").write_bytes(b"")
    (tmp / "f26" / "checkpoint-10000.pt").write_bytes(b"")
    (tmp / "f26" / "checkpoint-2000.pt").write_bytes(b"")
    assert F26.checkpoints(tmp / "f26") == ["checkpoint.pt", "checkpoint-10000.pt", "checkpoint-2000.pt"]
    assert F26.onnx_step(tmp / "f26", tmp / "f26" / "checkpoint-2000.pt")["cmd"][4].endswith("policy_2000.onnx")
    assert F26.ROBOT in ROBOTS and len(F26.JOINTS) == 26
    for tool in ("retarget_torsofix", "clear_arm_contacts", "seed_to_qpos_noumr", "convert_all", "audit50", "stretch",
                 "elbow_stats", "human_knees", "seed_audit_bones", "human_spine", "torso_pitch_folder", "qa"):
        assert (F26.BASE / f"{tool}.py").is_file(), tool
    (tmp / "f26" / "retarget_methods.json").write_text(json.dumps({"kimodo/a": {"qa_ok": False}, "kimodo/b": {"qa_ok": True},
                                                                   "kimodo/c": {"method": "umr"}}))
    assert F26.qa_excluded(tmp / "f26" / "npz") == {"kimodo/a"}
    (tmp / "set").mkdir(); (tmp / "set" / "kimodo__a.npz").write_bytes(b"")
    F26.link_motions(tmp / "lk", [("kimodo/a", tmp / "set" / "kimodo__a.npz")], True, tmp / "set")
    assert [x.name for x in (tmp / "lk").iterdir()] == ["kimodo__a.npz"], "picked clip already in the set is linked once"
    if F26.paths()["sm_python"].is_file():  # this PC: the turning + Kimodo-style command line
        try:
            cmd = F26.train_steps(tmp / "run", [], {"style_source": "kimodo", "turning": True, "max_speed": 1.5,
                                                    "max_yaw_rate": .6})[0]["cmd"]
            assert cmd[2].endswith("train_velocity_turn.py") and "--max-yaw-rate" in cmd and "0.6" in cmd
            assert any(x.endswith("style_cycles.json") for x in cmd)
        except ValueError as e:  # no Kimodo style set built yet
            print("Kimodo style set check skipped:", e)
    try:
        import numpy as np
        p = tmp / "x.npz"
        np.savez(p, fps=np.array([50.0]), joint_pos=np.zeros((101, 29), np.float32))
        i = npz_info(p)
        assert i["frames"] == 101 and i["fps"] == 50.0 and i["duration"] == 2.02 and i["dofs"] == 29, i
    except ImportError:
        print("numpy not installed: npz_info check skipped")
    shutil.rmtree(tmp)
    print("selftest ok")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=7870)
    p.add_argument("--gpu", type=int, help="CUDA device index for all jobs (sets CUDA_VISIBLE_DEVICES)")
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--selftest", action="store_true")
    a = p.parse_args()
    if a.selftest:
        return selftest()
    APP["gpu"] = a.gpu
    for d in (HUMAN_DIR, ROBOT_DIR, RUNS):
        d.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    APP["port"] = server.server_address[1]
    url = f"http://127.0.0.1:{APP['port']}/"
    print(f"SuperMimic Trainer GUI: {url}  (loopback only)")
    if not a.no_browser:
        threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for job in JOBS.values():
            if job.running():
                job.stop()


PAGE = (GUI_DIR / "page.html").read_text(encoding="utf-8") if (GUI_DIR / "page.html").exists() else "page.html missing"

if __name__ == "__main__":
    main()
