"""F26 (Humanoid v10, 26 DoF) backend for the SuperMimic GUI.

Pipeline (all heavy work runs in the user's existing F26 tooling, unmodified):

    Kimodo SOMA BVH (tab 0)
      -> HR2 planner-v10/retarget.py   SOMA v10 IK seed + UMR, 30 Hz qpos      (tab 1)
      -> tools/f26_to50hz.py           HR2 prepare_motions.convert, 50 Hz + velocity_command labels
      -> HR2 supermimic-v10/train_velocity.py   velocity (joystick) policy, Default Pose V2 recipe (tab 2)
      -> HR2 supermimic-v10/export_velocity_onnx.py   one policy.onnx (obs 93 -> actions 26)
      -> HR2 supermimic-v10/play_velocity.py          Viser playback (tab 3)

"HR2" is the user's `Humanoid Retargeting 2` checkout. Its saved runs are evidence: this module only reads from it
and writes every output under this repository (Data/robot_data/humanoid_v10_f26, runs/).
Paths are defaults below, overridden by keys of the same name in `f26_settings.json` at the repository root.
"""
import csv
import json
import os
import re
from pathlib import Path

ROBOT = "humanoid_v10_f26"
ROOT = Path(__file__).resolve().parent.parent
TOOLS = Path(__file__).resolve().parent / "tools"
SETTINGS = ROOT / "f26_settings.json"
HOME = Path.home()
HR2 = HOME / "Documents/ChatGPT/Humanoid Retargeting 2"
GUI_RUNS = HOME / "stkim_ws/supermimic_gui/runs"

# Defaults reproduce runs/20261207-051500-velocity-style30-gait-defaultV2-scratch100k (the deployed 70k ONNX recipe).
DEFAULTS = {
    "hr2": str(HR2),
    "sm_python": "/tmp/cocelo-supermimic-official/supermimic/.venv/bin/python",
    "umr_checkout": "/tmp/v10-umr",
    "smplx_model": str(HOME / "stkim_ws/stkim_ws/neural_motion_retargeting/.cache/official/human/assets/SMPLX_NEUTRAL.npz"),
    # "soma" method = the training base motions' pipeline: HR2's own .venv (audit_motion, prepare_motions) + v10 URDF.
    "hr2_python": str(HR2 / ".venv/bin/python"),
    "urdf": str(HOME / "stkim_ws/stkim_ws/humanoid_v10/urdf/humanoid_v9.urdf"),
    "torso_r_weight": 20.0,
    # HR2 soma-v10/umr-v10/runtime.sh environment (its V10_UMR_* variables); built by tools/f26_runtimes_setup.sh.
    "umr_python_env": str(HOME / "stkim_ws/f26_runtimes/umr-py312"),
    "umr_extra_packages": str(HOME / "stkim_ws/f26_runtimes/umr-extra"),
    "umr_embree_lib": str(HOME / "stkim_ws/f26_runtimes/embree/lib"),
    # SOMA retargeting scales human root motion by this factor for F26 (source_audit soma_scale); Kimodo batch paths
    # are authored at robot_speed / soma_scale so the retargeted clip moves at the requested robot speed.
    "soma_scale": 0.7031,
    # Kimodo's own python; on ARM64 install Kimodo yourself and point this at its venv (setup.sh is x86_64-only).
    "kimodo_python": str(ROOT / "kimodo/.venv/bin/python"),
    "base_motions": str(GUI_RUNS / "20261206-230000-velocity-bones547-88x3-style30/motions50"),
    "style_cycles": str(GUI_RUNS / "20261206-215000-style-cycles/style_cycles_user_retimed.json"),
    "gait_targets": str(GUI_RUNS / "20261206-215000-style-cycles/targets_user_retimed.json"),
    "max_speed": 1.8,
    # Kimodo style set (tools/f26_style_refs.py + f26_motion_set.py output dir); "" = newest runs/f26_style/<stamp>.
    "kimodo_style_dir": "",
    "max_yaw_rate": 0.8,
    "turn_fraction": 0.5,
    "strong_turn_reward": True,
    "default_pose": "v2",
    "style_ignore_joints": "left_wrist_joint,right_wrist_joint",
    "envs": 1024,
    "iterations": 100000,
}

JOINTS = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint", "left_ankle_pitch_joint",
    "left_ankle_roll_joint", "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint", "torso_yaw_joint", "torso_roll_joint", "torso_pitch_joint",
    "head_joint", "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_joint", "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_joint",
]
PLOT = ["left_hip_pitch_joint", "left_knee_joint", "torso_yaw_joint", "left_shoulder_pitch_joint", "left_elbow_joint",
        "right_shoulder_pitch_joint", "right_elbow_joint"]
CLIP_OK = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,160}$")
NO_PYTHONPATH = ["PYTHONPATH"]  # a ROS PYTHONPATH breaks the pinned runtimes


def settings():
    values = dict(DEFAULTS)
    if SETTINGS.is_file():
        user = json.loads(SETTINGS.read_text(encoding="utf-8"))
        unknown = set(user) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"f26_settings.json: unknown keys {sorted(unknown)}")
        values.update(user)
    return values


def runtime_env(cfg=None):
    """V10_UMR_* variables for HR2 runtime.sh, so its Python env lives outside /tmp (survives reboots)."""
    cfg = cfg or settings()
    return {"V10_UMR_PYTHON_ENV": str(Path(cfg["umr_python_env"]).expanduser()),
            "V10_UMR_EXTRA_PACKAGES": str(Path(cfg["umr_extra_packages"]).expanduser()),
            "V10_UMR_EMBREE_LIB": str(Path(cfg["umr_embree_lib"]).expanduser())}


def paths(cfg=None):
    cfg = cfg or settings()
    hr2 = Path(cfg["hr2"]).expanduser()
    p = {k: Path(str(cfg[k])).expanduser() for k in ("sm_python", "umr_checkout", "smplx_model", "kimodo_python",
                                                    "base_motions", "style_cycles", "gait_targets", "hr2_python", "urdf")}
    p.update(hr2=hr2, sm_dir=hr2 / "supermimic-v10", robot_xml=hr2 / "soma-v10/umr-v10/v10.xml",
             runtime=hr2 / "soma-v10/umr-v10/runtime.sh", retarget=hr2 / "planner-v10/retarget.py")
    return p


def status():
    """What the F26 steps need, as {name: bool}. The /tmp runtimes disappear after a reboot."""
    try:
        p = paths()
    except (ValueError, OSError):
        return {"f26_settings": False}
    return {"f26_hr2": p["hr2"].is_dir(), "f26_robot": p["robot_xml"].is_file(),
            "f26_retarget": p["retarget"].is_file() and p["runtime"].is_file()
            and (Path(runtime_env()["V10_UMR_PYTHON_ENV"]) / "bin/python").exists(),
            "f26_umr": p["umr_checkout"].is_dir(), "f26_smplx": p["smplx_model"].is_file(),
            "f26_sm_python": p["sm_python"].is_file(),
            "f26_train": (p["sm_dir"] / "train_velocity.py").is_file()
            and (p["sm_dir"] / "export_velocity_onnx.py").is_file(),
            "f26_base_motions": p["base_motions"].is_dir(), "f26_kimodo": p["kimodo_python"].is_file()}


def clip_id(rel):
    """Data/human_soma_data/<rel>.bvh -> a flat clip id that is safe as a file name ("kimodo/wave_00" -> "kimodo__wave_00")."""
    cid = rel.replace("/", "__")
    if not CLIP_OK.match(cid):
        raise ValueError(f"Unsupported motion name for F26: {rel}")
    return cid


def write_manifest(path, rels):
    """The CSV planner-v10/retarget.py reads (--manifest): clip id and the BVH path relative to --source."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["후보 ID", "SOMA Uniform 원본 경로"])
        for rel in rels:
            w.writerow([clip_id(rel), f"{rel}.bvh"])


METHODS = {"soma": "SOMA만 (v10 IK)", "umr": "SOMA + UMR"}
BASE = TOOLS / "f26_base"  # copies of the tools that built the training base motions (see reference_pipeline.sh)


def methods_record(npz_dir):
    """retarget_methods.json next to npz_dir: {rel: {"method": ..., "qa_ok": ...}}."""
    record = Path(npz_dir).parent / "retarget_methods.json"
    return json.loads(record.read_text(encoding="utf-8")) if record.is_file() else {}


def qa_excluded(npz_dir):
    """Clips the base-pipeline QA rejected (kept on disk for viewing, left out of training)."""
    return {rel for rel, r in methods_record(npz_dir).items() if r.get("qa_ok") is False}


def soma_base_steps(p, cfg, rels, human_dir, run_dir, csv_dir, npz_dir, jobs, device):
    """The 20261206-050000-tracking-bones-diverse pipeline (f26_base/reference_pipeline.sh) for the given clips:
    SOMA IK with the knee (+3 deg lower limit) / elbow-calibration / torso (TORSO_R_WEIGHT) fixes -> arm-contact
    clear -> audit_motion grounding -> qpos (no UMR) -> 50 Hz + velocity_command (prepare_motions.convert) ->
    stretch to the F26 joint-speed limits -> audit -> QA (elbow, knee snaps, torso lean, waist jumps, audit, stretch)."""
    ids = [clip_id(r) for r in rels]
    hr2, sm, hpy, runtime, r = str(p["hr2"]), str(p["sm_python"]), str(p["hr2_python"]), str(p["runtime"]), str(run_dir)
    xml = str(p["robot_xml"])
    env = {"F26_HR2": hr2, **runtime_env(cfg)}

    def sm_step(*args, cwd=hr2):
        return {"cmd": [sm, *map(str, args)], "cwd": cwd, "env": env, "unset": NO_PYTHONPATH}

    def hr2_step(*args, cwd=hr2):
        return {"cmd": [hpy, *map(str, args)], "cwd": cwd, "env": env, "unset": NO_PYTHONPATH}

    def rt_step(*args):
        return {"cmd": ["bash", runtime, *map(str, args)], "cwd": hr2, "env": env, "unset": NO_PYTHONPATH}

    manifest = run_dir / "manifest.csv"
    retarget = rt_step(BASE / "retarget_torsofix.py", "--manifest", manifest, "--source", human_dir, "--run", run_dir,
                       "--model", p["smplx_model"], "--device", device, "--jobs", jobs, "--stage", "inputs",
                       *[a for cid in ids for a in ("--clip", cid)])
    retarget["before"] = lambda: write_manifest(manifest, rels)
    retarget["env"] = {**env, "TORSO_R_WEIGHT": str(cfg["torso_r_weight"])}
    elbow = rt_step(BASE / "elbow_stats.py", run_dir, run_dir / "elbow")
    elbow["before"] = lambda: (run_dir / "elbow").mkdir(parents=True, exist_ok=True)
    first_qpos = sm_step("-I", BASE / "seed_to_qpos_noumr.py", xml, run_dir / "grounded" / f"{ids[0]}.csv",
                         run_dir / "umr_format" / f"{ids[0]}.npz")
    first_qpos["before"] = lambda: (run_dir / "umr_format").mkdir(parents=True, exist_ok=True)
    return [
        retarget,
        sm_step(BASE / "clear_arm_contacts.py", run_dir / "seeds", run_dir / "seeds_clear", run_dir / "arm_contacts.json"),
        hr2_step(p["hr2"] / "soma-v10/audit_motion.py", "--mjcf", "umr-v10/v10.xml", "--urdf", p["urdf"],
                 "--report", run_dir / "raw_audit.json", "--grounded-dir", run_dir / "grounded",
                 *[run_dir / "seeds_clear" / f"{cid}.csv" for cid in ids], cwd=str(p["hr2"] / "soma-v10")),
        first_qpos,
        *[sm_step("-I", BASE / "seed_to_qpos_noumr.py", xml, run_dir / "grounded" / f"{cid}.csv",
                  run_dir / "umr_format" / f"{cid}.npz") for cid in ids[1:]],
        hr2_step(BASE / "convert_all.py", run_dir / "umr_format", run_dir / "motions50_x1", run_dir / "conversion_failed.json"),
        sm_step("-I", BASE / "audit50.py", run_dir / "motions50_x1", xml, run_dir / "audit50_x1.json"),
        hr2_step(BASE / "stretch.py", run_dir / "audit50_x1.json", run_dir / "umr_format", run_dir / "motions50_x1",
                 run_dir / "motions50", run_dir / "stretch_factors.csv"),
        sm_step("-I", BASE / "audit50.py", run_dir / "motions50", xml, run_dir / "audit50.json"),
        elbow,
        rt_step(BASE / "human_knees.py", run_dir),
        sm_step(BASE / "seed_audit_bones.py", run_dir, run_dir / "grounded", run_dir / "seed_audit_grounded.json"),
        rt_step(BASE / "human_spine.py", run_dir / "source_audit", run_dir / "human_spine.json", *ids),
        sm_step(BASE / "torso_pitch_folder.py", run_dir / "torso_pitch.json", run_dir / "motions50",
                cwd=str(p["sm_dir"])),
        hr2_step("-I", BASE / "qa.py", run_dir),
        sm_step("-u", TOOLS / "f26_publish.py", "--run", run_dir, "--out-dir", npz_dir, "--csv-dir", csv_dir,
                "--clips-json", json.dumps(dict(zip(ids, rels)))),
    ]


def retarget_steps(rels, human_dir, run_dir, csv_dir, npz_dir, jobs=3, device="cuda", method="soma"):
    """Kimodo/SOMA BVH -> F26 50 Hz clips. Each call uses a new run_dir: retarget.py refuses changed inputs.

    method "soma": the training base motions' SOMA-only pipeline (soma_base_steps); QA failures are flagged, not deleted.
    method "umr":  retarget.py --stage both (SOMA seed + UMR), the UMR qpos is converted.
    """
    cfg = settings()
    p = paths(cfg)
    if device not in ("cuda", "cpu") or not 1 <= jobs <= 16 or method not in METHODS:
        raise ValueError("device must be cuda or cpu, jobs 1-16, method soma or umr.")
    need = ("hr2", "retarget", "runtime", "smplx_model", "sm_python", "robot_xml") + \
        (("umr_checkout",) if method == "umr" else ("hr2_python", "urdf"))
    missing = [k for k in need if not p[k].exists()]
    if missing:
        raise ValueError("F26 리타게팅에 필요한 경로가 없습니다: " + ", ".join(f"{k}={p[k]}" for k in missing)
                         + " (f26_settings.json 확인)")
    if method == "soma":
        return soma_base_steps(p, cfg, rels, human_dir, run_dir, csv_dir, npz_dir, jobs, device)
    ids = [clip_id(r) for r in rels]
    manifest = run_dir / "manifest.csv"
    clip_args = [a for cid in ids for a in ("--clip", cid)]
    pairs = json.dumps(dict(zip(ids, rels)))
    return [
        {"before": lambda: write_manifest(manifest, rels),
         "cmd": ["bash", str(p["runtime"]), str(p["retarget"]), "--manifest", str(manifest), "--source", str(human_dir),
                 "--run", str(run_dir), "--model", str(p["smplx_model"]), "--umr", str(p["umr_checkout"]),
                 "--device", device, "--jobs", str(jobs), "--stage", "both",
                 *clip_args],
         "cwd": str(p["hr2"]), "env": runtime_env(cfg), "unset": NO_PYTHONPATH},
        {"cmd": [str(p["sm_python"]), "-u", str(TOOLS / "f26_to50hz.py"), "--hr2", str(p["hr2"]),
                 "--source", method, "--umr", str(run_dir / "umr"), "--seeds", str(run_dir / "seeds"),
                 "--work-dir", str(run_dir / "soma30"), "--out-dir", str(npz_dir),
                 "--csv-dir", str(csv_dir), "--clips-json", pairs],
         "unset": NO_PYTHONPATH},
    ]


def kimodo_style_dir(cfg=None):
    """The Kimodo style set: style_cycles.json, targets.json and motion_set/motions50 (f26_style_refs + f26_motion_set)."""
    cfg = cfg or settings()
    if cfg["kimodo_style_dir"]:
        return Path(cfg["kimodo_style_dir"]).expanduser()
    sets = sorted(d for d in (ROOT / "runs/f26_style").glob("*/") if (d / "motion_set/motions50").is_dir())
    if not sets:
        raise ValueError("Kimodo 스타일 세트가 없습니다 (tools/f26_style_refs.py, f26_motion_set.py 실행 필요).")
    return sets[-1]


def link_motions(dest, own, include_base, base_dir=None):
    """runs/<name>/motions50: symlinks to the chosen F26 clips (+ the base reference set). Names must be unique."""
    p = paths()
    base_dir = Path(base_dir or p["base_motions"])
    dest.mkdir(parents=True, exist_ok=True)
    seen = {}
    sources = []
    if include_base:
        base = sorted(x for x in base_dir.glob("*.npz") if not x.name.endswith(".partial.npz"))
        if not base:
            raise ValueError(f"기본 레퍼런스 모션이 없습니다: {base_dir}")
        sources += [(x.name, x) for x in base]
    sources += [(f"{clip_id(rel)}.npz", path) for rel, path in own]
    for name, src in sources:
        if name in seen and Path(seen[name]).resolve() == Path(src).resolve():
            continue  # a picked Kimodo clip the Kimodo motion set already holds
        if name in seen:
            raise ValueError(f"같은 이름의 모션이 두 번 있습니다: {name}")
        seen[name] = src
        link = dest / name
        if link.is_symlink() or link.exists():
            link.unlink()
        os.symlink(Path(src).resolve(), link)
    return len(sources)


def train_steps(run_dir, own, req):
    """train_velocity.py (or tools/f26_train/train_velocity_turn.py with turning) into run_dir, then
    export_velocity_onnx.py -> run_dir/policy.onnx. style_source "kimodo" swaps in the Kimodo style set."""
    cfg = settings()
    p = paths(cfg)
    if not p["sm_python"].is_file() or not (p["sm_dir"] / "train_velocity.py").is_file():
        raise ValueError(f"SuperMimic F26 런타임이 없습니다: {p['sm_python']}, {p['sm_dir']}")
    envs = int(req.get("num_envs") or cfg["envs"])
    iters = int(req.get("max_iterations") or cfg["iterations"])
    max_speed = float(req.get("max_speed") or cfg["max_speed"])
    pose = req.get("default_pose") or cfg["default_pose"]
    if envs < 2 or iters < 1 or not 0.15 <= max_speed <= 6 or pose not in ("zero", "v2"):
        raise ValueError("환경 수 2 이상, iteration 1 이상, 최대 속도 0.15–6 m/s, 기본 자세 zero/v2.")
    include_base = bool(req.get("include_base", True))
    kimodo = req.get("style_source") == "kimodo"
    turning = bool(req.get("turning"))
    base_dir, style_files = p["base_motions"], {"style_cycles": p["style_cycles"], "gait_targets": p["gait_targets"]}
    if kimodo:
        d = kimodo_style_dir(cfg)
        base_dir, style_files = d / "motion_set/motions50", {"style_cycles": d / "style_cycles.json",
                                                              "gait_targets": d / "targets.json"}
        top = max(b["bin"] for b in json.loads(style_files["style_cycles"].read_text())["bins"])
        if max_speed > top + 1e-6:
            raise ValueError(f"Kimodo 스타일 세트의 최고 구간은 {top} m/s 입니다. 최대 속도를 {top} 이하로 하세요.")
    motions = run_dir / "motions50"
    script = TOOLS / "f26_train/train_velocity_turn.py" if turning else p["sm_dir"] / "train_velocity.py"
    cmd = [str(p["sm_python"]), "-u", str(script), "--robot", str(p["robot_xml"]),
           "--motions", str(motions), "--training-dir", str(run_dir), "--envs", str(envs), "--iterations", str(iters),
           "--max-speed", str(max_speed), "--default-pose", pose]
    if turning:
        yaw = float(req.get("max_yaw_rate") or cfg["max_yaw_rate"])
        if not 0 < yaw <= 3:
            raise ValueError("최대 yaw rate는 0–3 rad/s.")
        cmd += ["--max-yaw-rate", str(yaw), "--turn-fraction", str(cfg["turn_fraction"])]
        cmd += ["--strong-turn-reward"] if cfg["strong_turn_reward"] else []
    if req.get("style", True):
        for key, flag in (("style_cycles", "--style-cycles"), ("gait_targets", "--gait-targets")):
            if not Path(style_files[key]).is_file():
                raise ValueError(f"{key} 파일이 없습니다: {style_files[key]} (스타일 보상을 끄거나 f26_settings.json 수정)")
            cmd += [flag, str(style_files[key])]
        cmd += ["--gait-height-weight", "0.5", "--gait-spacing-weight", "0.5", "--gait-stand-weight", "0.25"]
        if cfg["style_ignore_joints"]:
            cmd += ["--style-ignore-joints", cfg["style_ignore_joints"]]
    warm = (req.get("warm_start") or "").strip()
    if warm:
        if not Path(warm).expanduser().exists():
            raise ValueError(f"warm start 체크포인트가 없습니다: {warm}")
        cmd += ["--warm-start", str(Path(warm).expanduser())]
    cmd += req.get("extra_args") or []
    return [{"before": lambda: link_motions(motions, own, include_base, base_dir), "cmd": cmd, "cwd": str(p["sm_dir"]),
             "unset": NO_PYTHONPATH},
            onnx_step(run_dir)]


def onnx_step(run_dir, checkpoint=None):
    """Export (CPU, checked against PyTorch to 1e-4) to runs/<name>/policy[_<iteration>].onnx + .json report."""
    p = paths()
    ckpt = Path(checkpoint) if checkpoint else run_dir / "checkpoint.pt"
    out = run_dir / ("policy.onnx" if ckpt.name == "checkpoint.pt" else f"policy_{ckpt.stem.split('-')[-1]}.onnx")
    return {"cmd": [str(p["sm_python"]), "-u", str(p["sm_dir"] / "export_velocity_onnx.py"), str(ckpt), str(out),
                    "--robot", str(p["robot_xml"])],
            "cwd": str(p["sm_dir"]), "env": {"CUDA_VISIBLE_DEVICES": ""}, "unset": NO_PYTHONPATH}


def checkpoints(run_dir):
    """checkpoint.pt first, then any checkpoint-*.pt snapshots, newest iteration first."""
    snaps = sorted(run_dir.glob("checkpoint-*.pt"), key=lambda x: int(re.sub(r"\D", "", x.stem) or 0), reverse=True)
    return (["checkpoint.pt"] if (run_dir / "checkpoint.pt").is_file() else []) + [x.name for x in snaps]


def onnx_files(run_dir):
    return sorted(x.name for x in run_dir.glob("policy*.onnx") if not x.name.endswith(".tmp.onnx"))


def play_step(run_dir, checkpoint, port):
    """HR2 play_velocity.py, or tools/f26_train/play_velocity_turn.py (yaw slider) for runs trained with turning."""
    p = paths()
    config = run_dir / "run_config.json"
    turning = config.is_file() and "turn" in json.loads(config.read_text(encoding="utf-8"))
    script = TOOLS / "f26_train/play_velocity_turn.py" if turning else p["sm_dir"] / "play_velocity.py"
    return {"cmd": [str(p["sm_python"]), "-u", str(script), "--robot", str(p["robot_xml"]),
                    "--checkpoint", str(run_dir / checkpoint), "--port", str(port)],
            "cwd": str(p["sm_dir"]), "unset": NO_PYTHONPATH}
