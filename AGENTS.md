# AGENTS.md — install and run SuperMimic Trainer GUI

You are an AI coding agent (Claude Code or similar). A person pointed you at this file, usually with a message like
"Read https://github.com/Seungtae451/Supermimic_GUI/blob/main/AGENTS.md and follow it to install and run it."
Do the steps below yourself, in order, without asking the person unless a step says **ASK**.
Talk to the person in the language they wrote to you in (Korean by default for this repository).

What this repository is: a local browser GUI (Python standard library server on `127.0.0.1:7870`) that runs, tab by tab,
text-to-motion generation (NVIDIA Kimodo) → human-to-robot retargeting (NVIDIA SOMA Retargeter) → SuperMimic policy
training → MuJoCo-Warp simulation playback, for the Unitree G1 humanoid. The upstream code is pinned as unmodified git
submodules. `bash scripts/setup.sh` builds three uv virtual environments (CUDA runtime as pip wheels inside them);
`bash scripts/run_gui.sh` starts the GUI. Everything uses ordinary, company-approved channels: GitHub and PyPI
(or the company PyPI mirror).

Rules for the whole task:
- Do not run `sudo` unless the person said yes in Step 2. Never change the NVIDIA driver, system CUDA, shell profiles or git config.
- Never delete or overwrite a folder you did not create in this task without **ASK**.
- Never disable TLS certificate checks. Never ask the person to paste a password or token into the chat.
- `setup.sh` is safe to re-run; when in doubt, fix the cause and run it again rather than editing scripts.
- Report exactly what you did and what you verified. If a step failed, say so with the last lines of the error output.

---

## Step 0 — Is the goal install, or install and run?

- "설치해 줘" / install only → Steps 1–4 and 6 (skip Step 5).
- "설치하고 실행해 줘" / install and run (the default request in the README) → Steps 1–6.
- Already installed and they want the latest version → Step 3 "update", then 4–6.

## Step 1 — Find out where you are running

Run:

```bash
uname -sm; cat /etc/os-release 2>/dev/null | grep -E '^(PRETTY_NAME)='
echo "HOME=$HOME  SSH=${SSH_CONNECTION:+yes}  DISPLAY=${DISPLAY:-none}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>&1 | head -4
for c in git git-lfs ffmpeg python3 curl tmux; do printf '%-8s %s\n' "$c" "$(command -v $c || echo MISSING)"; done
df -h "$HOME" | tail -1
curl -sSfI --max-time 15 https://pypi.org/simple/ >/dev/null && echo "pypi: ok" || echo "pypi: NOT reachable"
timeout 30 git ls-remote https://github.com/Seungtae451/Supermimic_GUI.git HEAD >/dev/null && echo "github: ok" || echo "github: NOT reachable"
env | grep -E '^(PYPI_MIRROR|PIP_INDEX_URL|UV_DEFAULT_INDEX|UV_INDEX_URL|SSL_CERT_FILE|HF_ENDPOINT)=' || true
```

Decide with these rules (stop at the first one that says stop):

| Check | Rule |
|---|---|
| OS | Must be `Linux x86_64`. Windows or macOS → **stop** and tell the person this tool needs a Linux PC/server with an NVIDIA GPU (Ubuntu 22.04 / 24.04 tested). Windows WSL2 is not tested. |
| GPU | `nvidia-smi` must work and show driver **525 or newer**. No `nvidia-smi` → **stop**: the NVIDIA driver must be installed first (the person or their admin does this). Driver 525–579 is fine: setup picks CUDA 12 builds automatically. |
| Disk | About **40 GB** free in `$HOME` (environments ~20 GB + Kimodo model cache ~20 GB). Less → **ASK** whether to continue with `SKIP_KIMODO=1` (needs ~20 GB). |
| Tools | `git`, `git-lfs`, `python3`, `curl` are required; `ffmpeg` is needed for preview videos; `tmux` is recommended. Missing → Step 2. |
| Network: PyPI | `pypi: ok` → nothing to do. `NOT reachable` → company network: **ASK** for the company PyPI mirror URL (a `.../simple` URL) and use it as `PYPI_MIRROR` in Step 3. If `PIP_INDEX_URL` is already set, use that value. |
| Network: GitHub | Must be reachable (clone + submodules + Git LFS). If not, **stop** and tell the person. |
| Local PC or server | `SSH=yes` or `DISPLAY=none` → **remote server**: start the GUI with `--no-browser` and give the person the SSH tunnel command in Step 6. Otherwise it is the person's own PC and the browser opens by itself. |

## Step 2 — System packages (only if something is missing)

If `git`, `git-lfs`, `curl`, `python3` or `ffmpeg` is missing, **ASK** once: "필요한 시스템 패키지(<목록>)를 sudo로 설치해도 될까요?"
If yes:

```bash
sudo apt-get update && sudo apt-get install -y git git-lfs ffmpeg curl python3 tmux
```

If no (or sudo is not available), tell the person which packages their admin must install. `ffmpeg` alone may be skipped:
everything works except preview videos. Stop if any of `git`, `git-lfs`, `python3`, `curl` is still missing.

## Step 3 — Get the code and install

Default location: `~/Supermimic_GUI`. If the person named another folder, use it.

```bash
APP="$HOME/Supermimic_GUI"
if [ -d "$APP/.git" ]; then
  git -C "$APP" remote get-url origin        # must end with Seungtae451/Supermimic_GUI(.git)
  git -C "$APP" pull --ff-only && git -C "$APP" submodule update --init --recursive     # update
else
  git clone --recursive https://github.com/Seungtae451/Supermimic_GUI.git "$APP"
fi
cd "$APP"
```

- If `$APP` exists but is not this repository, do not touch it: use `APP="$HOME/Supermimic_GUI_app"` instead.
- If `git pull --ff-only` fails because of local changes, **ASK** before discarding anything.

Install (takes about 10–30 minutes and downloads several GB; run it in the foreground and keep the log):

```bash
cd "$APP"
bash scripts/setup.sh 2>&1 | tee /tmp/supermimic_setup.log
```

Add environment variables in front when Step 1 said so (they can be combined):

| Situation | Prefix |
|---|---|
| Company PyPI mirror | `PYPI_MIRROR=https://<mirror>/.../simple` |
| Company CA bundle file given by the person | `SSL_CERT_FILE=/path/to/ca-bundle.pem` |
| Not enough disk / person does not need text-to-motion | `SKIP_KIMODO=1` |
| uv cannot download Python (GitHub release downloads blocked) | `UV_PYTHON_INSTALL_MIRROR=<mirror>` (ask the person) |

Example: `PYPI_MIRROR=https://nexus.example/repository/pypi/simple bash scripts/setup.sh 2>&1 | tee /tmp/supermimic_setup.log`

**Success check** — all of these must be true:

```bash
tail -n 25 /tmp/supermimic_setup.log
grep -q 'selftest ok' /tmp/supermimic_setup.log && grep -q 'Done. Start the GUI' /tmp/supermimic_setup.log && echo SETUP_OK
grep -E 'CUDA available|CUDA devices|SuperMimic tasks|kimodo ok' /tmp/supermimic_setup.log
```

- `SETUP_OK` is printed.
- `CUDA available: True` and `CUDA devices: ['cuda:0', ...]` (on a GPU machine). `False` / `none` → see Troubleshooting.
- `SuperMimic tasks:` lists `SuperMimic-GenCoord-G1` and `SuperMimic-MaxCoord-G1`.
- `kimodo ok` (unless `SKIP_KIMODO=1`). `Hugging Face token: missing` is normal at this point (Step 5).

If it failed, find the first real error in the log, match it in Troubleshooting below, fix the cause, and run
`bash scripts/setup.sh` again. Try at most 3 times; then report the error to the person.

## Step 4 — Start the GUI and check it

Start it so it keeps running after your session ends (training stops when the GUI stops):

```bash
cd "$APP"
if command -v tmux >/dev/null; then
  tmux new-session -d -s supermimic "bash scripts/run_gui.sh --no-browser 2>&1 | tee /tmp/supermimic_gui.log"
else
  nohup bash scripts/run_gui.sh --no-browser > /tmp/supermimic_gui.log 2>&1 &
fi
sleep 5; cat /tmp/supermimic_gui.log
```

- Add `--gpu <index>` if the person asked for a specific GPU. Use `--port 7871` (and that port below) if 7870 is taken.
- On the person's own desktop PC you may drop `--no-browser` so the browser opens, or just open `http://127.0.0.1:7870/` for them.
- Add `HF_ENDPOINT=https://<mirror>` in front of `bash scripts/run_gui.sh` only if the person gave a company Hugging Face mirror.

**Success check:**

```bash
curl -s -o /dev/null -w 'page %{http_code}\n' http://127.0.0.1:7870/
curl -s http://127.0.0.1:7870/api/state | python3 -c '
import json, sys
e = json.load(sys.stdin)["env"]
need = ["uv", "soma", "soma_env", "soma_lfs", "supermimic", "supermimic_env", "kimodo", "kimodo_env"]
bad = [k for k in need if not e.get(k)]
print("GPU:", ", ".join(g["name"] for g in e.get("gpu") or []) or "none")
print("Hugging Face token:", "saved" if e.get("hf_token") else "not saved")
print("ENV OK" if not bad else "ENV MISSING: " + ", ".join(bad))'
```

Expect `page 200`, `ENV OK` and the GPU name. With `SKIP_KIMODO=1`, `kimodo_env` missing is expected.
The log line `SuperMimic Trainer GUI: http://127.0.0.1:7870/  (loopback only)` also confirms the start.
The server answers only on `127.0.0.1`; `{"error": "Forbidden"}` means the request used another host name.

## Step 5 — Hugging Face token for text-to-motion (only if Kimodo is installed)

Tab **0 동작 생성** needs a Hugging Face read token whose account accepted the license of the gated model
`meta-llama/Meta-Llama-3-8B-Instruct`. If Step 4 printed `Hugging Face token: saved`, skip this step.
Otherwise do not ask for the token in the chat; tell the person:
1. Accept the license at https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct (approval takes minutes to hours).
2. Create a Read token at https://huggingface.co/settings/tokens/new?tokenType=read
3. Paste it in the GUI: tab **0 동작 생성** → **Hugging Face 토큰** → **저장**.
The first generation downloads about 16 GB into `~/.cache/huggingface`. Tabs 1–3 work without the token.

## Step 6 — Tell the person

Report in their language, briefly:
1. Where it is installed (`$APP`), which options you used (mirror, `cu12` if the log says so, `SKIP_KIMODO`), and what you verified
   (SETUP_OK, GPU name, `ENV OK`, page 200).
2. How to open it:
   - Own PC: `http://127.0.0.1:7870/`
   - Remote server: on their own PC run `ssh -N -L 7870:127.0.0.1:7870 -L 8090:127.0.0.1:8090 <user>@<server>`, then open
     `http://127.0.0.1:7870/` (8090 is the simulation viewer).
3. How it is running: `tmux attach -t supermimic` to see it, `Ctrl+C` there to stop it (or `kill` the PID if you used nohup).
   Restart later with `cd $APP && bash scripts/run_gui.sh`.
4. What to do first: tab **1 리타게팅** → **예제 가져오기** → retarget a sample → **미리보기 렌더** is the quickest end-to-end check.
   Then Step 5 for text-to-motion, and the user manual `docs/MANUAL.md` for training and simulation.
5. How to update: `cd $APP && git pull && git submodule update --init --recursive && bash scripts/setup.sh`.

---

## Troubleshooting

| Symptom (in the setup or GUI log) | Do this |
|---|---|
| `invalid peer certificate`, `certificate verify failed`, `Cannot reach ... with a trusted certificate` | Check `date` first (a wrong clock breaks every certificate). Otherwise the company network re-signs TLS: **ASK** for the company CA bundle path and re-run with `SSL_CERT_FILE=<path>`, or have the admin install the CA system-wide (`/usr/local/share/ca-certificates/` + `update-ca-certificates`). Never turn off verification. |
| `No solution found ... no version of <pkg>==<ver>` | The mirror lacks that version. setup.sh already relaxes such pins (it prints what it changed). If it still fails, `git pull` (newer fixes) and re-run; if it names `torch`, the mirror is missing torch 2.10.0 / the pinned build: tell the person. |
| `setuptools >= 77.0.0 requires packaging >= 24.2` / `cannot import packaging.licenses` | A `PYTHONPATH` from ROS/conda leaked in. Run `unset PYTHONPATH PYTHONHOME` and re-run. With a mirror, the mirror must have packaging ≥ 24.2. |
| `git-lfs is missing` | Step 2. |
| Git LFS download fails (`Smudge error`, `batch response`, `Sample BVHs are Git LFS pointers`) | Retry `git -C soma-retargeter lfs pull`. If LFS stays blocked, re-run the clone with `GIT_LFS_SKIP_SMUDGE=1` and tell the person LFS access to github.com is needed (the G1 robot model lives in LFS). |
| `soma-retargeter/ is empty` / submodule errors | `git submodule update --init --recursive`, then re-run setup. |
| `CUDA available: False` / `CUDA devices: none` | Check `nvidia-smi`. If the driver is < 580 and someone forced `SUPERMIMIC_CUDA=cu13`, re-run without it. If `nvidia-smi` itself fails, the driver is broken: tell the person (do not reinstall drivers). |
| `wheels/ is incomplete` | `git pull` (the `.part` files may be missing), then re-run. |
| uv cannot download Python 3.12/3.13 | `UV_PYTHON_INSTALL_MIRROR=<mirror>` (**ASK**) or have python3.12 and python3.13 installed system-wide. |
| `OSError: [Errno 98] Address already in use` | Another GUI is on 7870: `curl -s http://127.0.0.1:7870/api/state` — if it is this app, reuse it; otherwise start with `--port 7871`. |
| Page opens but **환경** shows red items | Use the Step 4 check to see which; re-run `bash scripts/setup.sh`. |
| Play: `does not fit the installed SuperMimic version` | The run was trained before the SuperMimic update to 278681e (actor input changed). Tell the person to train a new run; only if they need the old one, `git -C supermimic checkout 5fb9229` for viewing, then `git submodule update`. |
| Kimodo: `Hugging Face refused the download (401/403)` | Token wrong or Llama 3 license not approved yet (Step 5). |
| Kimodo: download timeout | huggingface.co blocked: **ASK** for a company mirror and restart the GUI with `HF_ENDPOINT=<mirror>`; otherwise use tabs 1–3 with BVH / HOLD data. |
| Preview render fails with `eglQueryString` / EGL errors | Preview videos render on the GPU through EGL, which comes with the NVIDIA driver. On a machine without an NVIDIA GPU, skip previews (retargeting itself works on CPU). With a GPU, check that `libEGL_nvidia.so*` exists (`ldconfig -p \| grep EGL_nvidia`); if not, the driver install is incomplete: tell the person. |
| `CUDA out of memory` during training | In tab **2 학습** lower 병렬 환경 수 to 2048 or 1024; turn on "텍스트 인코더를 CPU에서 실행" for Kimodo. |
| `linesearch iterations limit reached` during training | A warning, not an error. Training continues. |

More detail for each case: `docs/MANUAL.md` section 14 (문제 해결).
