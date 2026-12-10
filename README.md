# SuperMimic Trainer GUI

텍스트로 사람 동작을 만들고(**Kimodo**), SOMA 사람 모션을 로봇에 리타게팅하고, 그 데이터로 **SuperMimic**을 학습한 뒤, 시뮬레이션에서 정책이 동작을 따라 하는 모습을 보는 GUI입니다.
디자인은 [subtask_labeling_gui](https://github.com/Seungtae451/subtask_labeling_gui)와 같은 스타일(로컬 브라우저 앱, 다크 테마, 3단 레이아웃)입니다.

현재 로봇: **Unitree G1 (29 DoF)**. 로봇 설정은 분리되어 있어 RB-Y1 등은 나중에 추가합니다 (아래 "로봇 추가").

| 0 동작 생성 (Kimodo) | 1 리타게팅 | 2 학습 |
|---|---|---|
| ![generate](docs/screen_generate.png) | ![retarget](docs/screen_retarget.png) | ![train](docs/screen_train.png) |

## 폴더 구조

```
Supermimic_GUI/
├── supermimic_gui/          # GUI (표준 라이브러리만 사용) + 도구 스크립트
│   ├── supermimic_gui.py    #   서버 (127.0.0.1:7870)
│   ├── page.html            #   화면
│   └── tools/
│       ├── soma_csv_to_npz.py   # SOMA CSV -> SuperMimic 모션 npz (W&B 업로드 없음)
│       ├── motion_preview.py    # 리타게팅된 모션을 mp4로 렌더
│       ├── kimodo_gen.py        # 텍스트 -> SOMA BVH (NVIDIA Kimodo) 후 Data/human_soma_data/kimodo/ 로 복사
│       ├── hold_g1_to_npz.py    # HOLD 데이터셋의 G1 궤적(.h5) -> SuperMimic 모션 npz
│       ├── sm_train.py          # 공식 SuperMimic 학습을 로컬(오프라인 W&B)로 실행
│       └── sm_play.py           # 학습된 정책을 W&B 없이 시뮬레이션 재생 (Viser 뷰어)
├── supermimic/              # [submodule] HybridRobotics/supermimic  (공식 SuperMimic 코드)
├── mjlab_research/          # [submodule] HybridRobotics/mjlab_research (supermimic이 요구하는 형제 폴더)
├── soma-retargeter/         # [submodule] NVIDIA/soma-retargeter v0.2.1 (SOMA 리타게팅 알고리즘)
├── kimodo/                  # [submodule] nv-tlabs/kimodo (텍스트 -> 동작 생성)
├── Data/
│   ├── human_soma_data/     # 입력: SOMA BVH (kimodo/ = 생성한 동작 + 생성 기록 .json)
│   ├── robot_data/          # 출력: <robot>/csv, <robot>/npz
│   └── hold/                # (선택) HOLD 데이터셋 clone 위치 (git 제외, 아래 참고)
├── urdf/                    # 로봇 모델 (setup.sh가 G1 모델을 복사)
├── wheels/                  # warp-lang 휠 (분할 저장, setup.sh가 합침) + Kimodo 후처리 모듈 휠
├── runs/                    # 학습 결과, 체크포인트, 미리보기 영상 (git 제외)
└── scripts/setup.sh, run_gui.sh
```

## 설치 (RTX 4090 PC, Linux)

필요: NVIDIA 드라이버 525 이상 (580 미만이면 자동으로 CUDA 12 빌드 사용, 아래 참고), `git`, `git-lfs`, 인터넷 (설치할 때만). CUDA Toolkit은 따로 필요 없습니다.

```bash
sudo apt-get install -y git git-lfs
git clone --recursive https://github.com/Seungtae451/Supermimic_GUI.git
cd Supermimic_GUI
bash scripts/setup.sh
```

`setup.sh`가 하는 일: uv 설치 → 서브모듈 받기 → SOMA 에셋 `git lfs pull` → 두 개의 uv 환경 생성
(`soma-retargeter/.venv` Python 3.12, `supermimic/.venv` Python 3.13 + PyTorch + MuJoCo-Warp) →
Kimodo 환경 (`kimodo/.venv` Python 3.12 + PyTorch, `SKIP_KIMODO=1`로 생략 가능) → 동작 확인.
이미 설치한 PC는 `git pull && git submodule update --init && bash scripts/setup.sh` 로 Kimodo만 추가됩니다.

### 설치 문제 해결 (회사/연구실 네트워크)
- **warp-lang (NVIDIA 서버) 다운로드 실패**: 저장소의 `wheels/`에 들어 있습니다 (142 MB라 GitHub 제한 때문에 두 조각으로 나눠 둠).
  `setup.sh`가 합치고 SHA256을 lockfile과 같은 값인지 확인한 뒤 이 파일로 설치하므로, NVIDIA 서버에 접속하지 않습니다.
  나머지 패키지는 각 upstream `uv.lock`과 같은 버전으로 PyPI에서 받습니다.
- **드라이버가 580 미만 (예: 550, CUDA 12.4)**: 기본 PyTorch 2.15와 warp-lang이 CUDA 13 빌드라 GPU를 못 찾습니다.
  `setup.sh`가 이를 감지해 자동으로 CUDA 12 빌드를 씁니다 (`SUPERMIMIC_CUDA=cu12`): PyPI의 torch 2.10.0 (CUDA 12.8) +
  `wheels/`의 warp-lang 1.19.0+cu12. **CUDA 런타임은 pip 패키지로 `.venv` 안에만 설치**되고 시스템 CUDA와 드라이버는 건드리지 않습니다.
  mjlab은 torch 2.14 이상을 요구하지만 2.10으로 덮어쓰며, G1 학습·재생이 끝까지 도는 것을 확인했습니다 (CPU 시험).
  드라이버를 580 이상으로 올리면 `SUPERMIMIC_CUDA=cu13 bash scripts/setup.sh`로 기본 빌드로 돌아갑니다.
- **사내 PyPI 미러만 쓸 수 있는 경우**: `PYPI_MIRROR=https://<미러주소>/.../simple bash scripts/setup.sh`
- **`invalid peer certificate`**: 스크립트는 OS 인증서 저장소를 사용합니다 (`UV_SYSTEM_CERTS=true`). 사내 루트 인증서가 시스템에 없으면
  `sudo cp <사내CA>.crt /usr/local/share/ca-certificates/ && sudo update-ca-certificates` 또는
  `SSL_CERT_FILE=/path/to/ca-bundle.pem bash scripts/setup.sh`. 시스템 시계(`date`)가 틀려도 같은 에러가 납니다.
- **`setuptools >= 77.0.0 requires packaging >= 24.2` / `cannot import packaging.licenses`** (soma-retargeter 빌드 실패):
  다른 Python 패키지가 빌드 환경에 섞인 경우입니다. 대개 ROS·conda가 설정한 `PYTHONPATH` 때문입니다. `setup.sh`가 `PYTHONPATH`를 무시하고
  빌드 도구 버전을 `scripts/build-constraints.txt`(packaging ≥ 24.2, setuptools ≥ 77)로 고정합니다. 사내 미러를 쓰면 미러에 packaging 24.2 이상이 있어야 합니다.
- **`No solution found ... there is no version of <패키지>==<버전>`** (사내 미러가 PyPI보다 늦거나 일부 버전이 없음):
  setup.sh가 설치 전에 고정 버전 전체를 지금 쓰는 인덱스에서 확인하고, 없는 것만 그보다 오래된 버전 중 가장 최신으로 바꿔 설치합니다
  (`scripts/relax_pins.py`, 바꾼 목록을 출력). torch(CUDA 12 모드의 2.10.0)는 바꾸지 않으므로 그게 없으면 그 이름을 알려 줍니다.
- **`No solution found ... no version of tqdm==4.67.3`** (사내 미러에 그 버전이 없음): soma-retargeter가 tqdm을 정확히 4.67.3으로 고정합니다.
  이 휠은 `wheels/extra/`에 들어 있고 setup.sh가 `--find-links`로 함께 제공합니다 (PyPI 원본과 같은 SHA256). 다른 패키지가 같은 식으로 없다고 나오면
  setup.sh 앞부분에 출력되는 uv 설정(`UV_*`, `uv.toml`)과 에러 전문을 알려 주세요. 작은 순수 Python 휠은 같은 폴더에 추가하면 됩니다.
- **`Program ffmpeg not found`** (미리보기 렌더): 시스템 ffmpeg 없이 동작하도록 setup.sh가 `imageio-ffmpeg`(정적 ffmpeg 포함, `wheels/extra/`)를
  `supermimic/.venv`에 설치하고, 미리보기 스크립트가 시스템 ffmpeg가 없으면 그것을 씁니다. 긴 클립은 앞 60초만 렌더합니다.
- **Python 다운로드가 막힌 경우** (uv는 GitHub에서 Python 3.12/3.13을 받음): `UV_PYTHON_INSTALL_MIRROR=<미러>`를 주거나 python3.12, python3.13을 직접 설치하세요.

## 실행

```bash
bash scripts/run_gui.sh            # 브라우저에서 http://127.0.0.1:7870/ 이 열립니다
bash scripts/run_gui.sh --gpu 0    # GPU 지정
```

원격 PC라면 `ssh -L 7870:127.0.0.1:7870 -L 8090:127.0.0.1:8090 <pc>` 후 내 브라우저에서 열면 됩니다 (8090은 시뮬레이션 뷰어).

### 0 동작 생성 (Kimodo, 텍스트 → SOMA BVH)
NVIDIA [Kimodo](https://github.com/nv-tlabs/kimodo)로 영어 문장에서 사람 동작을 만들고, SOMA Retargeter가 그대로 읽는 BVH로 저장합니다.

**처음 한 번만 (Hugging Face 토큰)**: Kimodo의 텍스트 인코더가 승인제 모델 `meta-llama/Meta-Llama-3-8B-Instruct`를 씁니다.
1. Hugging Face 계정으로 [Meta-Llama-3-8B-Instruct](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct) 페이지에서 라이선스에 동의하고 승인을 기다립니다.
2. [토큰 만들기](https://huggingface.co/settings/tokens/new?tokenType=read) (Read 권한).
3. GUI의 **0 동작 생성** 탭 오른쪽 "Hugging Face 토큰" 칸에 붙여 넣고 저장 (또는 `kimodo/.venv/bin/hf auth login`).
첫 생성 때 텍스트 인코더(약 16 GB)와 Kimodo 모델을 `~/.cache/huggingface`에 내려받습니다. 회사망에서 Hugging Face가 막혀 있으면
사내 미러가 있을 경우 `HF_ENDPOINT=https://<미러> bash scripts/run_gui.sh`, 사내 인증서는 `SSL_CERT_FILE=...`도 같이 주세요.

**사용**: 동작 설명(영어, "A person ..." 한 문장에 한 동작, 마침표로 이어 붙이기), 길이(초), 샘플 수를 넣고 **동작 생성**.
결과는 `Data/human_soma_data/kimodo/<이름>[_00].bvh`와 생성 기록 `.json`(프롬프트, 모델, seed)으로 저장되고,
"생성 후 바로 리타게팅"이 켜져 있으면 G1 리타게팅과 미리보기 렌더까지 이어서 합니다.
- VRAM: 텍스트 인코더까지 GPU에 올리면 약 17 GB. 학습과 동시에 돌릴 때는 "텍스트 인코더를 CPU에서 실행"을 켜세요 (3 GB 이하).
- 모델: `SOMA-RP v1.2` (Bones Rigplay 700시간, 권장) / `SOMA-SEED v1.1` (BONES-SEED 288시간).
- 라이선스: Kimodo 모델은 NVIDIA Open Model License (상업적 사용 가능, NVIDIA는 생성 결과물의 소유권을 주장하지 않음).
  Llama 3 텍스트 인코더는 Meta Llama 3 Community License를 따릅니다.
- 확인한 것: Kimodo 형식 BVH(SOMA 77관절, 30 fps)가 SOMA Retargeter → npz → 미리보기까지 통과하고, 같은 모션의 원본 BVH 결과와 관절 각도 평균 차이 2–5°.
  실제 생성(모델 다운로드)은 이 저장소를 만든 환경에서 Hugging Face 접속이 막혀 있어 4090에서 처음 확인하게 됩니다.

### 1 리타게팅 (SOMA → G1)
1. `Data/human_soma_data/`에 SOMA 스켈레톤 BVH를 넣거나 **예제 가져오기**를 누릅니다.
2. 모션을 체크하고 **선택한 모션 리타게팅**.
   - SOMA Retargeter 배치 모드로 `Data/robot_data/unitree_g1/csv/`를 만들고,
   - 바로 `npz`(50 fps, 루트/관절 속도 포함, mjlab 형식)로 변환합니다. BVH의 `Frame Time`으로 fps를 읽습니다.
3. 초록 점 = 학습 준비 완료. **미리보기 렌더**로 G1에 입힌 동작을 영상으로 확인하고, 아래 그래프로 관절 궤적과 루트 높이를 봅니다.
4. **SOMA 뷰어 열기**는 SOMA의 인터랙티브 OpenGL 창을 띄웁니다 (모니터가 연결된 경우).

### 2 학습 (SuperMimic)
1. 학습에 쓸 모션을 고릅니다 (선택이 없으면 전체).
2. Task: `SuperMimic-GenCoord-G1` (기본) 또는 `SuperMimic-MaxCoord-G1`.
3. **학습 시작** → 공식 `supermimic/src/supermimic/scripts/train.py`를 그대로 실행합니다.
   - 결과: `runs/<이름>/` (`world_model.pt`, `actor.pt`, `critic.pt`, ONNX, `metrics.jsonl`, `stdout.log`),
     스냅샷 `runs/<이름>/checkpoints/iter_N/`.
   - W&B는 오프라인 모드라 계정이 필요 없습니다 (`runs/<이름>/wandb/`에 기록, 원하면 `wandb sync`).
   - 학습 곡선(보상, 손실 등)이 실시간으로 그려집니다.
4. 기본값 4096 환경. 24 GB에서 메모리가 부족하면 2048로 줄이세요. 추가 인자 칸에 `--runner.replay-ratio 16` 같은 SuperMimic 옵션을 넣을 수 있습니다.

### 3 시뮬레이션
1. 체크포인트가 있는 run을 고르고 **시뮬레이션 시작**.
2. MuJoCo-Warp 물리에서 정책을 돌리고 Viser 3D 뷰어를 화면 가운데에 띄웁니다 (첫 실행은 Warp 컴파일로 1~2분).
   왼쪽 패널에서 모션 클립 변경, 재생/일시정지가 됩니다. 데스크톱이면 "MuJoCo 창" 뷰어도 선택할 수 있습니다.

## 명령줄로 직접 실행

```bash
# 리타게팅 (SOMA 배치 설정 JSON은 soma-retargeter/documentation/batch-retargeting.md 참고)
(cd soma-retargeter && uv run python app/bvh_to_csv_converter.py --config <config.json>)
# CSV -> npz
uv run --project supermimic python supermimic_gui/tools/soma_csv_to_npz.py \
  --csv-dir Data/robot_data/unitree_g1/csv --out-dir Data/robot_data/unitree_g1/npz --bvh-dir Data/human_soma_data
# 학습
(cd supermimic && uv run python ../supermimic_gui/tools/sm_train.py --run-dir ../runs/g1_test -- \
  SuperMimic-GenCoord-G1 --motion-file "../Data/robot_data/unitree_g1/npz/*.npz" --num-envs 4096)
# 재생
(cd supermimic && uv run python ../supermimic_gui/tools/sm_play.py --run-dir ../runs/g1_test --port 8090)
```

## 외부 데이터셋: HOLD (CC BY 4.0, 상업적 사용 가능)
[HOLD](https://github.com/rai-opensource/hold) (RAI Institute + Boston Dynamics): Vicon 모캡 552개 궤적, 약 9.6시간, 120 Hz.
보행(걷기/조깅/스프린트/옆걸음) + 상자 들기·옮기기·밀기·오르기, 의자 앉기. G1으로 리타게팅된 궤적(HDF5)도 들어 있습니다.

| 폴더 | 내용 | 크기 |
|---|---|---|
| `data/bvh/100_percent_scale` | 원본 크기 BVH (원본 + 좌우 반전) | 3.3 GB |
| `data/bvh/80_percent_scale` | G1 체형에 맞춰 80%로 줄인 BVH (시간도 1/√0.8 배) | 3.3 GB |
| `data/g1/locomotion`, `data/g1/teleop` | G1 29DoF로 리타게팅된 궤적 (.h5) | 1.3 GB |
| `docs/preview` | 미리보기 gif/mp4 | 1.4 GB |

필요한 것만 받는 방법 (권장, 약 4.6 GB: 원본 BVH + G1 궤적):
```bash
cd ~/Supermimic_GUI            # 이 저장소 폴더
git lfs install
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/rai-opensource/hold.git Data/hold
cd Data/hold
git lfs pull --include="data/bvh/100_percent_scale/**,data/g1/**"
```
- 80% 스케일 BVH도 필요하면: `git lfs pull --include="data/bvh/80_percent_scale/**"`
- 전부 받기 (약 9.4 GB): `git lfs pull`
- 업데이트: `git -C Data/hold pull && git -C Data/hold lfs pull --include="data/bvh/100_percent_scale/**,data/g1/**"`
- 받은 것 확인: `git -C Data/hold lfs ls-files | head` (`*` 표시 = 내려받음, `-` = 포인터만)

주의:
**GUI에서 쓰기**: **1 리타게팅** 탭 오른쪽 "HOLD 데이터 (G1 궤적)"에서 폴더(locomotion / teleop)와 좌우 반전 포함 여부를 고르고
**HOLD → 학습 데이터로 가져오기**. HOLD에 들어 있는 G1 리타게팅 결과(.h5)를 SOMA 리타게팅 없이 바로
`Data/robot_data/unitree_g1/npz/hold/...`(50 fps, mjlab 형식)로 변환하므로 **2 학습** 목록에 `hold/...`로 나타납니다.
명령줄: `supermimic/.venv/bin/python supermimic_gui/tools/hold_g1_to_npz.py --src Data/hold/data/g1 --out-dir Data/robot_data/unitree_g1/npz/hold`
- 속도: 루트 각속도는 mjlab 규약(world frame)으로 다시 계산합니다 (HOLD 파일의 `ang_vel_w`는 실제로는 body frame 값이라 쓰지 않음).
- HOLD BVH는 **SOMA 스켈레톤이 아닙니다** (Vicon 스켈레톤 + 추정 발 bone + 상자 prop bone). 그래서 `Data/human_soma_data/`가 아니라 `Data/hold/`에 두고,
  BVH 자체를 SOMA로 리타게팅하려면 HOLD 스켈레톤용 SOMA 설정이 따로 필요합니다 (나중 작업). 지금은 위의 G1 궤적 경로를 쓰세요.
- CC BY 4.0이라 상업적 사용은 가능하지만 **출처 표기가 필수**입니다 (예: "HOLD: Humanoid Omniskill Loco-manipulation Dataset, RAI Institute and Boston Dynamics, 2026, CC BY 4.0").
- `Data/hold/`는 `.gitignore`에 들어 있어 이 저장소에 커밋되지 않습니다.

## 로봇 추가 (예: RB-Y1)

로봇 하나 = 아래 4가지. `supermimic_gui/supermimic_gui.py`의 `ROBOTS`에 항목을 추가하면 GUI에 나타납니다.
1. **SOMA 타깃**: `soma-retargeter/app/tools/robot_config_generator.py`(Robot Configurator)로 URDF를 등록하고 매핑/스케일을 저장
   (`soma-retargeter/documentation/robot-configurator.md`).
2. **mjlab 로봇 + SuperMimic task**: G1의 `unitree_g1_flat_tracking_env_cfg`와 `supermimic/tasks/env_cfgs.py`를 참고해 환경을 만들고 task로 등록.
3. **MJCF** 경로 (미리보기/시뮬레이션), 4. **관절 순서**.

RB-Y1은 다리 대신 바퀴 베이스라서 SOMA의 다리/발 매핑과 SuperMimic의 floating-base 보행 추적을 그대로 쓸 수 없습니다.
상체(토르소 6 + 팔 14 + 머리 2) 추적 위주의 설정이 필요하며, 다음 단계에서 추가할 예정입니다.

## 참고 / 출처
- SuperMimic: Q. Liao et al., *SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model*, arXiv:2610.28480 — 코드 [HybridRobotics/supermimic](https://github.com/HybridRobotics/supermimic) (Apache-2.0), [mjlab](https://github.com/mujocolab/mjlab)
- SOMA Retargeter: [NVIDIA/soma-retargeter](https://github.com/NVIDIA/soma-retargeter) (Apache-2.0, 예제 모션은 별도 라이선스: NVIDIA Sample Data Evaluation License, 평가 전용)
- Kimodo: [nv-tlabs/kimodo](https://github.com/nv-tlabs/kimodo) (코드 Apache-2.0, 모델 NVIDIA Open Model License). `wheels/motion_correction-*.whl`은 Kimodo의
  MotionCorrection(Apache-2.0)을 수정 없이 zig 툴체인으로 glibc 2.28 대상 빌드한 것입니다 (clang 호환용 `FORCE_INLINE`/`<cstdlib>` 정의만 컴파일 옵션으로 추가).
- HOLD: [rai-opensource/hold](https://github.com/rai-opensource/hold) (CC BY 4.0)
- 외부 코드는 수정하지 않고 서브모듈로 고정 커밋을 사용합니다.
