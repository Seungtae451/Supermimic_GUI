# SuperMimic Trainer GUI

SOMA 사람 모션을 로봇에 리타게팅하고, 그 데이터로 **SuperMimic**을 학습한 뒤, 시뮬레이션에서 정책이 동작을 따라 하는 모습을 보는 GUI입니다.
디자인은 [subtask_labeling_gui](https://github.com/Seungtae451/subtask_labeling_gui)와 같은 스타일(로컬 브라우저 앱, 다크 테마, 3단 레이아웃)입니다.

현재 로봇: **Unitree G1 (29 DoF)**. 로봇 설정은 분리되어 있어 RB-Y1 등은 나중에 추가합니다 (아래 "로봇 추가").

| 1 리타게팅 | 2 학습 |
|---|---|
| ![retarget](docs/screen_retarget.png) | ![train](docs/screen_train.png) |

## 폴더 구조

```
Supermimic_GUI/
├── supermimic_gui/          # GUI (표준 라이브러리만 사용) + 도구 스크립트
│   ├── supermimic_gui.py    #   서버 (127.0.0.1:7870)
│   ├── page.html            #   화면
│   └── tools/
│       ├── soma_csv_to_npz.py   # SOMA CSV -> SuperMimic 모션 npz (W&B 업로드 없음)
│       ├── motion_preview.py    # 리타게팅된 모션을 mp4로 렌더
│       ├── sm_train.py          # 공식 SuperMimic 학습을 로컬(오프라인 W&B)로 실행
│       └── sm_play.py           # 학습된 정책을 W&B 없이 시뮬레이션 재생 (Viser 뷰어)
├── supermimic/              # [submodule] HybridRobotics/supermimic  (공식 SuperMimic 코드)
├── mjlab_research/          # [submodule] HybridRobotics/mjlab_research (supermimic이 요구하는 형제 폴더)
├── soma-retargeter/         # [submodule] NVIDIA/soma-retargeter v0.2.1 (SOMA 리타게팅 알고리즘)
├── Data/
│   ├── human_soma_data/     # 입력: SOMA BVH
│   └── robot_data/          # 출력: <robot>/csv, <robot>/npz
├── urdf/                    # 로봇 모델 (setup.sh가 G1 모델을 복사)
├── wheels/                  # NVIDIA 서버에서만 받던 warp-lang 휠 (분할 저장, setup.sh가 합침)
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
(`soma-retargeter/.venv` Python 3.12, `supermimic/.venv` Python 3.13 + PyTorch + MuJoCo-Warp) → 동작 확인.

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
- **Python 다운로드가 막힌 경우** (uv는 GitHub에서 Python 3.12/3.13을 받음): `UV_PYTHON_INSTALL_MIRROR=<미러>`를 주거나 python3.12, python3.13을 직접 설치하세요.

## 실행

```bash
bash scripts/run_gui.sh            # 브라우저에서 http://127.0.0.1:7870/ 이 열립니다
bash scripts/run_gui.sh --gpu 0    # GPU 지정
```

원격 PC라면 `ssh -L 7870:127.0.0.1:7870 -L 8090:127.0.0.1:8090 <pc>` 후 내 브라우저에서 열면 됩니다 (8090은 시뮬레이션 뷰어).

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
- SOMA Retargeter: [NVIDIA/soma-retargeter](https://github.com/NVIDIA/soma-retargeter) (Apache-2.0, 예제 모션은 별도 라이선스)
- 외부 코드는 수정하지 않고 서브모듈로 고정 커밋을 사용합니다.
