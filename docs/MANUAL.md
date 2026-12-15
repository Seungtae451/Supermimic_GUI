# SuperMimic Trainer 사용자 매뉴얼

영어 문장으로 사람 동작을 만들고(**Kimodo**), 사람 모션(SOMA BVH)을 로봇에 옮긴 뒤(**SOMA Retargeter**), 그 모션을 따라 하는 정책을 학습하고(**SuperMimic**),
시뮬레이션에서 결과를 확인하는 로컬 GUI 입니다. 현재 지원 로봇은 **Unitree G1 (29 DoF)** 입니다.

> 이 문서는 `main` 브랜치의 현재 버전을 기준으로 합니다. 화면의 버튼은 한국어이므로 본문에서 화면에 보이는 이름을 그대로 **굵게** 표기합니다.
> 학습 로그처럼 외부 프로그램이 출력하는 메시지는 영어입니다.

---

## 목차

1. [한눈에 보기](#1-한눈에-보기)
2. [설치](#2-설치)
3. [실행](#3-실행)
4. [화면 구성](#4-화면-구성)
5. [0 동작 생성 (Kimodo)](#5-0-동작-생성-kimodo)
6. [1 리타게팅 (SOMA → G1)](#6-1-리타게팅-soma--g1)
7. [HOLD 데이터셋 가져오기](#7-hold-데이터셋-가져오기)
8. [2 학습 (SuperMimic)](#8-2-학습-supermimic)
9. [3 시뮬레이션](#9-3-시뮬레이션)
10. [파일과 폴더](#10-파일과-폴더)
11. [데이터 라이선스 (회사에서 쓸 때)](#11-데이터-라이선스-회사에서-쓸-때)
12. [권장 작업 흐름](#12-권장-작업-흐름)
13. [명령줄로 직접 실행](#13-명령줄로-직접-실행)
14. [문제 해결](#14-문제-해결)
15. [자주 묻는 질문](#15-자주-묻는-질문)

---

## 1. 한눈에 보기

| 항목 | 내용 |
|---|---|
| 형태 | 표준 라이브러리만 쓰는 Python 서버 (`supermimic_gui/supermimic_gui.py`) + 브라우저 화면 |
| 주소 | `http://127.0.0.1:7870/` (기본 포트 7870), 시뮬레이션 뷰어는 `8090` |
| 로봇 | Unitree G1 29 DoF (RB-Y1 은 추가 예정) |
| 탭 | **0 동작 생성** → **1 리타게팅** → **2 학습** → **3 시뮬레이션** |
| 입력 | 영어 동작 설명 (Kimodo), SOMA 스켈레톤 BVH, HOLD 데이터셋의 G1 궤적 |
| 결과 | 로봇 모션 `Data/robot_data/unitree_g1/npz/`, 학습 결과 `runs/<이름>/` |
| GPU | NVIDIA GPU 1장 (RTX 4090 24 GB / RTX 6000 기준). 드라이버 525 이상 |
| 환경 | `setup.sh` 가 uv 가상환경 4개를 만듭니다. CUDA 런타임도 가상환경 안에만 설치하며, 시스템 CUDA·드라이버는 건드리지 않습니다 |
| 네트워크 | 설치할 때와 Kimodo 모델을 처음 받을 때만 필요. 서버는 127.0.0.1 에서만 열리고, W&B 는 오프라인 모드 |

기억할 것 세 가지:

1. **순서대로 진행합니다.** 학습은 리타게팅이 끝난 모션(초록 점)만 쓸 수 있고, 시뮬레이션은 체크포인트가 있는 run 만 열 수 있습니다.
2. **작업(job)은 종류별로 하나씩** 돌아갑니다. 생성·리타게팅·학습·시뮬레이션은 동시에 돌릴 수 있지만, 같은 종류를 두 개 돌릴 수는 없습니다.
3. **데이터 라이선스를 확인하세요.** 회사에서 쓸 수 있는 데이터와 평가용 데이터가 섞여 있습니다 (11장).

---

## 2. 설치

### 2.1 요구 사항

- Linux (Ubuntu 22.04 / 24.04 에서 확인)
- NVIDIA 드라이버 **525 이상**. 580 미만(예: 550, CUDA 12.4)이면 CUDA 12 빌드를 자동으로 씁니다 (2.4). **CUDA Toolkit 설치는 필요 없습니다.**
- `git`, `git-lfs`, `ffmpeg` (미리보기 영상 저장용)
- 디스크 여유 공간: 약 40 GB (가상환경 + Kimodo 모델 캐시 약 20 GB)
- 최신 Chrome 또는 Edge

```bash
sudo apt-get install -y git git-lfs ffmpeg
```

### 2.2 받기와 설치

```bash
git clone --recursive https://github.com/Seungtae451/Supermimic_GUI.git
cd Supermimic_GUI
bash scripts/setup.sh
```

`setup.sh` 가 하는 일:

1. `uv` 설치 (`~/.local/bin`)
2. 서브모듈 받기 (`supermimic`, `mjlab_research`, `soma-retargeter`, `kimodo`) 와 SOMA 에셋 `git lfs pull`
3. 가상환경 만들기

   | 환경 | 용도 | Python |
   |---|---|---|
   | `soma-retargeter/.venv` | 리타게팅 | 3.12 |
   | `supermimic/.venv` | 학습, 시뮬레이션, 미리보기, HOLD 변환 | 3.13 |
   | `kimodo/.venv` | 동작 생성 | 3.12 |

4. 각 환경에서 import 와 GPU 인식을 확인

끝에 `CUDA devices: [cuda:0]` 같은 GPU 확인 줄과 `selftest ok`, `Done. Start the GUI with: bash scripts/run_gui.sh` 가 나오면 성공입니다. 실패하면 마지막 수십 줄을 그대로 공유해 주세요.

### 2.3 업데이트

```bash
git pull
git submodule update --init --recursive
bash scripts/setup.sh        # 이미 있는 환경은 빠르게 넘어갑니다
```

**2026-12-15 업데이트 주의**: 공식 SuperMimic 을 최신(`278681e`, 2026-12-09)으로 올렸습니다. 정책(actor)이 직전 동작(last action)도 입력으로 받도록 바뀌어,
**이전 버전(`5fb9229`)으로 학습한 run 의 체크포인트는 새 버전에서 열리지 않습니다.** 새로 학습하는 것을 권장합니다.
이전 run 을 꼭 봐야 하면 `git -C supermimic checkout 5fb9229` 후 시뮬레이션을 열고, 끝나면 `git submodule update` 로 돌아옵니다.

### 2.4 회사 네트워크에서 설치할 때

| 상황 | 방법 |
|---|---|
| 사내 PyPI 미러만 쓸 수 있음 | `PYPI_MIRROR=https://<미러주소>/.../simple bash scripts/setup.sh` |
| `invalid peer certificate` | 사내 루트 인증서를 시스템에 등록: `sudo cp <사내CA>.crt /usr/local/share/ca-certificates/ && sudo update-ca-certificates`. 또는 `SSL_CERT_FILE=/path/ca-bundle.pem bash scripts/setup.sh`. 시스템 시계(`date`)가 틀려도 같은 에러가 납니다 |
| NVIDIA 서버(pypi.nvidia.com) 차단 | 신경 쓸 필요 없습니다. warp-lang 휠이 저장소 `wheels/` 에 들어 있고 SHA256 을 확인한 뒤 씁니다 |
| 미러에 특정 버전이 없음 (`No solution found ... no version of X==Y`) | `setup.sh` 가 자동으로 그보다 오래된 버전 중 가장 최신으로 바꿔 설치하고, 바꾼 목록을 출력합니다 (`scripts/relax_pins.py`). torch 는 바꾸지 않습니다 |
| 미러에 tqdm 4.67.3 이 없음 | `wheels/extra/` 에 들어 있어 자동으로 씁니다 |
| `PYTHONPATH` 가 설정된 PC (ROS, conda 등) | `setup.sh` 와 `run_gui.sh` 가 `PYTHONPATH`/`PYTHONHOME` 을 무시합니다. 그래도 이상하면 `unset PYTHONPATH` 후 다시 실행. 꼭 유지해야 하면 `SUPERMIMIC_KEEP_PYTHONPATH=1` |
| uv 가 Python 을 못 받음 (GitHub 차단) | `UV_PYTHON_INSTALL_MIRROR=<미러>` 를 주거나 python3.12, python3.13 을 직접 설치 |
| Kimodo 가 필요 없음 | `SKIP_KIMODO=1 bash scripts/setup.sh` |

**CUDA 버전 (드라이버 580 미만)**

- `setup.sh` 가 드라이버 버전을 보고 자동으로 `SUPERMIMIC_CUDA=cu12` 를 고릅니다: torch 2.10.0 (CUDA 12.8 런타임) + warp-lang 1.19.0+cu12.
- CUDA 런타임은 pip 패키지로 **`.venv` 안에만** 들어갑니다. 시스템 CUDA 와 드라이버는 그대로입니다.
- 나중에 드라이버를 580 이상으로 올리면 `SUPERMIMIC_CUDA=cu13 bash scripts/setup.sh` 로 기본 빌드로 바꿉니다.

### 2.5 Kimodo 를 위한 Hugging Face 토큰 (처음 한 번)

Kimodo 의 텍스트 인코더는 승인제 모델 `meta-llama/Meta-Llama-3-8B-Instruct` 를 씁니다.

1. Hugging Face 계정으로 [Meta-Llama-3-8B-Instruct](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct) 페이지에서 라이선스에 동의하고 승인을 기다립니다 (보통 수 분~수 시간).
2. [토큰 만들기](https://huggingface.co/settings/tokens/new?tokenType=read) 에서 **Read** 토큰을 만듭니다.
3. GUI 의 **0 동작 생성** 탭 오른쪽 **Hugging Face 토큰** 칸에 붙여 넣고 **저장** (또는 `kimodo/.venv/bin/hf auth login`).

토큰은 `~/.cache/huggingface/token` 에 본인만 읽을 수 있게(0600) 저장됩니다.
첫 생성 때 텍스트 인코더(약 16 GB)와 Kimodo 모델을 `~/.cache/huggingface` 에 내려받습니다.
회사망에서 huggingface.co 가 막혀 있고 사내 미러가 있다면 `HF_ENDPOINT=https://<미러> bash scripts/run_gui.sh` 로 실행합니다.

### 2.6 설치 확인

```bash
python3 supermimic_gui/supermimic_gui.py --selftest
# selftest ok
```

GUI 를 연 뒤 상단 **GPU** 표시가 초록이고 **환경** 표시에 빨간 항목이 없으면 준비가 끝난 것입니다.

---

## 3. 실행

```bash
bash scripts/run_gui.sh
```

브라우저에서 `http://127.0.0.1:7870/` 이 자동으로 열립니다. 종료는 터미널에서 `Ctrl+C` 입니다.
GUI 를 끄면 돌고 있던 학습·시뮬레이션도 함께 멈추므로, 긴 학습 중에는 터미널을 닫지 마세요 (`tmux` 권장).

### 3.1 실행 옵션

| 옵션 | 설명 |
|---|---|
| `--gpu <번호>` | 모든 작업이 쓸 GPU (`CUDA_VISIBLE_DEVICES` 설정). 예: `--gpu 1` |
| `--port <번호>` | GUI 포트 (기본 7870) |
| `--no-browser` | 브라우저 자동 열기 끄기 |
| `--selftest` | 내부 검사만 하고 종료 |

예: `bash scripts/run_gui.sh --gpu 0 --port 7871 --no-browser`

### 3.2 GPU 서버에서 실행하고 내 PC 에서 보기

서버는 보안을 위해 `127.0.0.1` 에서만 열립니다. SSH 터널로 접속합니다. 8090 은 시뮬레이션 뷰어 포트입니다.

```bash
# GPU 서버에서
tmux new -s supermimic
bash scripts/run_gui.sh --no-browser

# 내 PC 에서
ssh -N -L 7870:127.0.0.1:7870 -L 8090:127.0.0.1:8090 <사용자>@<GPU서버>
# 그 다음 내 PC 브라우저로 http://127.0.0.1:7870/
```

---

## 4. 화면 구성

```
┌──────────────────────────────── 상단 바 ─────────────────────────────────┐
│ SuperMimic Trainer   [0 동작 생성][1 리타게팅][2 학습][3 시뮬레이션]  로봇▾ GPU 환경 │
├───────────────┬──────────────────────────────────┬───────────────────────┤
│ 목록           │ 결과 보기 (영상 / 그래프 / 3D 뷰어) │ 설정과 실행 버튼        │
│ (모션, run)    │                                  │                       │
│ ● 초록 = 준비됨 │ 로그  idle/running  [중지]        │ [실행]                 │
└───────────────┴──────────────────────────────────┴───────────────────────┘
```

- **상단 바**: 탭, 로봇 선택(현재 G1), **GPU** (초록 = 인식됨), **환경** (마우스를 올리면 각 가상환경·서브모듈·HF 토큰 상태).
- **왼쪽**: 그 탭에서 다루는 목록. 체크박스로 여러 개를 고릅니다.
- **가운데**: 결과 화면과 **로그**. 로그 옆의 `idle` / `running` / `done` / `failed` 가 작업 상태이고, **중지** 로 멈춥니다.
- **오른쪽**: 설정과 실행 버튼.
- 오류와 알림은 화면 아래 작은 알림창(토스트)으로 뜹니다. 빨간색은 오류입니다.

점 색깔의 뜻:

| 점 | 모션 목록 (탭 1, 2) | run 목록 (탭 2, 3) |
|---|---|---|
| 회색 | 아직 리타게팅 안 됨 | – |
| 노랑 | CSV 만 있음 (npz 변환 전) | 학습 중 |
| 초록 | npz 준비됨 = 학습에 쓸 수 있음 | 체크포인트 있음 |
| 파랑 | – | 시작했지만 아직 체크포인트 없음 |
| 빨강 | 파일을 읽지 못함 | – |

---

## 5. 0 동작 생성 (Kimodo)

NVIDIA Kimodo 가 영어 문장에서 사람 동작을 만들고, SOMA Retargeter 가 그대로 읽는 BVH (SOMA 77관절, 30 fps) 로 저장합니다.

### 5.1 사용법

1. 오른쪽 **새 동작 생성** 에서 입력합니다.

   | 칸 | 설명 | 기본값 |
   |---|---|---|
   | **이름** | 파일 이름 (영문/숫자/`_ . -`). 비우면 `kimodo_날짜` | 자동 |
   | **동작 설명 (영어)** | 아래 5.2 참고 | – |
   | **길이(초)** | 0.5 ~ 60초. 문장마다 다르게 주려면 공백으로 나눔 (예: `4 3`) | 5 |
   | **샘플** | 같은 설명으로 만들 버전 수 (1 ~ 16) | 2 |
   | **Seed** | 같은 결과를 다시 만들 때. 비우면 랜덤 | 랜덤 |
   | **Steps** | diffusion 단계 (10 ~ 1000). 높을수록 느리고 약간 매끄러움 | 100 |
   | **모델** | `SOMA-RP v1.2 (권장)` / `SOMA-SEED v1.1` | RP |
   | **생성 후 바로 리타게팅 (G1)** | 끝나면 1 리타게팅과 미리보기까지 자동 진행 | 켜짐 |
   | **텍스트 인코더를 CPU에서 실행** | VRAM 을 3 GB 이하로 줄임 (느려짐). 학습과 동시에 쓸 때 켜세요 | 꺼짐 |
   | **발 미끄러짐 후처리 끄기** | Kimodo 의 foot-skate 보정 생략 | 꺼짐 |

2. **동작 생성** 을 누릅니다. 로그에 진행 상황이 나옵니다. 첫 실행은 모델 다운로드 때문에 오래 걸립니다.
3. 끝나면 왼쪽 **생성한 모션 (Kimodo)** 목록에 나타나고, 클릭하면 프롬프트·모델·seed 가 보입니다.
4. 자동 리타게팅을 켰다면 **1 리타게팅** 탭으로 넘어가 미리보기 영상이 만들어집니다.

### 5.2 잘 되는 프롬프트

- 한 문장에 한 동작, 현재형, 주어는 `A person`.
- 마침표로 문장을 나누면 순서대로 이어 붙입니다.
- 화면 가운데의 예시 칩을 누르면 바로 채워집니다.

```
A person walks forward and waves with the right hand.
A person squats down, picks up a box from the floor, and stands up. A person turns left and walks away.
```

### 5.3 VRAM 과 속도

| 설정 | VRAM |
|---|---|
| 기본 (텍스트 인코더 GPU) | 약 17 GB |
| **텍스트 인코더를 CPU에서 실행** | 3 GB 이하 |

학습 중(4096 환경)에 생성하면 메모리가 부족할 수 있습니다. 이때는 CPU 옵션을 켜거나 학습을 잠시 멈추세요.

---

## 6. 1 리타게팅 (SOMA → G1)

SOMA Retargeter (NVIDIA) 로 사람 BVH 를 G1 관절 궤적(CSV)으로 바꾸고, 바로 SuperMimic 학습용 `npz` (50 fps, 루트/관절 속도 포함, mjlab 형식) 로 변환합니다.

### 6.1 입력 준비

- `Data/human_soma_data/` 아래에 **SOMA 스켈레톤** BVH 를 넣습니다 (하위 폴더 가능). Kimodo 결과는 `Data/human_soma_data/kimodo/` 에 자동으로 들어갑니다.
- **예제 가져오기** 는 soma-retargeter 에 들어 있는 예제 모션을 복사합니다. 이 예제는 **평가 전용 라이선스**입니다 (11장).
- SOMA 스켈레톤이 아닌 BVH (CMU, HOLD BVH, LAFAN1 등) 는 그대로 넣으면 실패합니다. 스켈레톤 변환이 먼저 필요합니다.

### 6.2 사용법

1. 왼쪽 **SOMA 사람 모션 (BVH)** 에서 체크합니다 (**전체 선택** / **선택 해제**).
2. 오른쪽 **리타게팅 설정** 을 확인합니다.

   | 칸 | 설명 | 기본값 |
   |---|---|---|
   | **Batch size** | 한 번에 같이 처리할 모션 수. GPU 메모리가 부족하면 줄임 | 10 |
   | **BVH fps (기본값)** | BVH 에 `Frame Time` 이 없을 때만 사용 | 120 |
   | **출력 fps** | SuperMimic 제어 주기 | 50 |
   | **끝나면 첫 3개 미리보기 영상 렌더** | 리타게팅 후 mp4 생성 | 켜짐 |

3. **선택한 모션 리타게팅** 을 누릅니다. 결과는 `Data/robot_data/unitree_g1/csv/` 와 `npz/` 에 같은 하위 경로로 저장됩니다.
4. 왼쪽 점이 초록이 되면 학습에 쓸 수 있습니다.

### 6.3 결과 확인

- 모션을 클릭하면 가운데에 정보와 **관절 궤적** 그래프 (관절 각도, 루트 높이) 가 나옵니다.
- **미리보기 렌더**: 선택한 모션을 G1 에 입혀 mp4 로 만듭니다 (`runs/previews/`). 시스템 `ffmpeg` 가 필요합니다.
- **CSV → npz 재변환**: CSV 는 그대로 두고 npz 만 다시 만듭니다 (fps 를 바꿨을 때).
- **SOMA 뷰어 열기 (GL 창)**: SOMA 의 인터랙티브 OpenGL 창. 모니터가 연결된 PC 에서만 열립니다.

확인할 점: 발이 바닥을 뚫거나 뜨지 않는지, 손이 몸을 통과하지 않는지, 루트 높이 그래프가 갑자기 튀지 않는지.
이상한 모션은 학습에서 빼는 것이 좋습니다 (학습이 느려지고 linesearch 경고가 늘어남).

---

## 7. HOLD 데이터셋 가져오기

[HOLD](https://github.com/rai-opensource/hold) (RAI Institute + Boston Dynamics, **CC BY 4.0, 상업적 사용 가능**) 는 약 9.6시간 모캡 데이터이며,
G1 으로 이미 리타게팅된 궤적(.h5)이 들어 있습니다. 이 궤적은 SOMA 리타게팅 없이 바로 학습 데이터로 가져옵니다.

### 7.1 내려받기 (터미널, 한 번)

```bash
cd ~/Supermimic_GUI
git lfs install
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/rai-opensource/hold.git Data/hold
cd Data/hold
git lfs pull --include="data/bvh/100_percent_scale/**,data/g1/**"     # 약 4.6 GB
```

| 폴더 | 내용 | 크기 |
|---|---|---|
| `data/g1/locomotion`, `data/g1/teleop` | G1 29DoF 궤적 (.h5) **← GUI 에서 쓰는 것** | 1.3 GB |
| `data/bvh/100_percent_scale` | 원본 크기 BVH (SOMA 스켈레톤 아님) | 3.3 GB |
| `data/bvh/80_percent_scale` | 80% 로 줄인 BVH | 3.3 GB |

- G1 궤적만 필요하면: `git lfs pull --include="data/g1/**"`
- 받은 것 확인: `git -C Data/hold lfs ls-files | head` (`*` = 받음, `-` = 포인터만)
- `Data/hold/` 는 `.gitignore` 에 들어 있어 이 저장소에 커밋되지 않습니다.

### 7.2 GUI 에서 가져오기

1. **1 리타게팅** 탭 오른쪽 **HOLD 데이터 (G1 궤적)** 상자에서 상태를 확인합니다.
2. 가져올 폴더(locomotion / teleop) 를 고르고, **좌우 반전(_mirrored) 포함** 여부를 정합니다.
3. **HOLD → 학습 데이터로 가져오기** 를 누릅니다.
4. 결과는 `Data/robot_data/unitree_g1/npz/hold/...` 이고, **2 학습** 목록에 `hold/...` 로 나타납니다.

출처 표기가 필수입니다. 예: "HOLD: Humanoid Omniskill Loco-manipulation Dataset, RAI Institute and Boston Dynamics, 2026, CC BY 4.0".

---

## 8. 2 학습 (SuperMimic)

공식 SuperMimic (HybridRobotics) 의 `train.py` 를 그대로 실행합니다. W&B 는 오프라인 모드라 계정이 필요 없습니다.

### 8.1 사용법

1. 왼쪽 **로봇 모션 (학습 데이터)** 에서 학습할 모션을 체크합니다. **아무것도 고르지 않으면 전체**를 씁니다.
2. 오른쪽 **새 학습** 을 채웁니다.

   | 칸 | 설명 | 기본값 |
   |---|---|---|
   | **Run 이름** | 결과 폴더 이름. 비우면 `g1_날짜`. 이미 있는 이름은 안 됨 | 자동 |
   | **Task** | `SuperMimic-GenCoord-G1` (기본) / `SuperMimic-MaxCoord-G1` | GenCoord |
   | **병렬 환경 수** | 동시에 시뮬레이션할 로봇 수. 24 GB 에서 부족하면 2048 | 4096 |
   | **최대 iteration** | 학습 길이 | 20000 |
   | **저장 간격** | 몇 iteration 마다 체크포인트를 저장할지 | 1000 |
   | **스냅샷 보관** | `checkpoints/iter_N/` 을 몇 개 남길지 (0 = 최신만) | 5 |
   | **추가 인자** | SuperMimic 옵션 그대로 전달. 예: `--runner.replay-ratio 16` | – |

3. **학습 시작**. 가운데에 **학습 곡선** (보상, 손실 등) 이 실시간으로 그려집니다. 위 드롭다운에서 지표를 바꿉니다.
4. **학습 중지** 로 멈춰도 마지막으로 저장된 체크포인트는 남습니다.

### 8.2 결과 폴더 `runs/<이름>/`

| 파일 | 내용 |
|---|---|
| `world_model.pt`, `actor.pt`, `critic.pt` | 최신 체크포인트 |
| `*.onnx` | 배포용 정책 |
| `checkpoints/iter_N/` | 저장 간격마다 남긴 스냅샷 |
| `metrics.jsonl` | 학습 곡선 데이터 |
| `stdout.log` | 전체 로그 |
| `run_config.json` | 사용한 설정과 모션 목록 |
| `wandb/` | 오프라인 W&B 기록 (원하면 `wandb sync`) |

### 8.3 학습이 잘 되고 있는지

- `Train/mean_reward` 와 episode length 가 꾸준히 오르면 정상입니다.
- 초반 수백 iteration 은 로봇이 계속 넘어지므로 보상이 낮고 들쭉날쭉합니다.
- 로그에 `Linesearch iterations limit reached` 가 많이 보여도 정상입니다 (14장).
- 보상이 오래 제자리이거나 `nan` 이 보이면 모션 데이터(6.3)를 먼저 확인하세요.

---

## 9. 3 시뮬레이션

학습된 정책을 MuJoCo-Warp 물리에서 돌리고, Viser 3D 뷰어로 보여 줍니다.

1. 왼쪽 **학습된 정책 (runs)** 에서 초록 점 run 을 고릅니다 (학습 중인 run 도 가능, 그 시점의 체크포인트).
2. 오른쪽 **재생 설정**:

   | 칸 | 설명 |
   |---|---|
   | **체크포인트** | 최신 또는 `iter_N` 스냅샷 |
   | **모션** | 학습에 쓴 모션 전체 또는 특정 모션 |
   | **뷰어** | **Viser (이 화면에 표시)** / **MuJoCo 창 (데스크톱)** (모니터가 있을 때만) |
   | **Viser 포트** | 기본 8090. 원격이면 SSH 터널에 같은 포트를 추가 |

3. **시뮬레이션 시작**. 첫 실행은 Warp 커널 컴파일로 1~2분 걸립니다.
4. 가운데 뷰어 왼쪽 패널에서 모션 클립을 바꾸고 재생/일시정지합니다. **새 탭에서 열기 ↗** 로 크게 볼 수 있습니다.
   - **파란 고스트** = 참조 모션, **실제 로봇** = 정책이 물리 시뮬레이션에서 움직인 결과.
5. **시뮬레이션 중지** 로 끝냅니다.

---

## 10. 파일과 폴더

```
Supermimic_GUI/
├── supermimic_gui/            GUI 서버, 화면, 도구 스크립트 (tools/)
├── supermimic/                [서브모듈] 공식 SuperMimic
├── mjlab_research/            [서브모듈] SuperMimic 이 쓰는 mjlab
├── soma-retargeter/           [서브모듈] NVIDIA SOMA Retargeter
├── kimodo/                    [서브모듈] NVIDIA Kimodo
├── Data/
│   ├── human_soma_data/       입력 BVH (kimodo/ = 생성한 동작 + .json 기록)
│   ├── robot_data/unitree_g1/ csv/, npz/ (npz/hold/ = HOLD 에서 가져온 것)
│   └── hold/                  (선택) HOLD 데이터셋
├── runs/                      학습 결과, previews/ = 미리보기 영상
├── wheels/                    막힌 서버 대신 쓰는 휠 파일
└── scripts/setup.sh, run_gui.sh
```

- `Data/` 와 `runs/` 의 결과물은 git 에 커밋되지 않습니다. 필요하면 따로 백업하세요.
- Kimodo 생성 기록 `.json` 에는 프롬프트, 모델, seed, 라이선스 메모가 들어 있어 같은 동작을 다시 만들 수 있습니다.

---

## 11. 데이터 라이선스 (회사에서 쓸 때)

2026-12 기준으로 확인한 내용입니다. 최종 판단은 회사 법무 기준을 따르세요.

| 데이터 | 라이선스 | 회사 사용 |
|---|---|---|
| **Kimodo 로 만든 동작** | NVIDIA Open Model License (NVIDIA 는 결과물 소유권을 주장하지 않음). 텍스트 인코더는 Meta Llama 3 Community License | 가능 |
| **HOLD** | CC BY 4.0 | 가능 (출처 표기 필수) |
| exptech/g1-moves, 100STYLE | CC BY 4.0 | 가능 (출처 표기, SOMA 가 아닌 스켈레톤은 변환 필요) |
| CMU mocap | 자유 사용 (데이터 재판매 금지) | 가능 |
| soma-retargeter **예제 모션** (예제 가져오기) | NVIDIA Sample Data Evaluation License | **평가 전용** |
| BONES-SEED | 학술 또는 매출 100만 달러 미만 스타트업 | 대부분 불가 |
| LAFAN1, Bandai Namco, AMASS | 비상업 | 불가 |

코드: SuperMimic, mjlab, SOMA Retargeter, Kimodo 코드 모두 Apache-2.0.

---

## 12. 권장 작업 흐름

1. **설치** (2장) 후 GUI 를 열어 **GPU**, **환경** 이 초록인지 확인합니다.
2. **데이터 모으기**: Kimodo 로 필요한 동작을 만들거나 (5장), HOLD G1 궤적을 가져옵니다 (7장).
3. **리타게팅과 확인**: 미리보기 영상으로 이상한 모션을 골라내고 빼 둡니다 (6.3).
4. **짧은 시험 학습**: 모션 몇 개, 환경 1024, iteration 500 정도로 끝까지 도는지 확인합니다.
5. **본 학습**: 모션 전체, 환경 4096, 기본 iteration. `tmux` 안에서 GUI 를 띄워 두세요.
6. **시뮬레이션 확인**: 중간 스냅샷과 최신 체크포인트를 비교해 봅니다 (9장).
7. 결과가 좋은 run 의 `runs/<이름>/` 을 백업합니다.

---

## 13. 명령줄로 직접 실행

GUI 가 하는 일을 터미널에서 그대로 할 수 있습니다.

```bash
# 동작 생성 (Kimodo)
kimodo/.venv/bin/python supermimic_gui/tools/kimodo_gen.py --name walk_wave \
  --prompt "A person walks forward and waves with the right hand." --duration 5 --num-samples 2 \
  --work-dir runs/kimodo_work --out-dir Data/human_soma_data/kimodo

# 리타게팅 (SOMA 배치 설정 JSON 은 soma-retargeter/documentation/batch-retargeting.md 참고)
(cd soma-retargeter && uv run python app/bvh_to_csv_converter.py --config <config.json>)

# CSV -> npz
uv run --project supermimic python supermimic_gui/tools/soma_csv_to_npz.py \
  --csv-dir Data/robot_data/unitree_g1/csv --out-dir Data/robot_data/unitree_g1/npz --bvh-dir Data/human_soma_data

# HOLD G1 궤적 -> npz
supermimic/.venv/bin/python supermimic_gui/tools/hold_g1_to_npz.py \
  --src Data/hold/data/g1 --out-dir Data/robot_data/unitree_g1/npz/hold --subset locomotion

# 학습
(cd supermimic && uv run python ../supermimic_gui/tools/sm_train.py --run-dir ../runs/g1_test -- \
  SuperMimic-GenCoord-G1 --motion-file "../Data/robot_data/unitree_g1/npz/*.npz" --num-envs 4096)

# 재생
(cd supermimic && uv run python ../supermimic_gui/tools/sm_play.py --run-dir ../runs/g1_test --port 8090)
```

---

## 14. 문제 해결

### 설치 관련

| 메시지 | 원인과 해결 |
|---|---|
| `invalid peer certificate` | 사내 인증서 문제. 2.4 표 참고 |
| `No solution found ... no version of X==Y` | 미러에 그 버전이 없음. 최신 `main` 의 `setup.sh` 가 자동으로 맞춥니다. `git pull` 후 다시 실행. 그래도 나오면 에러 전문과 `setup.sh` 앞부분에 출력되는 `UV_*` 설정을 공유 |
| `setuptools >= 77.0.0 requires packaging >= 24.2` / `cannot import packaging.licenses` | 다른 Python 패키지가 섞임 (대개 `PYTHONPATH`). `unset PYTHONPATH` 후 다시 실행. 미러에 packaging 24.2 이상이 있어야 함 |
| `torch.cuda.is_available() == False` / GPU 를 못 찾음 | `nvidia-smi` 확인. 드라이버가 580 미만인데 `SUPERMIMIC_CUDA=cu13` 을 줬다면 빼고 다시 설치 |
| `Sample BVHs are Git LFS pointers` | `git -C soma-retargeter lfs pull` |
| `soma-retargeter/ is empty` | `git submodule update --init --recursive` 후 `setup.sh` |
| `uv not found` | `bash scripts/setup.sh` 를 먼저 실행 |

### 실행 관련

**`OSError: [Errno 98] Address already in use`**

이미 같은 포트에서 GUI 가 실행 중입니다.

```bash
lsof -ti :7870 | xargs kill        # 이전 실행 종료
bash scripts/run_gui.sh --port 7871 # 또는 다른 포트
```

**`{"error": "Forbidden"}`** : `127.0.0.1` 이 아닌 주소로 접속했습니다. SSH 터널(3.2)을 쓰세요.

**`A <종류> job is already running. Stop it first.`** : 같은 종류의 작업이 이미 돌고 있습니다. 해당 탭에서 **중지** 후 다시 시작하세요.

### 동작 생성 (Kimodo) 관련

| 메시지 | 원인과 해결 |
|---|---|
| `No Hugging Face token` | 2.5 의 토큰을 저장하지 않음 |
| `Hugging Face refused the download (401/403 ...)` | 토큰이 틀렸거나, 그 계정이 Llama 3 라이선스 승인을 아직 못 받음. 모델 페이지에서 승인 상태 확인 |
| 다운로드 연결 실패 / 시간 초과 | 회사망에서 huggingface.co 차단. 사내 미러가 있으면 `HF_ENDPOINT`, 인증서는 `SSL_CERT_FILE` 과 함께 실행 |
| `CUDA out of memory` | **텍스트 인코더를 CPU에서 실행** 을 켜거나 학습을 잠시 중지 |
| `Kimodo 환경이 없습니다` | `SKIP_KIMODO=1` 로 설치했음. `bash scripts/setup.sh` 다시 실행 |
| `Hugging Face 토큰 형식이 아닙니다` | `hf_` 로 시작하는 토큰 전체를 붙여 넣기 |
| `샘플 1–16개, 길이 0.5–60초 ...` | 입력 범위를 벗어남 |
| `'이름' 이(가) 이미 있습니다` | 다른 이름을 쓰거나 비워 두기 |

### 리타게팅 / HOLD 관련

| 메시지 | 원인과 해결 |
|---|---|
| `Select at least one BVH file.` | 왼쪽에서 모션을 체크하지 않음 |
| 리타게팅이 `failed`, 로그에 관절 이름 오류 | SOMA 스켈레톤이 아닌 BVH. 6.1 참고 |
| `Retarget first, no robot motion for: ...` | 미리보기 전에 리타게팅을 먼저 |
| `Program ffmpeg not found` / 미리보기 실패 | `sudo apt-get install -y ffmpeg` 후 GUI 재시작 |
| `Data/hold 가 없습니다` | 7.1 의 명령으로 먼저 받기 |
| `G1 궤적이 아직 LFS 포인터입니다` | `git -C Data/hold lfs pull --include="data/g1/**"` |

### 학습 관련

**`linesearch iterations limit reached - please increase ls_iterations beyond 20`**

**에러가 아니라 경고이며, 학습은 정상적으로 계속됩니다.**

- MuJoCo-Warp 물리 솔버가 접촉력을 계산할 때 line search 를 최대 20번 반복하는데, 그 안에 완전히 수렴하지 못한 환경이 있으면 출력됩니다.
- 20은 SuperMimic/mjlab 의 tracking 태스크가 속도를 위해 일부러 정한 값입니다 (mjlab 기본값은 50).
- 학습 초반 로봇이 넘어지거나 몸끼리 부딪힐 때 많이 나오고, 정책이 좋아질수록 줄어듭니다. 그 스텝의 접촉력이 약간 덜 정확할 뿐입니다.
- 보상이 오르고 있으면 무시하세요. 보상이 오르지 않거나 `nan` 이 나올 때만 모션 데이터를 점검하세요.

| 증상 / 메시지 | 원인과 해결 |
|---|---|
| `CUDA out of memory` | **병렬 환경 수** 를 2048 (또는 1024) 로. Kimodo 생성이나 시뮬레이션이 같은 GPU 를 쓰는지 확인 (`nvidia-smi`) |
| `No robot motions. Retarget some SOMA data first` | 초록 점 모션이 없음. 6장 또는 7장 먼저 |
| `Run '<이름>' already exists` | 다른 이름 사용 |
| 첫 iteration 까지 오래 걸림 | Warp 커널 컴파일 (1~2분). 정상 |
| 보상이 오르지 않음 | 미리보기로 모션 품질 확인. 이상한 모션을 빼고 다시 학습 |

### 시뮬레이션 관련

| 메시지 | 원인과 해결 |
|---|---|
| `No checkpoint yet. The first one is written after save_interval iterations.` | 아직 첫 체크포인트 전. **저장 간격** 만큼 학습될 때까지 대기 |
| `... does not fit the installed SuperMimic version` | 이전 SuperMimic 버전으로 학습한 run. 2.3 의 업데이트 주의 참고 |
| `This run has no run_config.json yet` | 학습이 제대로 시작되지 않은 run. 로그(`runs/<이름>/stdout.log`) 확인 |
| 뷰어가 빈 화면 | 첫 실행 컴파일 중이거나, 원격에서 8090 SSH 터널이 없음 |
| **MuJoCo 창** 이 안 열림 | 모니터 없는 서버. Viser 를 쓰세요 |

---

## 15. 자주 묻는 질문

**Q. 시스템 CUDA 를 설치하거나 드라이버를 올려야 하나요?**
아니요. CUDA 런타임은 가상환경 안에만 설치되고, 드라이버 525 이상이면 됩니다 (2.4).

**Q. 인터넷이 계속 필요한가요?**
설치할 때, Kimodo 모델을 처음 받을 때만 필요합니다. 학습과 시뮬레이션은 오프라인으로 돕니다 (W&B 오프라인 모드).

**Q. W&B 에 올리고 싶어요.**
`runs/<이름>/wandb/` 에서 `wandb sync` 를 실행하세요.

**Q. 학습과 동작 생성을 동시에 할 수 있나요?**
가능합니다. 다만 VRAM 이 부족하면 **텍스트 인코더를 CPU에서 실행** 을 켜세요.

**Q. 학습을 멈췄다가 이어서 할 수 있나요?**
멈춘 시점까지의 체크포인트는 남지만, 현재 GUI 에는 이어서 학습하는 버튼이 없습니다. 새 run 으로 시작하세요.

**Q. 다른 BVH (CMU, LAFAN1 등) 를 쓸 수 있나요?**
SOMA 스켈레톤으로 변환한 뒤에만 가능합니다. 라이선스도 11장을 확인하세요.

**Q. RB-Y1 은 언제 되나요?**
RB-Y1 은 바퀴 베이스라 별도 SOMA 설정과 학습 환경이 필요해 다음 단계에서 추가합니다. 구조는 README 의 "로봇 추가" 를 참고하세요.

**Q. 결과를 다른 사람과 공유하려면?**
`runs/<이름>/` 폴더(체크포인트, ONNX, `run_config.json`) 와 학습에 쓴 `Data/robot_data/.../npz` 를 함께 전달하세요.
