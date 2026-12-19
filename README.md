# SuperMimic Trainer GUI

> [!TIP]
> **🤖 AI로 바로 설치하기 — [AGENTS.md](AGENTS.md) 지원**
> Claude Code 같은 AI 코딩 에이전트에 아래 한 줄만 붙여 넣으세요. AI가 [AGENTS.md](AGENTS.md)를 읽고 환경(내 PC / GPU 서버 / 회사 네트워크)을 판단해 설치, 설치 확인, GUI 실행까지 스스로 합니다.
>
> ```
> https://github.com/Seungtae451/Supermimic_GUI/blob/main/AGENTS.md 읽고 그대로 따라서 설치하고 실행해 줘
> ```

**영어 한 문장으로 사람 동작을 만들고, 휴머노이드 로봇에 옮기고, 그 동작을 따라 하는 정책을 학습해 시뮬레이션에서 확인하는 것까지 브라우저 화면 하나로 하는 도구입니다.**

> "A person walks forward and waves with the right hand."
>
> → 사람 동작 생성 → Unitree G1에 리타게팅 → SuperMimic 학습 → 시뮬레이션에서 G1이 걸으며 손을 흔드는 모습 확인

![Unitree G1](https://img.shields.io/badge/robot-Unitree_G1_29DoF-333) ![Linux + NVIDIA GPU](https://img.shields.io/badge/target-Linux_%2B_NVIDIA_GPU-76b900) ![local GUI](https://img.shields.io/badge/GUI-127.0.0.1:7870-2ea44f) ![W&B offline](https://img.shields.io/badge/W%26B-offline-ffbe00)

| 0 동작 생성 (Kimodo) | 1 리타게팅 | 2 학습 |
|---|---|---|
| ![generate](docs/screen_generate.png) | ![retarget](docs/screen_retarget.png) | ![train](docs/screen_train.png) |

---

## 이런 분께 필요합니다

- 휴머노이드 로봇의 **전신 동작 추종(whole-body motion tracking) 정책**을 학습해 보고 싶은 분
- 모캡 장비 없이 **텍스트로 학습용 동작 데이터**를 만들고 싶은 분
- SuperMimic, SOMA Retargeter, Kimodo 같은 공식 코드를 **명령줄 대신 버튼 몇 번**으로 돌리고 싶은 분
- 회사나 연구실 **GPU 서버**(사내 PyPI 미러, 사내 인증서, 오래된 NVIDIA 드라이버)에서 설치가 자주 깨져서 고생한 분

## 무엇을 해 주나요

| | |
|---|---|
| ✍️ **텍스트로 동작 만들기** | NVIDIA Kimodo로 "A person ..." 문장에서 사람 동작(SOMA BVH)을 만들고, 원하면 바로 로봇 리타게팅과 미리보기 영상까지 이어서 합니다. 프롬프트와 seed가 기록돼 같은 동작을 다시 만들 수 있습니다. |
| 🦾 **사람 동작을 로봇으로** | SOMA Retargeter로 사람 모션을 G1 관절 궤적으로 옮기고, 학습에 바로 쓰는 npz(50 fps, mjlab 형식)로 변환합니다. G1에 입힌 동작을 영상과 관절 그래프로 확인해 이상한 모션을 골라낼 수 있습니다. |
| 📦 **공개 데이터셋 바로 쓰기** | HOLD 데이터셋(CC BY 4.0, 보행·상자 옮기기 등 약 9.6시간)의 G1 궤적을 버튼 하나로 학습 데이터로 가져옵니다. |
| 🧠 **클릭으로 학습** | 공식 SuperMimic 학습 코드를 그대로 실행하고, 보상·손실 곡선을 실시간으로 그립니다. W&B는 오프라인이라 계정이 필요 없습니다. |
| 🎮 **시뮬레이션으로 확인** | 학습된 정책을 MuJoCo-Warp 물리에서 돌리고, 3D 뷰어로 클립을 바꿔 가며 봅니다. 중간 체크포인트끼리 비교도 됩니다. |
| 🏢 **회사 서버에서도 설치 한 번** | `bash scripts/setup.sh` 하나가 사내 PyPI 미러, 사내 인증서, 미러에 없는 버전, ROS/conda `PYTHONPATH`, 드라이버 580 미만(CUDA 12 빌드 자동 선택)을 알아서 처리합니다. CUDA는 가상환경 안에만 깔리고 시스템은 건드리지 않습니다. |

## 이렇게 씁니다

```
 0 동작 생성            1 리타게팅              2 학습                 3 시뮬레이션
 ──────────            ──────────             ──────                ────────────
 영어 문장 입력   ──▶   SOMA BVH → G1     ──▶   SuperMimic 학습   ──▶   정책 재생 (Viser 3D)
 (또는 BVH/HOLD)        미리보기 영상·그래프     실시간 학습 곡선        클립 변경·재생/정지
```

예시 흐름:

1. **0 동작 생성** 탭에 `A person jogs forward. A person stops and jumps.`, 길이 6초, 샘플 4개를 넣고 **동작 생성**.
2. **1 리타게팅** 탭에서 초록 점이 된 모션의 **미리보기 렌더**로 G1 동작을 확인하고, 어색한 샘플은 뺍니다.
3. **2 학습** 탭에서 모션을 고르고 **학습 시작**. 먼저 환경 1024, 짧은 iteration으로 끝까지 도는지 보고 본 학습을 돌리세요.
4. **3 시뮬레이션** 탭에서 run을 고르고 **시뮬레이션 시작** → 화면 가운데 3D 뷰어에서 로봇이 동작을 따라 합니다.

## 빠른 시작

**가장 쉬운 방법: AI에게 맡기기.** Claude Code 등에 아래 한 줄을 붙여 넣으면 AI가 [AGENTS.md](AGENTS.md)대로 설치하고 GUI를 띄운 뒤 결과를 알려 줍니다.

```
https://github.com/Seungtae451/Supermimic_GUI/blob/main/AGENTS.md 읽고 그대로 따라서 설치하고 실행해 줘
```

**직접 설치하기** (Linux + NVIDIA 드라이버 525 이상, 디스크 약 40 GB):

```bash
sudo apt-get install -y git git-lfs ffmpeg
git clone --recursive https://github.com/Seungtae451/Supermimic_GUI.git
cd Supermimic_GUI
bash scripts/setup.sh        # 끝에 "selftest ok"와 "Done."이 나오면 성공
bash scripts/run_gui.sh      # 브라우저에서 http://127.0.0.1:7870/ 이 열립니다
```

- GPU 지정: `bash scripts/run_gui.sh --gpu 0`
- 원격 GPU 서버라면 서버에서 `bash scripts/run_gui.sh --no-browser`, 내 PC에서
  `ssh -N -L 7870:127.0.0.1:7870 -L 8090:127.0.0.1:8090 <사용자>@<서버>` 후 `http://127.0.0.1:7870/` (8090은 시뮬레이션 뷰어).
- 사내 PyPI 미러만 쓸 수 있으면: `PYPI_MIRROR=https://<미러>/.../simple bash scripts/setup.sh`
- 동작 생성(Kimodo)은 처음 한 번 Hugging Face 토큰이 필요합니다 ([매뉴얼 2.5](docs/MANUAL.md#25-kimodo-를-위한-hugging-face-토큰-처음-한-번)). 필요 없으면 `SKIP_KIMODO=1 bash scripts/setup.sh`.
- 업데이트: `git pull && git submodule update --init --recursive && bash scripts/setup.sh`
  - 2026-12-15: SuperMimic을 최신(278681e)으로 올렸습니다. 정책 입력이 바뀌어 **이전 버전으로 학습한 run은 시뮬레이션에서 열리지 않습니다** (새로 학습하세요. [매뉴얼 2.3](docs/MANUAL.md#23-업데이트)).

## 상세 문서

| 문서 | 내용 |
|---|---|
| [사용자 매뉴얼 (docs/MANUAL.md)](docs/MANUAL.md) | 설치, 회사 네트워크 설정, 탭별 사용법, HOLD 데이터셋 받기, 명령줄 실행, 문제 해결, FAQ |
| [AGENTS.md](AGENTS.md) | AI 에이전트용 설치·실행 지침서 |
| [DESIGN.md](DESIGN.md) | 설계 기록 (구조, 확인한 것, 남은 위험) |
| [데이터 라이선스](docs/MANUAL.md#11-데이터-라이선스-회사에서-쓸-때) | 회사에서 쓸 수 있는 데이터와 평가 전용 데이터 구분 |

## 지원 환경

- **OS**: Linux x86_64 (Ubuntu 22.04 / 24.04에서 확인)
- **GPU**: NVIDIA GPU 1장 (RTX 4090 24 GB 기준), 드라이버 525 이상. CUDA Toolkit 설치는 필요 없습니다.
- **로봇**: Unitree G1 (29 DoF). 로봇 설정이 분리돼 있어 다른 로봇을 추가할 수 있습니다 (아래).
- **네트워크**: 설치할 때와 Kimodo 모델을 처음 받을 때만 필요합니다. GUI는 `127.0.0.1`에서만 열립니다.

## 커스텀 F26 (Humanoid v10)

로봇 선택에서 **F26**을 고르면 Kimodo 동작 → F26 리타게팅(SOMA IK + UMR) → 속도(조이스틱) 정책 학습 → **ONNX 하나**까지
기존 HR2 F26 도구로 이어서 실행합니다. 설정과 주의점: [docs/F26.md](docs/F26.md)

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
- HOLD: [rai-opensource/hold](https://github.com/rai-opensource/hold) (CC BY 4.0, 출처 표기 필수)
- 외부 코드는 수정하지 않고 서브모듈로 고정 커밋을 사용합니다.
