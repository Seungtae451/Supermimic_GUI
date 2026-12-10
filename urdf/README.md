# urdf

로봇 모델 폴더. `scripts/setup.sh`가 G1 모델(SOMA Retargeter에 포함된 `g1_29dof_rev_1_0` MJCF + 메쉬)을
`urdf/unitree_g1/`에 복사합니다 (참고용 사본, git에 올라가지 않음).

실제로 사용하는 파일:
- 리타게팅: `soma-retargeter/soma_retargeter/assets/robotics/unitree/g1/` (SOMA 타깃 `unitree_g1`)
- 학습/시뮬레이션: `mjlab_research/src/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml`

RB-Y1 등 새 로봇은 여기에 URDF/메쉬를 두고, SOMA Robot Configurator로 타깃을 등록한 뒤
`supermimic_gui/supermimic_gui.py`의 `ROBOTS`에 항목을 추가합니다 (README의 "로봇 추가" 참고).
