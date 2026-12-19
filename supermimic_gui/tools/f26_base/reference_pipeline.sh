#!/usr/bin/env bash
# Waits until no SuperMimic training runs, then: extract -> SOMA retarget (knee+elbow+torso w20, CPU) ->
# arm-contact clear -> grounding -> 50 Hz -> audit -> stretch -> filter -> + existing 83 clips -> train.py 100k.
set -euo pipefail
RUN=$HOME/stkim_ws/supermimic_gui/runs/20261206-050000-tracking-bones-diverse
P="$HOME/Documents/ChatGPT/Humanoid Retargeting 2"
SM=/tmp/cocelo-supermimic-official/supermimic/.venv/bin/python
PY="$P/.venv/bin/python"
ARCHIVE=$HOME/stkim_ws/stkim_ws/SuperMimic-Reproduced/data/v10/downloads/soma_uniform.tar.gz
SMPLX=$HOME/stkim_ws/stkim_ws/neural_motion_retargeting/.cache/official/human/assets/SMPLX_NEUTRAL.npz
URDF=$HOME/stkim_ws/stkim_ws/humanoid_v10/urdf/humanoid_v9.urdf
XML="$P/soma-v10/umr-v10/v10.xml"
EXISTING=$HOME/stkim_ws/supermimic_gui/runs/20261206-040000-velocity-upright-walk-combined/motions50
TRAIN="$P/supermimic-v10/runs/20261206-tracking-bones784-100k"
SHARDS=6
log() { echo "[$(date '+%F %T')] $*"; }
cd "$RUN"

log "waiting for GPU training processes to finish"
while pgrep -f "supermimic-v10/train(_velocity|_motion)?\.py" >/dev/null; do sleep 60; done
log "GPU free"

if [ ! -f source_raw/.done ]; then
  mkdir -p source_raw && (cd source_raw && tar -xzf "$ARCHIVE" --no-wildcards -T "$RUN/inventory/members.txt") && touch source_raw/.done
fi
log "extracted $(find source_raw -name '*.bvh' | wc -l) BVH"
[ -f manifest_0.csv ] || "$PY" -I tools/make_shards.py "$RUN" $SHARDS

if [ ! -f seeds/.done ]; then
log "retargeting in $SHARDS CPU shards"
for i in $(seq 0 $((SHARDS-1))); do
  TORSO_R_WEIGHT=20 bash "$P/soma-v10/umr-v10/runtime.sh" tools/retarget_torsofix.py --manifest manifest_$i.csv \
    --source source --run retarget_$i --device cpu --model "$SMPLX" --stage inputs > retarget_$i.log 2>&1 &
done
wait
mkdir -p seeds source_audit && cp retarget_*/seeds/*.csv seeds/ && cp retarget_*/source_audit/*.json source_audit/
log "seeds: $(ls seeds | wc -l)"
touch seeds/.done
fi

cd "$P"
if [ ! -f "$RUN/umr_format/.done" ]; then
env -u PYTHONPATH "$SM" "$RUN/tools/clear_arm_contacts.py" "$RUN/seeds" "$RUN/seeds_clear" "$RUN/arm_contacts.json"
(cd soma-v10 && ../.venv/bin/python audit_motion.py --mjcf umr-v10/v10.xml --urdf "$URDF" \
  --report "$RUN/raw_audit.json" --grounded-dir "$RUN/grounded" "$RUN"/seeds_clear/*.csv > "$RUN/grounding.log" 2>&1)
mkdir -p "$RUN/umr_format"
for f in "$RUN"/grounded/*.csv; do
  env -u PYTHONPATH "$SM" -I "$RUN/tools/seed_to_qpos_noumr.py" "$XML" "$f" "$RUN/umr_format/$(basename "$f" .csv).npz"
done
touch "$RUN/umr_format/.done"
fi
rm -rf "$RUN/motions50_x1"
"$PY" "$RUN/tools/convert_all.py" "$RUN/umr_format" "$RUN/motions50_x1" "$RUN/conversion_failed.json" > "$RUN/conversion.log"
env -u PYTHONPATH "$SM" -I "$RUN/tools/audit50.py" "$RUN/motions50_x1" "$XML" "$RUN/audit50_x1.json"
"$PY" "$RUN/tools/stretch.py" "$RUN/audit50_x1.json" "$RUN/umr_format" "$RUN/motions50_x1" "$RUN/motions50" "$RUN/stretch_factors.csv"
env -u PYTHONPATH "$SM" -I "$RUN/tools/audit50.py" "$RUN/motions50" "$XML" "$RUN/audit50.json"

# checks for the issues flagged before: elbow posture, knee snaps, torso lean vs human, waist joint jumps
mkdir -p "$RUN/elbow"
bash soma-v10/umr-v10/runtime.sh "$RUN/tools/elbow_stats.py" "$RUN" "$RUN/elbow" > "$RUN/elbow/elbow_stats.log" 2>&1
bash soma-v10/umr-v10/runtime.sh "$RUN/tools/human_knees.py" "$RUN"
env -u PYTHONPATH "$SM" "$RUN/tools/seed_audit_bones.py" "$RUN" "$RUN/grounded" "$RUN/seed_audit_grounded.json" > "$RUN/seed_audit.log" 2>&1
bash soma-v10/umr-v10/runtime.sh "$RUN/tools/human_spine.py" "$RUN/source_audit" "$RUN/human_spine.json" $(ls "$RUN/source_audit" | sed 's/.json$//') > /dev/null
(cd supermimic-v10 && env -u PYTHONPATH "$SM" "$RUN/tools/torso_pitch_folder.py" "$RUN/torso_pitch.json" "$RUN/motions50")
"$PY" -I "$RUN/tools/qa.py" "$RUN" | tee "$RUN/qa.log"
mkdir -p "$RUN/motions_train"
"$PY" -I -c "
import json, os, sys
run = sys.argv[1]; q = json.load(open(run + '/qa.json'))
for f in sorted(os.listdir(run + '/motions50')):
    if f[:-4] not in q['excluded']: os.symlink(f'{run}/motions50/{f}', f'{run}/motions_train/{f}')
" "$RUN"
for f in "$EXISTING"/*.npz; do ln -s "$f" "$RUN/motions_train/vel83_$(basename "$f")"; done
log "training clips: $(ls "$RUN/motions_train" | wc -l)"

env -u PYTHONPATH "$SM" -u supermimic-v10/train.py --robot "$XML" --motions "$RUN/motions_train/*.npz" \
  --training-dir "$RUN/check" --check > "$RUN/check.log" 2>&1
log "check passed; starting 100k training in $TRAIN"
[ ! -e "$TRAIN" ] || { log "refusing to overwrite $TRAIN"; exit 1; }
mkdir -p "$TRAIN"
env -u PYTHONPATH "$SM" -u supermimic-v10/train.py --robot "$XML" --motions "$RUN/motions_train/*.npz" \
  --training-dir "$TRAIN" --envs 1024 --iterations 100000 > "$TRAIN/train.log" 2>&1
log "training finished"
