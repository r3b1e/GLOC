#!/usr/bin/env bash
# Cross-fitted annual series 2017-2025 for one site (every year mapped by an M2 that never saw it).
# M2 (<prefix>_selftrain) is trained on even-year pseudo-labels; its twin <prefix>_oddtrain uses the
# identical recipe on odd-year pseudo-labels and maps the even years.
#
#   ./run_crossfit.sh chhota_shigri M2_cs      # -> experiments/M2_cs_crossfit, outputs/statistics/M2_cs_crossfit_*
#   ./run_crossfit.sh bara_shigri   M2_bs
set -euo pipefail
cd "$(dirname "$0")"
SITE=${1:?usage: ./run_crossfit.sh <site> <M2 prefix>}; P=${2:?M2 prefix, e.g. M2_cs}
export GEOAI_SITE=$SITE GEOAI_DEVICE=cpu
PY=./.env/bin/python
ODD="2017 2019 2021 2023 2025"; EVEN="2018 2020 2022 2024"
LAB=$($PY -c "from src.common import SITE_DATA, ROOT; print((SITE_DATA / 'labels').relative_to(ROOT))")
LOG=$($PY -c "from src.common import SITE_ROOT, ROOT; print((SITE_ROOT / 'experiments').relative_to(ROOT))")
OUTM=$([ "$SITE" = chhota_shigri ] && echo models/chhota_shigri || echo models/$SITE)
step() { echo "=== $(date '+%F %T') $*"; }

step pseudo-labels from odd years
$PY -m src.training.pseudo_labels --teacher M1_hma_official --years $ODD --out $LAB/pseudolabels_odd.hdf5 --tag _odd
step train ${P}_oddtrain
./train_with_retry.sh $LOG/${P}_oddtrain_train.log --name ${P}_oddtrain \
    --init models/pretrained/glavitu_finetuning_HMA_weights.h5 --train $LAB/pseudolabels_odd.hdf5 \
    --val data/benchmark/hma_val.hdf5 --epochs 4 --steps 200 --batch 4 --ignore_unlabelled --lr 2e-5 --out $OUTM
grep -q "TRAINING DONE" $LOG/${P}_oddtrain_train.log
step benchmark + calibration
$PY -m src.validation.benchmark_eval --models ${P}_oddtrain --split test
$PY -m src.validation.calibration --model ${P}_oddtrain --n_tiles 10
step ensembles of ${P}_oddtrain on the even years
$PY -m src.inference.ensemble --model ${P}_oddtrain --years $EVEN
step cross-fitted series
$PY -m src.change_detection.crossfit --even_model ${P}_selftrain --odd_model ${P}_oddtrain --out ${P}_crossfit
$PY -m src.change_detection.change --model ${P}_crossfit
$PY -m src.change_detection.patterns --model ${P}_crossfit
$PY -m src.visualization.plots --model ${P}_crossfit
step done
