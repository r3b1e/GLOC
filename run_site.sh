#!/usr/bin/env bash
# Run the complete Chhota Shigri procedure on another glacier, reusing the shared models
# (M0, M1-official, M1-local, M3 and the SAR ablation models), the HMA benchmark and calibrations.
# Only the site-adapted model M2 is trained anew, on the new site's own even-year pseudo-labels.
#
#   ./run_site.sh bara_shigri            # needs configs/bara_shigri.yaml; outputs in sites/bara_shigri/
#
# Prerequisite: ./run_pipeline.sh steps 0-3 (weights, benchmark, shared training) have been run once.
# Every step resumes from its caches (per-scene probabilities, per-epoch checkpoints), so the script
# can be re-run after an interruption.
set -euo pipefail
cd "$(dirname "$0")"
SITE=${1:?usage: ./run_site.sh <site>}
export GEOAI_SITE=$SITE GEOAI_DEVICE=cpu
PY=./.env/bin/python
D=sites/$SITE
mkdir -p "$D/logs"
ODD="2017 2019 2021 2023 2025"      # analysis epochs (never used for training)
EVEN="2018 2020 2022 2024"          # pseudo-label epochs (M2 training only)
M2=$($PY -c "from src.common import load_config; print(load_config()['site']['m2_model'])")
step() { echo "=== $(date '+%F %T') $*"; }

# ---- 1. study area, DEM, imagery ----------------------------------------------------------------
step inventory;  $PY -m src.data.inventory
step dem;        $PY -m src.data.dem
step sentinel2;  $PY -m src.data.sentinel2 --ensemble --years $ODD $EVEN
step coregister; $PY -m src.preprocessing.coregister --apply
step sentinel1   # a year without both orbit directions is logged and skipped (M3 NOT RUN that year)
$PY -m src.data.sentinel1 --years $ODD $EVEN || true

# ---- 2. site adaptation (M2): calibrated multi-temporal pseudo-labels + self-training ------------
step pseudo_labels
$PY -m src.training.pseudo_labels --teacher M1_hma_official --years $EVEN --out $D/data/labels/pseudolabels.hdf5
step train $M2
./train_with_retry.sh $D/logs/${M2}_train.log --name $M2 --init models/pretrained/glavitu_finetuning_HMA_weights.h5 \
    --train $D/data/labels/pseudolabels.hdf5 --val data/benchmark/hma_val.hdf5 --epochs 4 --steps 200 --batch 4 \
    --ignore_unlabelled --lr 2e-5 --out models/$SITE
grep -q "TRAINING DONE" $D/logs/${M2}_train.log
step benchmark_eval $M2   # held-out HMA test (forgetting check); merges into the shared table
$PY -m src.validation.benchmark_eval --models $M2 --split test
$PY -m src.validation.calibration --model $M2 --n_tiles 10

# ---- 3. multi-date ensembles (analysis years), sensitivity window, even years for display -------
for m in M0_global M1_hma_official M1_hma_local $M2 M3_hma_sar M1_sarsubset_nosar M1_sarsubset_optonly; do
  step ensemble $m; $PY -m src.inference.ensemble --model $m --years $ODD
done
for m in M0_global M1_hma_official; do
  step ensemble $m full window; $PY -m src.inference.ensemble --model $m --years $ODD --window 08-15 10-15 --tag _fullwindow
done
for m in M0_global M1_hma_official $M2; do
  step ensemble $m even years; $PY -m src.inference.ensemble --model $m --years $EVEN
done
SAR_EVEN=$(for y in $EVEN; do [ -f $D/data/sentinel1/$y/co_pol_sar.tif ] && printf "%s " $y; done; true)
[ -n "$SAR_EVEN" ] && { step ensemble M3 even years $SAR_EVEN; $PY -m src.inference.ensemble --model M3_hma_sar --years $SAR_EVEN; }

# ---- 4. change, patterns, validation, figures, demo ---------------------------------------------
for m in M0_global M1_hma_official M1_hma_local $M2 M3_hma_sar M1_hma_official_fullwindow M0_global_fullwindow; do
  step change $m
  $PY -m src.change_detection.change --model $m
  $PY -m src.change_detection.patterns --model $m
  $PY -m src.visualization.plots --model $m
done
step validation
$PY -m src.validation.site_validation --models M0_global M1_hma_official M1_hma_local $M2 M3_hma_sar \
    M1_sarsubset_nosar M1_sarsubset_optonly M1_hma_official_fullwindow
$PY -m src.validation.aggregate_results
step demo
$PY -m src.visualization.demo_assets
step done
