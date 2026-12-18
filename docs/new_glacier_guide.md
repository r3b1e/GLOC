# How to add a new glacier: complete step-by-step guide

This guide explains how to run the full GeoAI procedure on one more glacier: data download, all models, change analysis, validation and the demo. It is based on the real Bara Shigri run of 17–18 Dec 2026. Every time given below was measured in that run's log (`sites/bara_shigri/logs/run.log`).

The guide uses `<site>` for the new glacier's short name (lower case with underscores, for example `samudra_tapu`). It uses `<M2>` for its site-adapted model name (for example `M2_st_selftrain`).

---

## Contents

0. [Overview: what runs and how long it takes](#0-overview-what-runs-and-how-long-it-takes)
1. [One-time prerequisites](#1-one-time-prerequisites)
2. [Choose the glacier and collect its IDs](#2-choose-the-glacier-and-collect-its-ids)
3. [Write the config file](#3-write-the-config-file)
4. [Check the machine before starting](#4-check-the-machine-before-starting)
5. [Run everything with one command](#5-run-everything-with-one-command)
6. [What each step does, its command, time and output](#6-what-each-step-does-its-command-time-and-output)
7. [Monitoring, pausing and resuming](#7-monitoring-pausing-and-resuming)
8. [Check the results](#8-check-the-results)
9. [Optional: cross-fitted 9-year series](#9-optional-cross-fitted-9-year-series)
10. [Add the glacier to the demo](#10-add-the-glacier-to-the-demo)
11. [Update docs, report, poster and git](#11-update-docs-report-poster-and-git)
12. [Troubleshooting](#12-troubleshooting)
13. [Checklist](#13-checklist)

---

## 0. Overview: what runs and how long it takes

The new glacier reuses everything that does not depend on the site:
* the pretrained weights;
* the HMA benchmark;
* M1-local, M3 and the two SAR-ablation models;
* the calibrations.

**Only M2 is trained again**, on the new glacier's own even-year pseudo-labels. No manual tracing is needed at any point.

| Model | Trained for the new site? | Analysis years (2017/19/21/23/25) | Even years (2018/20/22/24, display only) |
|---|---|---|---|
| M0_global (authors' global weights) | No | Yes, plus the full-window sensitivity run | Yes |
| M1_hma_official (authors' HMA fine-tune) | No | Yes, plus the full-window run | Yes |
| M1_hma_local (our reduced HMA fine-tune) | No | Yes | — |
| **`<M2>`** (site self-training) | **Yes, about 47 min** | Yes | Yes |
| M3_hma_sar (optical + DEM + SAR) | No | Yes (years with both S1 orbits) | Yes (years with both orbits) |
| M1_sarsubset_nosar / M1_sarsubset_optonly (ablation) | No | Yes | — |

**Time measured for Bara Shigri** (112 km² glacier, 3036 × 2472 grid of 7.5 M pixels, 44 scenes):

| Phase | Time |
|---|---|
| 1. Inventory, DEM, Sentinel-2, co-registration, Sentinel-1 | 3 h 21 min |
| 2. Pseudo-labels, M2 training, benchmark and calibration | 2 h 10 min |
| 3. Multi-date ensembles (13 model × year-set runs) | 17 h 50 min |
| 4. Change, patterns, plots, validation, demo | 5 min |
| **Total** | **23 h 26 min** (17 Dec 23:48 → 18 Dec 23:14) |

**Scaling rule.** Inference time is roughly proportional to **pixels × scenes**. One scene for one model took about **3.5 min on CPU at 7.5 M pixels**. Chhota Shigri's grid is 1.8 M pixels (1434 × 1254), so the same work took about a quarter of the time there. A ~15 km² glacier finishes in about 6–8 h; a 100+ km² glacier needs about a day.

**Disk.** Bara Shigri used **17.6 GB**:

| Folder | Size |
|---|---|
| `data/` | 7.8 GB (Sentinel-2 4.8 GB, pseudo-labels 2.5 GB, Sentinel-1 0.4 GB) |
| `experiments/` | 8.3 GB |
| `outputs/` | 1.5 GB |

Keep at least **25 GB free** for a glacier of that size.

---

## 1. One-time prerequisites

You can skip this section on the machine that already ran Chhota Shigri and Bara Shigri.

**1.1 Environment** (Apple Silicon tested; on Linux/NVIDIA install `tensorflow==2.15.1` without `-metal`):
```bash
git clone https://github.com/r3b1e/GLOC.git && cd GLOC
mamba env create -p ./.env -f environment.yml
./.env/bin/pip install -r requirements.txt
./.env/bin/python -c "import tensorflow as tf; print(tf.__version__)"   # expect 2.15.1
```

**1.2 GlaViTU code and pretrained weights.** These are step 0 of `run_pipeline.sh` and take a few minutes. The step clones `third_party/glavitu` at commit `8c4eead…`, downloads the 3 × 40 MB weights into `models/pretrained/`, and checks them against `SHA256SUMS`.

**1.3 Shared trained models.** The trained weights are **not in git**. `run_site.sh` needs all of these:
```
models/pretrained/glavitu_global_weights.h5            (M0)
models/pretrained/glavitu_finetuning_HMA_weights.h5    (M1 official, and M2's starting point)
models/**/M1_hma_local_weights.h5
models/**/M3_hma_sar_weights.h5
models/**/M1_sarsubset_nosar_weights.h5
models/**/M1_sarsubset_optonly_weights.h5
models/calibration/*_isotonic.pickle
data/benchmark/hma_val.hdf5, hma_test.hdf5 (+ _sar)   (for M2 validation and the benchmark check)
```
There are two ways to get them:
* **Fast:** copy `models/` and `data/benchmark/` from a teammate who already has them.
* **Slow:** run `./run_pipeline.sh` steps 0–4 once. The benchmark download plus all the training takes several hours.

Check that they are all there:
```bash
ls models/pretrained/*.h5
find models -name "*_weights.h5" | sort
ls models/calibration/
ls data/benchmark/*.hdf5
```

---

## 2. Choose the glacier and collect its IDs

**2.1 Good candidates**
* In High Mountain Asia: the shared models were adapted there.
* **Inside one Sentinel-2 MGRS tile.** The download filters on a single `mgrs_tile`, so a glacier crossing a tile edge is only partly covered.
* Has published areas or field data to compare with.
* Note how much **debris** is on the tongue. Heavy debris lowers accuracy and can make the terminus unmeasurable (as on Bara Shigri, §12).

**2.2 IDs to collect.** Use the GLIMS viewer (https://www.glims.org/maps/glims) or the RGI 7.0 files:

| Config key | What it is | Bara Shigri example |
|---|---|---|
| `rgi6_id` | RGI 6.0 id | `RGI60-14.15447` |
| `rgi7_id` | RGI 7.0 id | `RGI2000-v7.0-G-14-32495` |
| `glims_ids` | GLIMS glacier ids for the same glacier (RGI6 and RGI7 sources) | `[G077695E32166N, G077683E32169N]` |
| `mgrs_tile` | Sentinel-2 tile containing the glacier | `43SGR` |
| `crs` | UTM zone of that tile (`EPSG:326xx`, where `xx` is the zone number) | `EPSG:32643` (zone 43) |
| `bbox_lonlat` | `[lon_min, lat_min, lon_max, lat_max]` covering the glacier + 2.5 km + its neighbours | `[77.45, 32.00, 77.95, 32.37]` |
| `published_areas` | Inventory or literature areas with source and date | RGI 7.0: 112.36 km² (2002-08-02) |

Tips:
* Make `bbox_lonlat` **generous**, about 0.05–0.1° beyond the outline. A box that is too small cuts off the ROI buffer and neighbouring glaciers.
* Only list published areas you have actually checked in the source (the honesty rule). Leave the list empty rather than guess.

---

## 3. Write the config file

```bash
cp configs/bara_shigri.yaml configs/<site>.yaml
```

Edit only these parts. Leave every processing parameter the same as the other sites so the results are comparable.

```yaml
site:
  name: <site>                       # must equal the file name and GEOAI_SITE
  rgi6_id: RGI60-xx.xxxxx
  rgi7_id: RGI2000-v7.0-G-xx-xxxxx
  glims_ids: [Gxxxxxx..., Gxxxxxx...]
  display_name: <Nice Name>
  m2_model: <M2>                     # e.g. M2_st_selftrain; must be a new, unique name
  published_areas:
    - {source: "RGI 7.0 (...)", area_km2: 0.0, epoch: "YYYY-MM-DD", note: "inventory outline"}
  terminus_reliable: true            # set to false later if the snout detector proves unstable (step 8.4)
  # terminus_note: >-                # text the demo shows when terminus_reliable is false

grid:
  crs: EPSG:326xx                    # UTM zone of the MGRS tile

inventories:
  bbox_lonlat: [lon_min, lat_min, lon_max, lat_max]

sentinel2:
  mgrs_tile: xxXXX
```

**Name the M2 uniquely.** Weights are looked up by exact name first (`<M2>_weights.h5`). Don't use a name that is a prefix of an existing model.

Quick check that the config loads:
```bash
GEOAI_SITE=<site> ./.env/bin/python -c "from src.common import load_config, SITE_ROOT; c=load_config(); print(c['site']['name'], c['site']['m2_model'], SITE_ROOT)"
# expect: <site> <M2> /…/GLOF/sites/<site>
```

---

## 4. Check the machine before starting

```bash
df -h .                              # need >= 25 GB free for a large glacier
sysctl -n hw.memsize | awk '{print $1/1073741824 " GB RAM"}'
pgrep -fl "src\.|train_with_retry" || echo "nothing else running"
```

* **Only one training run at a time.** The Metal GPU can't be shared; `train_with_retry.sh` waits for any other training run to finish first.
* **Inference runs on CPU** (`GEOAI_DEVICE=cpu` is set by the script), because tensorflow-metal crashes (SIGBUS) inside `predict`. Close heavy apps; each ensemble uses most CPU cores.
* Keep the Mac on power and stop it sleeping during the run:
  ```bash
  caffeinate -dims &
  ```
* You need a stable internet connection for phase 1, which downloads a few GB over HTTP.

---

## 5. Run everything with one command

```bash
nohup ./run_site.sh <site> > sites/<site>/logs/run.log 2>&1 &
# (create the folder first if needed: mkdir -p sites/<site>/logs)
```

`run_site.sh`:
* sets `GEOAI_SITE=<site>` and `GEOAI_DEVICE=cpu`;
* writes everything to `sites/<site>/{data,experiments,outputs,logs}`;
* writes M2's weights to `models/<site>/`;
* writes the demo to `demo/<site>/`.

Each step prints a line `=== <date time> <step>`, so `grep "^===" sites/<site>/logs/run.log` shows progress and timing.

The script uses `set -e`: it **stops at the first error**. Every step reuses its caches (per-scene probability rasters, per-epoch checkpoints), so after fixing the problem simply run the same command again.

Section 6 explains each step, in case you want to run them one by one.

---

## 6. What each step does, its command, time and output

All commands assume:
```bash
export GEOAI_SITE=<site> GEOAI_DEVICE=cpu
PY=./.env/bin/python
ODD="2017 2019 2021 2023 2025"; EVEN="2018 2020 2022 2024"
M2=<M2>
```

### Phase 1: study area, DEM and imagery (Bara Shigri: 3 h 21 min)

**Step 1.1: Inventory and grid (≈ 5 min)**
```bash
$PY -m src.data.inventory
```
* Downloads RGI 6, RGI 7 and GLIMS outlines inside `bbox_lonlat` from the GLIMS WFS.
* Selects the glacier by its ids and repairs invalid polygons (`make_valid`).
* Builds the **ROI** (outline + 2.5 km) and the **domain** (outline + 1 km, minus neighbouring glaciers), plus a 10 m grid.

Output: `sites/<site>/data/inventories/{rgi6,rgi7,glims}_bbox.geojson`, `<site>.gpkg`, `grid.json`.

Check: the log line `RGI7 <id> area xx.xxx km2` must show the expected area.

**Step 1.2: DEM (≈ 4 min)**
```bash
$PY -m src.data.dem
```
* Copernicus DEM GLO-30 from Planetary Computer, resampled bilinear to the grid.
* Produces elevation, slope, aspect and hillshade.

Output: `sites/<site>/data/dem/*.tif`, `dem_source.txt`.

**Step 1.3: Sentinel-2 scene search, screening and download (≈ 2 h 50 min, the longest download)**
```bash
$PY -m src.data.sentinel2 --ensemble --years $ODD $EVEN
```
1. For each year 2017–2025, finds L2A scenes of the MGRS tile between 15 Aug and 15 Oct on Planetary Computer.
2. Pre-screens them with the SCL cloud layer (≤ 0.6).
3. Downloads the matching **L1C top-of-atmosphere** bands (B2, B3, B4, B8, B11, B12) from the Google public bucket. This is the model's training domain.
4. Runs s2cloudless (threshold 0.4) and rejects scenes with more than 50 % cloud over the domain or more than 45 % off-glacier fresh snow.

Output:
* `sites/<site>/data/sentinel2/selection_<year>.csv` (why each scene was kept or rejected);
* `ensemble_<year>.{csv,json}` (scenes used per year);
* `scenes/<date>/`.

Check: `cat sites/<site>/data/sentinel2/ensemble_*.json | grep -c l2a`. Each year should have 2–7 scenes. A year with 0 scenes cannot be analysed.

**Step 1.4: Co-registration (≈ 30 s)**
```bash
$PY -m src.preprocessing.coregister --apply
```
* Measures the shift of every scene against a reference scene by phase correlation on stable rock.
* Shifts any scene that is off by more than 0.25 px.

Output: `sites/<site>/outputs/statistics/coregistration.csv`, `coregistration_by_year.csv`.

Check: `residual_px` should be below 0.5 for all rows.

**Step 1.5: Sentinel-1 for M3 (≈ 20 min)**
```bash
$PY -m src.data.sentinel1 --years $ODD $EVEN || true
```
* Downloads Sentinel-1 RTC γ⁰ and converts it to approximate σ⁰ VV composites for the ascending and descending passes.
* A year without both orbit directions is logged and skipped, and **M3 is NOT RUN for that year**. For example, 2022 has no descending pass after the Sentinel-1B failure.

Output: `sites/<site>/data/sentinel1/<year>/co_pol_sar.tif`.

### Phase 2: site adaptation, M2 (Bara Shigri: 2 h 10 min)

**Step 2.1: Pseudo-labels from the even years (≈ 37 min)**
```bash
$PY -m src.training.pseudo_labels --teacher M1_hma_official --years $EVEN \
    --out sites/<site>/data/labels/pseudolabels.hdf5
```
1. M1_hma_official maps every even-year scene.
2. Its probabilities are **calibrated** (isotonic regression).
3. A pixel is labelled glacier if P ≥ 0.95, or background if P ≤ 0.05, **and** this holds in at least 3 training years and 60 % of clear scenes. All other pixels are "unknown" and ignored in training.
4. Empty scenes are skipped.

Output: `pseudolabels.hdf5`, `pseudolabel_stats.json` (Bara Shigri: 36.8 % of pixels ignored).

**Step 2.2: Train M2 (≈ 47 min on the Metal GPU)**
```bash
./train_with_retry.sh sites/<site>/logs/${M2}_train.log --name $M2 \
    --init models/pretrained/glavitu_finetuning_HMA_weights.h5 \
    --train sites/<site>/data/labels/pseudolabels.hdf5 --val data/benchmark/hma_val.hdf5 \
    --epochs 4 --steps 200 --batch 4 --ignore_unlabelled --lr 2e-5 --out models/<site>
grep "TRAINING DONE" sites/<site>/logs/${M2}_train.log
```
* Starts from the official HMA weights and runs 4 epochs × 200 steps at batch size 4 and learning rate 2e-5.
* Unlabelled pixels are ignored.
* The best epoch is chosen by **HMA validation IoU**, which guards against forgetting.
* After a Metal crash it resumes automatically from the last epoch.

Output: `models/<site>/<M2>_weights.h5` (best) and `<M2>_last_weights.h5`, plus the shared run record `experiments/M2/<M2>/{run_config.json,training_log.csv}`.

**Step 2.3: Benchmark and calibration of M2 (≈ 46 min)**
```bash
$PY -m src.validation.benchmark_eval --models $M2 --split test
$PY -m src.validation.calibration --model $M2 --n_tiles 10
```
* Scores M2 on the 57 held-out HMA test tiles. The new row is merged into `experiments/benchmark_eval_test.csv` / `_summary.json`.
* Fits its isotonic calibration.

Output: `models/calibration/<M2>_isotonic.pickle`, `experiments/calibration_<M2>.json`.

Check: the M2 IoU should be at least M1's 0.748. Bara Shigri's M2 got 0.780.

### Phase 3: multi-date ensembles (Bara Shigri: 17 h 50 min, the longest phase)

For each model and year, every clear scene is mapped. The per-pixel **median** of all scenes in the core window (15 Aug–15 Sep) gives one outline per year. Outlier scenes are rejected (|A − median| > max(3 × 1.4826·MAD, 0.5 km²)). Pixels with no clear look are gap-filled from the same year.

```bash
# 3.1 analysis years: 7 models
for m in M0_global M1_hma_official M1_hma_local $M2 M3_hma_sar M1_sarsubset_nosar M1_sarsubset_optonly; do
  $PY -m src.inference.ensemble --model $m --years $ODD
done
# 3.2 sensitivity: full 15 Aug-15 Oct window
for m in M0_global M1_hma_official; do
  $PY -m src.inference.ensemble --model $m --years $ODD --window 08-15 10-15 --tag _fullwindow
done
# 3.3 even years, for the demo only (never enter the statistics)
for m in M0_global M1_hma_official $M2; do $PY -m src.inference.ensemble --model $m --years $EVEN; done
$PY -m src.inference.ensemble --model M3_hma_sar --years <even years that have co_pol_sar.tif>
```

Measured times (Bara Shigri):

| Run | Time | Run | Time |
|---|---|---|---|
| M0_global, odd | 1 h 35 | M0_global full window | 43 min |
| M1_hma_official, odd | 1 h 33 | M1_hma_official full window | 42 min |
| M1_hma_local, odd | 2 h 00 | M0_global, even | 1 h 20 |
| `<M2>`, odd | 1 h 55 | M1_hma_official, even | 44 min |
| M3_hma_sar, odd | 1 h 44 | `<M2>`, even | 1 h 20 |
| M1_sarsubset_nosar, odd | 1 h 41 | M3_hma_sar, even (3 years) | 1 h 01 |
| M1_sarsubset_optonly, odd | 1 h 33 | | |

Output per model and year, in `sites/<site>/experiments/<model>/<year>/`:
* `mask.tif`, `prob_glacier.tif`, `prob_iqr.tif`, `confidence.tif`, `n_valid.tif`, `gap_filled.tif`;
* `outline.gpkg`;
* `summary.json` (area, scenes used, rejected scenes);
* `scene_probs/` (the per-scene cache, which makes re-runs fast).

### Phase 4: change analysis, validation and demo (Bara Shigri: 5 min)

**Step 4.1: Change, patterns and plots for each model (≈ 30 s per model)**
```bash
for m in M0_global M1_hma_official M1_hma_local $M2 M3_hma_sar M1_hma_official_fullwindow M0_global_fullwindow; do
  $PY -m src.change_detection.change --model $m      # area per year, WLS trend, terminus (centerline + box), year of loss
  $PY -m src.change_detection.patterns --model $m    # loss by elevation/slope/aspect/terminus distance, Gi* hotspots, AUC
  $PY -m src.visualization.plots --model $m          # figures
done
```
These use **only the analysis (odd) years** from the config, so even years can never leak into the statistics.

Output: `sites/<site>/outputs/statistics/<model>_{area.csv,area_summary.json,terminus.csv,year_of_loss_km2.json,loss_by_*.csv,susceptibility_model.json}`, `outputs/change_maps/`, `outputs/figures/`, `outputs/polygons/`.

**Step 4.2: Validation against the inventory (≈ 1 min)**
```bash
$PY -m src.validation.site_validation --models M0_global M1_hma_official M1_hma_local $M2 M3_hma_sar \
    M1_sarsubset_nosar M1_sarsubset_optonly M1_hma_official_fullwindow
$PY -m src.validation.aggregate_results
```
* Computes IoU, precision, recall and boundary distance of every year against the RGI outline, and compares with `published_areas`.
* Builds the summary tables.

Output: `site_validation.{csv,json}`, `summary_area_by_year.csv`, `summary_terminus_periods.csv`, `summary.json`.

**Step 4.3: Demo assets (≈ 40 s)**
```bash
$PY -m src.visualization.demo_assets
```
Writes the images, outlines and `demo_data.{json,js}` to `demo/<site>/`, plus a small `demo/<site>/index.html` that redirects to `demo/index.html#<site-with-hyphens>`.

---

## 7. Monitoring, pausing and resuming

```bash
grep "^===" sites/<site>/logs/run.log            # finished steps with start times
tail -f sites/<site>/logs/run.log                # live
pgrep -fl "src\.|train_with_retry"               # what is running now
ls sites/<site>/experiments/<model>/*/scene_probs | wc -l   # scenes done for a model
```

**Estimating the time left.** Count the remaining (model, year-set) ensemble runs in the §6 table and multiply by the per-run time, scaled by your grid size compared with 7.5 M pixels.

**Pausing.** Stop the processes you started, by their PID:
```bash
pkill -f run_site.sh; pkill -f "src\."
```

**Resuming.** Run `./run_site.sh <site>` again. Finished downloads, scene probabilities and training checkpoints are reused, so it quickly skips work already done. A half-written scene is recomputed.

---

## 8. Check the results

**8.1 Area series and trend**
```bash
cat sites/<site>/outputs/statistics/summary_area_by_year.csv
cat sites/<site>/outputs/statistics/${M2}_area_summary.json
```
If the trend's 95 % CI includes zero, report it as **not significant**.

**8.2 Validation.** In `site_validation.csv`, M2's IoU against RGI should be about 0.8 or more.

**8.3 Look at the figures.**
* `sites/<site>/outputs/figures/<M2>_yearly_outlines.png`: the outlines should follow the glacier, including the debris tongue.
* `*_terminus_zoom.png`.
* `*_year_of_loss.png`.

**8.4 Terminus reliability (important on debris-covered glaciers).** Look at `<M2>_terminus.csv` and the terminus zoom figure. If the terminus position jumps by kilometres between years, or stops at a tributary junction, the detector is unreliable for this glacier. **Don't tune it to get a number.** Instead:
1. In `configs/<site>.yaml` set `terminus_reliable: false` and write a `terminus_note`.
2. Re-run only the demo step (40 s):
   ```bash
   GEOAI_SITE=<site> ./.env/bin/python -m src.visualization.demo_assets
   ```
3. In the docs, say "terminus retreat not measurable".

**8.5 Mark gaps honestly.** Write down every NOT RUN item, for example M3 for years without Sentinel-1, or the cross-fit if it is skipped.

---

## 9. Optional: cross-fitted 9-year series

This gives all nine years 2017–2025 from M2 models that never saw the year they map. A twin M2 is trained on the **odd** years and maps the even years.

```bash
./run_crossfit.sh <site> <M2 prefix>          # e.g. ./run_crossfit.sh samudra_tapu M2_st
```

Steps:
1. Odd-year pseudo-labels.
2. Train `<prefix>_oddtrain`.
3. Benchmark and calibration.
4. Ensembles on the even years.
5. Merge into `<prefix>_crossfit`.
6. Change, patterns and plots.

**Time:** Chhota Shigri took 2 h 04 min (≈ 50 min training, 50 min benchmark and calibration, 23 min even-year ensembles). For a Bara-Shigri-size glacier, the measured step times give an estimate of about 3.5–4 h: pseudo-labels ≈ 40 min, training ≈ 50 min, benchmark ≈ 45 min, even-year ensembles ≈ 1 h 20. This has not been run there.

On both glaciers so far it did **not** change the conclusions, so it is optional. Run it if the guide wants every year held out.

---

## 10. Add the glacier to the demo

`demo/index.html` serves every glacier from one page. You need to edit it by hand in two places:

```js
// demo/index.html, around line 149
const SITE_DIRS = {"bara-shigri": "bara_shigri/", "<site-with-hyphens>": "<site>/"};
```
```html
<!-- around line 160: add a switch button -->
<nav class="sites" aria-label="Glacier"> … <a href="#<site-with-hyphens>" data-s="<site-with-hyphens>"><Nice Name></a></nav>
```

Then open the page:
```bash
open "demo/index.html#<site-with-hyphens>"
```
Check:
* the images load;
* the year buttons work;
* the terminus text matches `terminus_reliable`.

**Online demo (Claude artifact "Chhota Shigri GeoAI").** Upload `demo/index.html` together with the new `demo/<site>/` images. You can leave out `demo_data.json`, because the `.js` copy is enough.

---

## 11. Update docs, report, poster and git

| Where | What to add |
|---|---|
| `README.md` | A new section like **16b** (tables, 3 figures, comparison of the glaciers), a limitation, and a link in the multi-site part |
| `docs/results.md` | A new section like **9** (set-up, benchmark, areas, trends, debris, validation, year of loss, NOT RUN) |
| `docs/experiments.md` | An incident entry with the run's start and end time and any problems |
| `docs/test_cases.docx` | Site test cases like TC_21–TC_32; keep the green (D9EAD3) section rows and update the PASS/FAIL count |
| `LaTeX_BE_Synopsis_2025_26/` | A section in `Result.tex`, a test table in `chapter5.tex`, a sentence each in the abstract and conclusion. Compile in Overleaf (no LaTeX on the Mac) |
| Poster | A new figure function in `docs/poster/make_figures.py`, then edit the `.pptx` and export the PDF from Keynote (see `docs/knowledge_base.md` §9) |

**Git.** The `.gitignore` already covers `sites/*/`: large rasters, masks and scene probabilities are skipped, while the configs, CSV/JSON statistics, outlines, figures and logs are kept. Before committing, check what's staged:
```bash
git status --short -uall | awk '{print $2}' | xargs stat -f'%z %N' | sort -rn | head    # nothing near 100 MB
```
Then push on a **new branch**, in topic commits (code, site results, demo, docs, report, poster), as account `r3b1e`, with no co-author lines. See `docs/knowledge_base.md` §9.

---

## 12. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `inventory` finds no glacier | Wrong ID, or `bbox_lonlat` too small | Check the IDs in the GLIMS viewer and enlarge the box |
| `inventory` fails on geometry | Invalid neighbour polygon | Already repaired by `make_valid`; if it still fails, check the bbox |
| A year has 0 scenes | Cloudy season, or glacier outside `mgrs_tile` | Read `selection_<year>.csv`; check the tile; the year is then NOT RUN |
| An ensemble year looks empty or tiny | An empty L1C scene (like Bara Shigri 2024-08-31) | Detected and dropped automatically; check `summary.json` |
| `SIGBUS` / bus error in predict | Metal used for inference | Make sure `GEOAI_DEVICE=cpu` is set (`run_site.sh` sets it) |
| Training stops with a Metal graph error | tensorflow-metal instability | `train_with_retry.sh` resumes by itself; just re-run if the script exits |
| Two trainings at once | Shared GPU | `train_with_retry.sh` waits; don't start training by hand in parallel |
| M3 missing for a year | No Sentinel-1 in both orbits | Expected; mark M3 `<year>` NOT RUN |
| Terminus jumps by km | Debris-covered tongue | Set `terminus_reliable: false` (§8.4); don't tune it |
| Wrong model weights picked | M2 name is a prefix of another model | Use a unique `m2_model` name |
| `git push` very slow or rejected | Rasters or weights staged | Check sizes (§11); don't commit `.tif`, `.hdf5` or `.h5` |

---

## 13. Checklist

- [ ] Shared models, calibrations and the benchmark are present (§1.3)
- [ ] IDs, MGRS tile, UTM zone and bbox collected (§2)
- [ ] `configs/<site>.yaml` written; the load check prints the right site and M2 (§3)
- [ ] At least 25 GB free; Mac on power; `caffeinate` running (§4)
- [ ] `./run_site.sh <site>` finished (`=== … done` in the log) (§5)
- [ ] M2 benchmark IoU ≥ M1 (§6, step 2.3)
- [ ] Area series, trend, validation and figures checked (§8)
- [ ] Terminus reliability decided; config flag set (§8.4)
- [ ] NOT RUN items written down (§8.5)
- [ ] Optional cross-fit decided (§9)
- [ ] Demo `SITE_DIRS` and nav button added and tested (§10)
- [ ] README, results, experiments, test cases, report and poster updated (§11)
- [ ] Committed on a new branch in topic commits and pushed as r3b1e (§11)
