# Results

All numbers are produced by the pipeline (sources in brackets) and refer to the final run of
2026-10-03, after the minimum-observation fix (docs/experiments.md, incident 9). Areas are in km²,
inside the fixed analysis domain. The primary model, **M2_cs_selftrain**, was chosen by a rule
fixed independently of the Chhota Shigri results: the best held-out HMA test IoU.

## 1. Benchmark (held-out HMA tiles) — transfer learning works

[experiments/benchmark_eval_test_summary.json, *_pairwise.json]

| Model | Pooled IoU | Precision | Recall | Boundary F1 | ΔIoU vs M0 [95 % CI] |
|---|---|---|---|---|---|
| M0 global | 0.678 | 0.898 | 0.735 | 0.266 | — |
| M1 official | 0.748 | 0.905 | 0.811 | 0.321 | +0.070 [+0.040, +0.107] |
| M1-local | 0.758 | 0.886 | 0.841 | 0.335 | +0.081 [+0.047, +0.125] |
| **M2** | **0.779** | 0.882 | 0.870 | **0.381** | +0.101 [+0.064, +0.148] |

M1-local vs M1-official: +0.011 [−0.001, +0.024], not significant. M2 vs M1-official: +0.031
[+0.019, +0.046]. The M2 gain is partly from extra HMA replay; M2 shows no forgetting.

## 2. Input ablation (22 SAR-bearing HMA test tiles, equal budgets)

[experiments/benchmark_eval_test_sar_summary.json, *_pairwise.json]

| Inputs | IoU | Recall | Boundary F1 |
|---|---|---|---|
| optical | 0.676 | 0.729 | 0.327 |
| optical + DEM | **0.824** | 0.889 | 0.383 |
| optical + DEM + SAR | 0.808 | 0.874 | 0.350 |

* DEM: **+0.149 [+0.078, +0.241]**.
* SAR: −0.016 [−0.029, −0.008] (short budget, randomly initialised SAR branch).

## 3. Chhota Shigri glacier area (multi-date ensembles, 15 Aug–15 Sep)

[outputs/statistics/summary_area_by_year.csv, M2_cs_selftrain_area.csv]

| Year | Scenes | M0 | M1-off | M1-local | **M2** (± σ) | M3 | Cross-model range |
|---|---|---|---|---|---|---|---|
| 2017 | 2 | 13.19 | 14.16 | 14.42 | **15.00 ± 1.44** | 14.38 | 1.80 |
| 2019 | 2 | 14.47 | 14.81 | 15.43 | **15.89 ± 1.41** | 16.05 | 1.59 |
| 2021 | 2 | 14.70 | 14.78 | 15.24 | **15.38 ± 1.05** | 15.72 | 1.03 |
| 2023 | 6 | 14.44 | 14.46 | 15.26 | **15.03 ± 1.04** | 15.53 | 1.09 |
| 2025 | 2 | 13.42 | 13.79 | 14.10 | **14.30 ± 0.89** | 13.96 | 0.88 |

* **M2 σ components for 2023:** delineation buffer 0.41, calibrated-threshold sensitivity 0.88
  (systematic), surface conditions between scenes 0.38.
* **Published values:** 15.7 km² (c. 2003, Wagnon et al. 2007) and 15.5 km² (2002–2019, Mandal
  et al. 2020). The site-adapted models (M2, M3, M1-local: 14.3–16.1 km²) agree with them better
  than M0 does.

**Area change: not statistically detectable for 2017–2025.**

| Model | WLS trend (km² a⁻¹) | 95 % CI |
|---|---|---|
| M0 | −0.089 | [−0.456, +0.277] |
| M1-official | −0.180 | [−0.384, +0.024] |
| M1-local | −0.024 | [−0.317, +0.269] |
| M2 | −0.159 | [−0.402, +0.084] |
| M3 | −0.114 | [−0.611, +0.382] |

* Every CI includes zero.
* **M2, 2021 → 2025:** −1.08 ± 0.73 km², not significant at 2σ.
* The long-term published loss (1.48 ± 0.57 km² over 1962–2012, ≈ 0.03 km² a⁻¹) implies about
  0.25 km² over 8 years, well below the per-epoch uncertainty. The apparent 2017 → 2019 increase
  seen in all models comes from the weak 2017 epoch (2 scenes, Sentinel-2A era, 3.4 km² of the
  domain observed only once), not from glacier growth.

## 4. Terminus retreat — detected consistently

[outputs/statistics/summary_terminus_periods.csv, <model>_terminus.csv]

| Period | Box method, median [min, max] over 5 models | Centerline, median [min, max] | All models retreat? |
|---|---|---|---|
| 2021–2023 | 5 m [−14, 12] | 0 m [0, 40] | no (within ±14 m noise) |
| 2023–2025 | 80 m [67, 148] | 100 m [70, 110] | yes |
| **2021–2025** | **80 m [73, 160] ≈ 20 m a⁻¹** | **110 m [70, 130] ≈ 28 m a⁻¹** | **yes** |
| 2019–2025 | 190 m [33, 326] | 230 m [20, 350] | yes |
| 2017–2025 | 127 m [17, 498] | 150 m [10, 460] | yes (weak baseline) |

* Measurement σ per epoch is ≈ 10–14 m (pixel plus co-registration).
* Terminus *position* differs between models by up to about 800 m on the debris-covered snout,
  so only *changes* are interpreted. The box is 2 km × 159 m (half the tongue width).
* **M2 alone, 2021 → 2025:** 110 m (centerline), 74 m (box).
* For context, the literature reports about 800 m in 1988–2003 (≈ 53 m a⁻¹) and 800–850 m in
  1972–2009.
* **Caveat:** the 2025 scenes are both August, while 2023 includes September.

## 5. Year-of-loss (M2)

[outputs/change_maps/M2_cs_selftrain_year_of_loss.tif, M2_cs_selftrain_year_of_loss_km2.json]

| Class | km² |
|---|---|
| glacier in all epochs | 13.78 |
| lost by 2019 / 2021 / 2023 / 2025 (persistent) | 0.27 / 0.11 / 0.14 / 0.43 (Σ 0.94) |
| unstable (lost and re-appeared) | 1.74 |
| gained (non-glacier in 2017, glacier from Y) | 0.24 |

The unstable class is larger than the persistent loss, a direct measure of surface-condition
flicker on the margins. Every model has 1.4–2.1 km² of unstable pixels.

## 6. Spatial pattern of loss (M2, baseline 2017 glacier)

[outputs/statistics/M2_cs_selftrain_loss_by_*.csv, *_susceptibility_model.json, figures]

| Factor | Pattern (loss fraction; enrichment = share of loss ÷ share of glacier) |
|---|---|
| **Distance to terminus** | 0–250 m: 42 % (6.7×); 250 m–1 km: 22 % (3.4–3.5×); 1–2 km: 13 % (2.0×); > 2 km: ≈ 6 % (0.9–1.0×) |
| **Elevation** | 4300–4500 m (tongue): 28–33 % (4.4–5.1×). Minimum at 4900–5200 m (2–3 %). Moderate again at 5200–5700 m (7–12 %, 1.1–1.8×), on steep accumulation-basin margins. The 5700–5800 m band (55 %, 0.06 km²) is a gap-fill artefact in 2017. |
| **Slope** | > 40°: 36 % (5.6×); 30–40°: 14 % (2.2×); 0–5°: 1.4 % (0.2×) |
| **Aspect** | N 17 % (2.7×), NE 12 % (1.9×), S/SW/W 4–5 % (0.7×). Confounded: the tongue faces north. |

* **Getis-Ord Gi\* hotspots** (100 m cells, z > 1.96; figure `M2_cs_selftrain_hotspots.png`):
  significant clusters at (i) the snout and lowest ~1 km of the tongue, (ii) the tip of the
  north-western arm, and (iii) the margins of the eastern tributary basin. Cluster (iii) partly
  coincides with unstable (snow-affected) pixels. The interior tongue and the main accumulation
  basin are cold spots.
* The susceptibility map is a thin high-probability ring along the margins, which reflects the
  dominant distance-to-margin term.
* **Retreat susceptibility** (logistic, standardised β):
  * distance to margin −6.94 (near-tautological),
  * slope +0.47,
  * elevation −0.40,
  * cos(aspect) +0.29 (north-facing),
  * distance to terminus −0.25,
  * sin(aspect) +0.14.
  * Spatial-block CV AUC 0.94. It is descriptive only. Pixel-level CIs are overconfident because
    of spatial autocorrelation.

**Interpretation:** loss is dominated by frontal retreat of the low, north-facing, partly
debris-covered tongue and by thinning or retreat of steep lateral margins. The interior
accumulation area at 4900–5200 m is the most stable.

## 7. Site validation summary

[outputs/statistics/site_validation.csv/.json]

| Model | IoU vs RGI 2002 | Upper-zone recall | Boundary distance | Consecutive IoU | Unstable km² |
|---|---|---|---|---|---|
| optical only | 0.749 | 0.814 | 83 m | 0.882 | 1.71 |
| M0 | 0.799 | 0.840 | 71 m | 0.900 | 1.74 |
| M1-official | 0.816 | 0.833 | 61 m | 0.917 | 1.54 |
| M1-local | 0.836 | 0.852 | 43 m | 0.924 | 1.43 |
| M2 | 0.838 | 0.860 | 48 m | 0.919 | 1.74 |
| M3 | 0.837 | 0.885 | 46 m | 0.903 | 2.10 |
| M1-off, full window | 0.778 | 0.772 | 68 m | 0.882 | 1.57 |

No model has a significant area gain between consecutive epochs. Most show one apparent terminus
"advance" (2017 → 2019), which comes from the weak 2017 epoch.

## 7b. Even years (display only, not independent)

[experiments/<model>/<year>/summary.json] Area in km² (number of ensemble scenes). These are M2's
pseudo-label years, shown in the demo for continuity; they are not used in any statistic above.

| Model | 2018 | 2020 | 2022 | 2024 |
|---|---|---|---|---|
| M0 | 13.42 (3) | 15.15 (3) | 13.96 (3) | 13.32 (2) |
| M1-official | 13.96 (3) | 14.54 (4) | 14.41 (4) | 13.95 (2) |
| M2 | 14.76 (3) | 15.11 (4) | 14.96 (4) | 14.69 (2) |
| M3 | 14.83 (2) | 15.62 (4) | NOT RUN | 14.29 (2) |

M2 terminus along the centerline relative to 2017 (positive = retreat): 2018 +110 m, 2020 +30 m,
2022 +140 m, 2024 +50 m. The year-to-year jumps of about 100 m are the same debris-covered-snout
uncertainty seen in the odd years; the trend claim rests on the odd-year 2021→2025 result.

## 7c. Cross-fitted annual series 2017–2025 (all years held out)

[outputs/statistics/M2_cs_crossfit_*; method: docs/methodology.md section 11] Odd years from M2
(trained on even years), even years from its twin M2_cs_oddtrain (identical recipe, trained on odd
years). The twin is as accurate as M2 on the held-out HMA test tiles: IoU 0.778 vs 0.779 (vs M0
+0.101, 95 % CI 0.064–0.147). Odd-year values are identical to the M2 series above.

| Year | Model | Images | Area km² (±1σ) | Terminus vs 2017 (centerline) |
|---|---|---|---|---|
| 2017 | M2 | 2 | 15.00 ± 1.44 | baseline |
| 2018 | M2-odd | 3 | 14.82 ± 0.81 | +40 m |
| 2019 | M2 | 2 | 15.89 ± 1.41 | −210 m |
| 2020 | M2-odd | 4 | 15.36 ± 0.81 | −20 m |
| 2021 | M2 | 2 | 15.38 ± 1.05 | +30 m |
| 2022 | M2-odd | 4 | 15.02 ± 0.69 | +70 m |
| 2023 | M2 | 6 | 15.03 ± 1.05 | +30 m |
| 2024 | M2-odd | 2 | 14.78 ± 0.87 | +10 m |
| 2025 | M2 | 2 | 14.30 ± 0.89 | +140 m |

(positive terminus = retreat)

* **Area trend (WLS, 9 epochs):** −0.095 km²/yr (95 % CI −0.217 to +0.027), −0.63 %/yr of mean
  area. The odd-only series gives −0.159 km²/yr (CI −0.402 to +0.084). The extra years halve the
  confidence interval, but the trend is still **not significant** at 95 %.
* **From 2019 on, the area declines in every period except two flat steps (2020→2021, 2022→2023):**
  15.89 → 15.36 → 15.38 → 15.02 → 15.03 → 14.78 → 14.30 km². 2019 itself is high because of snow
  (see the odd-year discussion above).
* **Persistent loss (year-of-loss):** 0.94 km² in total, the same as the odd-only series (0.94 km²),
  of which 0.40 km² was lost by 2025. Unstable (flickering) pixels rise from 1.74 to 2.06 km²,
  because more epochs give more chances to flicker.
* **Terminus:** the 2025 retreat (+140 m) is the same. The even years sit between their
  neighbours (+40, −20, +70, +10 m), apart from the known 2019 artefact.
* **Caveat:** consecutive years come from two different models, so part of each year-to-year step
  can be a model difference. The odd-only M2 series remains the primary result.

## 8. Answers to the research questions

| Question | Answer (evidence) |
|---|---|
| Transfer + fine-tuning gives automatic delineation without tracing? | **Yes.** All outlines are automatic. HMA IoU 0.75–0.78. Inventory agreement 0.84 IoU. |
| Q1 Does HMA fine-tuning help? | **Yes**, +0.07–0.08 IoU, significant. |
| Q2 Does site adaptation help? | **Partly.** No forgetting (HMA IoU 0.779), better agreement with inventory and published area than M0/M1-official. A site-specific accuracy gain can't be proven without independent contemporaneous labels. |
| Q3 Does the DEM help? | **Strongly**: +0.149 IoU. |
| Q4 Does SAR help? | **Not at this budget** (−0.016). Exploratory on Chhota Shigri, with approximate σ⁰. |
| Q5 Does confidence-aware pseudo-labelling work? | **Yes, after calibration.** Raw thresholds yield 0 labels; calibrated ones yield 1.17 M labelled pixels with changing margins excluded. |
| Q6 Can the automated boundaries quantify retreat? | **Terminus: yes** for 2021–2025 (70–160 m, all models). **Area: not for 2017–2025** at the achievable ±0.9–1.4 km² per epoch. |

## 9. Second glacier: Bara Shigri (same procedure, run 2026-12-18)

Same code, same parameters, same models (`configs/bara_shigri.yaml`, `./run_site.sh bara_shigri`).
Only the glacier and the site-adapted model (`M2_bs_selftrain`) change. Outputs are in
`sites/bara_shigri/outputs/`, the demo in `demo/bara_shigri/index.html`.

**Set-up.** RGI 7.0 outline 112.36 km² (2002-08-02). Counting domain 237.48 km², grid 3036 × 2472 px
(10 m). 44 Sentinel-2 L1C scenes passed screening and were downloaded for 2017–2025, 41 of them are listed for the
yearly ensembles; one (2024-08-31) is empty and is dropped
automatically. Sentinel-1 composites for every year except 2022 (no descending pass), so **M3 2022 is
NOT RUN**. Pseudo-labels from 15 even-year scenes (36.8 % of domain pixels ignored). M2_bs_selftrain
trained without interruption (≈ 47 min).

**Benchmark (no forgetting).** M2_bs_selftrain keeps HMA test IoU 0.780 (+0.102 vs M0, paired
bootstrap 95 % CI 0.066–0.149), the same as M2_cs_selftrain (0.779).

### 9.1 Debris cover is the main difficulty

Bara Shigri's lower trunk is covered by rock debris. In 2017, M0 misses 32.0 km² of the 2002 outline,
14.8 of the 16.8 km² below 4800 m, i.e. almost the whole debris tongue. M2_bs_selftrain misses
15.3 km², and only 5.0 of 16.8 km² below 4800 m. What M2 still misses is the lowest part of the tongue
and narrow strips along the trunk. Part of that may be real change since 2002, but optical imagery
cannot separate it from debris-covered ice, so it isn't claimed as loss.
Figure: `sites/bara_shigri/outputs/figures/debris_M0_vs_M2_2017.png` (diagnostic figure, written after the
run from the 2017 M0 and M2 masks).

**Terrain input, on a real debris-covered glacier.** The two ablation models were trained on the same
subset with the same budget. The only difference is the DEM input.

| Year | Optical only (km²) | Optical + terrain (km²) | Difference |
|---|---|---|---|
| 2017 | 80.1 | 100.8 | +20.6 |
| 2019 | 83.5 | 109.6 | +26.1 |
| 2021 | 80.3 | 106.0 | +25.7 |
| 2023 | 78.6 | 103.8 | +25.2 |
| 2025 | 75.2 | 100.0 | +24.8 |

IoU against the 2002 outline is 0.66–0.71 for optical only and 0.86–0.90 for optical + terrain. This
is the same direction as the benchmark ablation (+0.149 IoU, section 2), but much larger here because
of the debris tongue.

### 9.2 Glacier area (analysis years, 15 Aug–15 Sep ensembles)

| Year | M0 | M1 | M1-local | **M2_bs** (± σ) | M3 | images (M2) |
|---|---|---|---|---|---|---|
| 2017 | 81.3 | 92.5 | 97.1 | **98.8 ± 5.1** | 102.0 | 2 |
| 2019 | 95.8 | 100.3 | 106.1 | **104.5 ± 4.5** | 109.8 | 1 |
| 2021 | 87.9 | 96.2 | 102.5 | **101.6 ± 7.1** | 106.8 | 3 |
| 2023 | 86.8 | 95.2 | 101.1 | **100.0 ± 4.2** | 104.9 | 4 |
| 2025 | 83.4 | 91.6 | 96.4 | **97.3 ± 4.2** | 98.2 | 2 |

Even years (M2 training years, display only): 2018 98.4, 2020 103.6, 2022 100.8, 2024 99.0 km².

**Structural uncertainty.** The spread between models is 14–21 km² per year, against ≈ 1 km² on Chhota
Shigri. It comes almost entirely from how much debris-covered ice each model sees.

**WLS area trend 2017–2025 (km²/yr, 95 % CI):**

| Model | Trend | 95 % CI |
|---|---|---|
| M0 | −1.96 | −3.18 to −0.74 |
| M1 | −1.32 | −2.24 to −0.40 |
| M1-local | −1.02 | −2.90 to +0.87 |
| **M2_bs** | **−0.68** | **−2.02 to +0.67** |
| M3 | −1.31 | −3.32 to +0.70 |

Only M0 and M1 are significant. They are the two models that miss the most debris ice, so their trend
mixes real change with year-to-year differences in debris detection. The primary model (M2) and the
other debris-capable models are **not significant**. **No significant area change is claimed for
2017–2025.**

**Season sensitivity (Aug–Oct window, M0 and M1).** Adding late-season images lowers the area by up to
12 km² (M0 2021: 76.0 vs 87.9 km²). This supports the 15 Aug–15 Sep core window.

### 9.3 Validation against the 2002 inventory (not contemporaneous)

| Model | IoU | Precision | Recall | Mean boundary distance |
|---|---|---|---|---|
| M0 | 0.71–0.80 | 0.97–0.99 | 0.72–0.83 | 87–167 m |
| M1 | 0.79–0.85 | 0.97–0.99 | 0.80–0.87 | 89–124 m |
| **M2_bs** | **0.83–0.87** | **0.97–0.98** | **0.85–0.90** | **68–76 m** |
| M3 | 0.85–0.89 | 0.95–0.99 | 0.86–0.93 | 50–66 m |

Precision stays high for all models, so they rarely map ice outside the 2002 outline. The differences
are in recall, i.e. the debris tongue. The outline is 15–23 years older than the images, so part of
the missed area may be real loss.

### 9.4 Terminus: NOT reliable on this glacier, not reported

The automatic terminus is the first point where the mask has a gap longer than 100 m along the flow
line. On Chhota Shigri this is stable. On Bara Shigri it is not:

* In 2017 and 2025 there is a ~310–320 m break in the mask at s = 24.3 km, at a tributary junction
  where the flow line runs close to the trunk margin. The detector stops there, which gives false
  "changes" of about 5 km.
* Larger tolerances (≥ 500 m) bridge that break. They then also jump onto small detached patches at
  s = 30.5–31.0 km, which are mapped in 2018, 2020, 2022, 2024 and 2025 and lie 300–840 m beyond the
  main tongue. That gives false advances of 1–1.7 km.
* The box method fails too: its box (last 2 km of the flow line) lies mostly beyond the mapped tongue.
* With these gaps understood, **the main tongue ends at s = 29.2–29.4 km in all nine years.** So no
  snout change larger than about 100 m can be measured here. That is below this method's resolution
  on this glacier, not a measured "no retreat".

The same instability affects all models (M0: 14.5–18.8 km, M1: 23.0–24.3 km). Terminus retreat is
therefore **not reported for Bara Shigri** (`site.terminus_reliable: false` in the config). The
`*_terminus.csv` files are kept for transparency but must not be read as retreat. The demo shows no
terminus distances for this site. A terminus method for debris-covered tongues (e.g. connected-trunk
or flow-line-buffer based) is future work.

### 9.5 Year of loss and pattern (M2_bs, baseline 2017)

* Glacier in all five analysis years: 92.79 km². Unstable (lost, then mapped again): 8.10 km². That is
  large compared with the persistent loss, so most year-to-year differences are detection noise
  (debris, snow).
* Persistent loss by first year of loss: 2019 0.45, 2021 0.46, 2023 0.71, 2025 2.70 km². "Lost by 2025"
  rests on a single epoch, so it isn't confirmed by a later year.
* Loss is concentrated on steep slopes (> 40°: 6.1× the glacier average) and at 4300–4600 m on the
  lower tongue (3–6.6×). The 1–2 km reach behind the terminus is 5.9× the average. This is descriptive
  (spatial-block CV AUC 0.94); `dist_margin` is near-tautological.

### 9.6 What transfers to a second glacier

| Question | Bara Shigri answer |
|---|---|
| Automatic delineation, no tracing? | **Yes.** Same code and parameters. M2 IoU 0.83–0.87 against the 2002 outline. |
| Does site adaptation help? | **Yes, mainly on debris**: +16.8 km² of the 2002 outline recovered vs M0 (2017: 97.2 vs 80.4 km² mapped inside it), with HMA IoU kept at 0.780. |
| Does the DEM help? | **Strongly**: +20–26 km² of debris-covered ice. |
| Does SAR help? | **Possibly on debris**: M3 maps the largest areas and is among the closest to the 2002 boundary (50–66 m; optical + terrain alone: 44–66 m). The HMA benchmark shows no gain, and there are no contemporaneous labels, so it is not proven. |
| Area change 2017–2025? | **Not significant** for the primary model. |
| Terminus retreat? | **Not measurable** with this method on this debris-covered tongue (no change > ~100 m detectable). |

**NOT RUN for Bara Shigri:** M3 2022 (no Sentinel-1 descending pass); the cross-fitted series
(`./run_crossfit.sh bara_shigri M2_bs`, not started); independent ground truth (none available, as for
Chhota Shigri).
