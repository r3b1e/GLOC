# Project knowledge base: Himalayan Glacier GeoAI (Chhota Shigri + Bara Shigri)

This file records what was built in the main working session (29 Sep 2026 – 18 Dec 2026). It covers:
* what was decided and why;
* what the results are;
* where everything lives;
* how to redo each task.

Use it to pick the project up again without re-reading the chat. Times are IST.

To add another glacier, follow `docs/new_glacier_guide.md`.

For the numbers, the source of truth is still `docs/results.md`, `docs/experiments.md` and `README.md`. This file summarises them and points to them.

---

## Contents

1. [Project at a glance](#1-project-at-a-glance)
2. [Ground rules (agreed with the user)](#2-ground-rules-agreed-with-the-user)
3. [Machine, tools and environment](#3-machine-tools-and-environment)
4. [Session timeline](#4-session-timeline)
5. [Key decisions and the reasons](#5-key-decisions-and-the-reasons)
6. [Results cheat sheet: Chhota Shigri](#6-results-cheat-sheet-chhota-shigri)
7. [Results cheat sheet: Bara Shigri](#7-results-cheat-sheet-bara-shigri)
8. [Deliverables and where they are](#8-deliverables-and-where-they-are)
9. [How to redo common tasks](#9-how-to-redo-common-tasks)
10. [Problems met and how they were fixed](#10-problems-met-and-how-they-were-fixed)
11. [NOT RUN items, limitations and next steps](#11-not-run-items-limitations-and-next-steps)
12. [Related sessions](#12-related-sessions)

---

## 1. Project at a glance

* **Goal.** Map glaciers automatically from free satellite data, with **no manual tracing**, and measure change 2017–2025.
* **Main glacier:** Chhota Shigri (Lahaul–Spiti, Himachal Pradesh, ~15 km²).
* **Second glacier:** Bara Shigri, next door (~112 km², heavily debris-covered).
* **Model.** GlaViTU (a transformer encoder plus a residual U-Net, about 10 M parameters, TensorFlow). Inputs are 8 channels:
  * Sentinel-2 L1C TOA bands B2, B3, B4, B8, B11, B12;
  * elevation;
  * slope.
  * M3 adds Sentinel-1 VV.
* **Model ladder:**

  | ID | What it is |
  |---|---|
  | M0_global | Authors' global weights, used as-is |
  | M1_hma_official | Authors' High-Mountain-Asia fine-tune |
  | M1_hma_local | Our reduced local HMA fine-tune (8 epochs × 250 steps on the M4) |
  | M2_cs_selftrain / M2_bs_selftrain | Site adaptation with calibrated **pseudo-labels from the even years**; zero manual labels |
  | M3_hma_sar | Optical + DEM + SAR |
  | M2_cs_oddtrain, M2_cs_crossfit | Cross-fit check on Chhota Shigri (odd-year training; every year predicted by a model that never saw it) |

* **Pipeline.** The steps run in this order:
  1. Planetary Computer / Google public bucket download.
  2. Cloud and snow screening.
  3. Co-registration.
  4. Inference on each clear scene.
  5. A per-year **multi-date median ensemble** (core window 15 Aug–15 Sep).
  6. Isotonic calibration.
  7. Change analysis: area trend (WLS), terminus (centerline + box), year-of-loss, Getis-Ord Gi* hotspots, terrain enrichment.
* **Repository:** `https://github.com/r3b1e/GLOC`. The Bara Shigri work is on branch `bara-shigri-second-glacier` (see §4).

## 2. Ground rules (agreed with the user)

| Rule | Detail |
|---|---|
| Never fabricate | Every number must come from an output file. Anything not run is marked **NOT RUN**. |
| No GEE, no cloud GPU | Data comes from Planetary Computer and public buckets. Everything runs locally on the Mac. |
| Run everything, skip nothing | Unless the user explicitly says to skip something (they did for the Bara Shigri cross-fit). |
| Commits | Commit or push **only when the user asks**. Then: a new branch (not `main`), several topic commits, **no co-author / Claude lines**, and push as GitHub account **r3b1e**. |
| ETAs | The user often asks "how much time left". Give measured, honest estimates. |
| `docs/PROJECT_REPORT.pdf` | Belongs to a different project. Leave it alone. |
| Team repo | Teammates clone it. Keep it small (no rasters or weights) and don't break their setup. |

## 3. Machine, tools and environment

* **Hardware:** Apple M4 (10-core CPU, 10-core GPU), 16 GB unified memory, macOS 26.2, ~70 GB free disk at the start.
* **Python environment:** `./.env` (Python 3.11). Main packages:
  * TensorFlow 2.15.1;
  * tensorflow-metal 1.1.0;
  * lock file `requirements.lock.txt`.
  * GlaViTU commit `8c4eead`.
* **Device rules:**
  * **Inference on CPU** (`GEOAI_DEVICE=cpu`), because Metal raises SIGBUS inside `model.predict`.
  * **Training on Metal**, which is 4.5× faster. Only **one training run at a time**; `train_with_retry.sh` waits for any other run and resumes from the last epoch after a Metal crash.
* **Speed reference:** CPU inference takes about 3.5 min per scene on the Bara Shigri grid (3036 × 2472). The full Bara Shigri run took 23.4 h.
* **Not installed:** LaTeX (so the report is not compiled locally; use Overleaf), LibreOffice, GDAL CLI.
* **Tools that work for checking deliverables:**
  * `pandoc` (read `.docx`);
  * `qlmanage -t` (thumbnails of docx and pdf);
  * Keynote via `osascript` (export pptx → pdf);
  * headless Chrome (demo screenshots).
* **python-pptx and lxml** are not in `./.env`. Use a scratch venv for them.
* **gh CLI** has two accounts:
  * `sunny-periscope`, normally active;
  * `r3b1e`, which owns the repo.

  Switch with `gh auth switch --hostname github.com --user r3b1e`, push, then switch back.

## 4. Session timeline

| Date | What happened |
|---|---|
| 29 Sep | Project brief pasted. System specs checked; full M1 judged too heavy for 16 GB, so a reduced local M1 was chosen. User: no GEE / no cloud GPU. Data download started. |
| 29 Sep – 3 Oct | Pipeline built and run: M0 → M1 → M2 → M3, ablations, analysis. Processing was paused on request three times (30 Sep, 2 Oct, 3 Oct) and resumed each time. User picked **Option A: multi-date ensemble** to fix the snow/debris surface artefact. |
| 8 Oct | User asked for something visual to show the guide. Built the interactive demo (Claude artifact "Chhota Shigri GeoAI", https://claude.ai/artifact/JRrK6YoGzF6Dwgw1QD4Mwb). |
| 9 Oct | Local copy of the demo made: `demo/index.html`. Slow `git push` diagnosed: large rasters were in the commit. Repo cleaned, `.gitignore` extended, commit undone at the user's request ("I will commit myself"). Explained why the series starts in 2017 and uses a 2-year step (§5). Test-case table made as a Word file with a green header (`docs/test_cases.docx`). |
| 10 Oct | Suggested 5–6 code snippets for the report. Wrote plain-language descriptions of every README figure. |
| 11 Oct | Demo extended to **all nine years 2017–2025**. Even years are display-only for M2, since they are its training years. |
| 17 Dec | Asked what remained. Did item 1 (docs) and item 2 (Chhota Shigri cross-fit), then started **Bara Shigri** after a machine-capability check. Multi-site refactor (`GEOAI_SITE`). |
| 17–18 Dec | `./run_site.sh bara_shigri` ran end to end (23.4 h, 17 Dec 23:48 → 18 Dec 23:14). |
| 18 Dec | Bara Shigri cross-fit **skipped by user choice** (reasons in §5). Bara Shigri results added to the demo artifact, Word test cases, README, LaTeX report and poster. Scene-count wording corrected (44 downloaded / 41 in ensembles / 12 co-registration test scenes). |
| 18 Dec | Pushed to the new branch **`bara-shigri-second-glacier`** as r3b1e, in 7 commits, with no co-author lines. `main` untouched; no PR opened yet. |

**The 7 commits on `bara-shigri-second-glacier`:**

| Commit | Subject |
|---|---|
| `747f9c2` | Run the pipeline on any glacier from a site config |
| `86ff5a6` | Add Chhota Shigri odd-year training and cross-fit checks |
| `cda2231` | Add Bara Shigri results (second glacier) |
| `e87df45` | Demo: add Bara Shigri with a glacier switch |
| `937ccf1` | Docs: document the Bara Shigri results |
| `41071c0` | Report: add Bara Shigri chapter, figures and test cases |
| `14685fd` | Poster: add Bara Shigri panel and conclusions |

## 5. Key decisions and the reasons

**Why start in 2017?**
* Sentinel-2 had almost no usable end-of-summer coverage before 2017: 2A launched mid-2015 and 2B arrived in 2017. Even 2017 had only 2–3 usable scenes, which is why it has the widest error bars.
* GlaViTU was trained on Sentinel-2, so going earlier needs Landsat and a separate adaptation step (future work).
* The brief specified 2017–2025.

**Why odd years only for the analysis (a 2-year step)?**
* M2 learns from pseudo-labels made from the **even years (2018/20/22/24)**. Measuring change on those years would be circular (data leakage).
* One year of change (~20–30 m of terminus, ~0.03 km² of area) is close to the measurement error. A 2-year step doubles the signal.
* It also saves compute.
* M0, M1 and M3 never saw the site, so they can map all nine years. The demo shows all nine, with the even years dashed and display-only.

**Why not a 70:30 random split?**
* Neighbouring pixels and scenes from the same year are strongly correlated, so a random split leaks information between training and test.
* A split by year is the honest hold-out.

**Why a multi-date ensemble (Option A)?**
* Single good scenes gave areas about 1 km² apart, because snow-dusted and bare debris margins change the result.
* A per-pixel median over all clear scenes in 15 Aug–15 Sep removes this.
* Late-season scenes (after 15 Sep) under-map by 1.5–4.6 km², so the core window excludes them.

**Why isotonic calibration?**
* GlaViTU's raw softmax stays in about 0.24–0.89.
* Isotonic regression maps it to calibrated probabilities (ECE 0.239 → 0.011). This makes the pseudo-label thresholds and the confidence maps meaningful.

**Why reduced M1 locally?**
* The authors recommend a 24 GB GPU and 64 GB RAM. On 16 GB unified memory, a short fine-tune (≈1.7 % of the official steps) was the feasible option.
* The authors' official M1 weights are also evaluated.

**Why Bara Shigri as the second glacier?**
* It is in the same inventory and the same Sentinel-2 tile, so all models, the benchmark and the calibration can be reused.
* Its long debris-covered tongue is a hard test case.

**Why was the Bara Shigri cross-fit skipped (user decision)?**
* It would only turn 5 held-out years into 9. It would not change any conclusion:
  * the area trend is dominated by how much debris ice each model sees;
  * the terminus problem is the detector, not the training split.
* On Chhota Shigri the cross-fit left every conclusion unchanged.
* It is marked NOT RUN. If the guide asks, it would take about 3.5–4 h, estimated from the measured Bara Shigri step times (an earlier rough estimate in the chat said 8–9 h).

**Why is no terminus reported for Bara Shigri?**
* The centerline detector stalls at a ~310 m mask gap (s = 24.3 km) in 2017 and 2025. With a larger gap tolerance it jumps to detached patches at 30.5–31 km.
* The main tongue actually ends at 29.2–29.4 km in all years.
* This was not tuned to get a number. Instead, `site.terminus_reliable: false` is set in `configs/bara_shigri.yaml`, and the demo hides terminus values for that site.

## 6. Results cheat sheet: Chhota Shigri

**Held-out HMA benchmark (57 tiles), pooled IoU:**

| Model | IoU |
|---|---|
| M0 | 0.678 |
| M1 | 0.748 |
| M1-local | 0.758 |
| **M2** | **0.779** (+0.101 vs M0) |

**Terrain ablation:** optical only 0.676 → optical + DEM 0.824 (**+0.149**) → + SAR 0.808.

**Area (M2, km²):**

| 2017 | 2019 | 2021 | 2023 | 2025 |
|---|---|---|---|---|
| 15.00 ± 1.44 | 15.89 ± 1.41 | 15.38 ± 1.05 | 15.03 ± 1.04 | 14.30 ± 0.89 |

* Every model's trend CI includes zero, so area change is **not detectable**. Published areas are 15.5–15.7 km².

**Terminus retreat 2021–2025:**
* box method 80 m [73–160];
* centerline 110 m [70–130];
* about 20–28 m/yr.
* Every model is above the ±10–14 m error. The poster headline is "70–160 m, seen by all 5 models".

**Where loss happens:**
* 42–43 % of the ice within 250 m of the terminus was lost (6.7× the glacier average);
* slopes over 40° 5.6×;
* 4300–4500 m 4.4–5.1×.

## 7. Results cheat sheet: Bara Shigri

**Set-up:** RGI7 112.36 km²; domain 237.48 km²; grid 3036 × 2472. 44 scenes downloaded, 41 in the yearly ensembles; 2024-08-31 is empty and dropped.

**Benchmark:** M2_bs HMA IoU 0.780 (+0.102, CI 0.066–0.149).

**Areas (km²):**

| Model | 2017 | 2019 | 2021 | 2023 | 2025 | Trend km²/yr [95 % CI] |
|---|---|---|---|---|---|---|
| M0 | 81.3 | 95.8 | 87.9 | 86.8 | 83.4 | −1.96 [−3.18, −0.74] |
| M1 | 92.5 | 100.3 | 96.2 | 95.2 | 91.6 | −1.32 [−2.24, −0.40] |
| M1-local | 97.1 | 106.1 | 102.5 | 101.1 | 96.4 | −1.02 [−2.90, 0.87] |
| **M2_bs** | 98.8 ± 5.1 | 104.5 ± 4.5 | 101.6 ± 7.1 | 100.0 ± 4.2 | 97.3 ± 4.2 | −0.68 [−2.02, 0.67], **n.s.** |
| M3 | 102.0 | 109.8 | 106.8 | 104.9 | 98.2 | −1.31 [−3.32, 0.70] |

**Debris tongue (below 4800 m, 16.8 km² in the 2002 outline):** missed area M0 14.8 km² vs M2 5.0 km². Adaptation recovers 9.8 km² (poster figure).

**DEM effect:** optical + DEM maps +20.6 to +26.1 km² more than optical only; IoU vs RGI rises from 0.66–0.71 to 0.86–0.90.

**Validation vs RGI 2002:**

| Model | IoU | Precision | Recall | Boundary distance |
|---|---|---|---|---|
| M2 | 0.83–0.87 | 0.97–0.98 | 0.85–0.90 | 68–76 m |
| M0 | 0.71–0.80 | — | — | 87–167 m |
| M3 | 0.85–0.89 | — | — | 50–66 m |

**Year of loss (M2):**
* stable 92.79 km², unstable 8.10 km²;
* persistent loss 4.32 km² in total (2025: 2.70).

**Enrichment:** slopes over 40° 6.1×; 4300–4600 m 3–6.6×; 1–2 km behind the terminus 5.9×. AUC 0.94.

**Terminus:** not measurable (see §5).

## 8. Deliverables and where they are

| Deliverable | Location | Notes |
|---|---|---|
| Code | `src/`, `run_pipeline.sh`, `run_site.sh`, `run_crossfit.sh`, `train_with_retry.sh` | Site chosen by `GEOAI_SITE` |
| Configs | `configs/chhota_shigri.yaml`, `configs/bara_shigri.yaml` | Copy the Bara Shigri one to add a glacier |
| Site outputs | Chhota Shigri: `data/`, `experiments/`, `outputs/`. Bara Shigri: `sites/bara_shigri/…` | Large rasters git-ignored |
| Main docs | `README.md` (§16 Chhota Shigri, §16b Bara Shigri), `docs/results.md` (§9 Bara Shigri), `docs/experiments.md` (incident log 1–16), `docs/methodology.md`, `docs/datasets.md` | |
| Demo (local) | `demo/index.html`; `#bara-shigri` switches glacier; `demo/bara_shigri/index.html` redirects | Opens offline by double-click |
| Demo (online) | Claude artifact "Chhota Shigri GeoAI", https://claude.ai/artifact/JRrK6YoGzF6Dwgw1QD4Mwb | Private to owner |
| Test cases | `docs/test_cases.docx` | 32 cases: 24 PASS, 7 FAIL, 1 NOT RUN; green (D9EAD3) section rows |
| Project report | `LaTeX_BE_Synopsis_2025_26/` (`report.tex`; Bara Shigri in `Result.tex` `sec:res-bs`, `chapter5.tex` TC_21–32) | Not compiled locally; `report.pdf` is stale, so compile in Overleaf |
| Poster | `docs/poster/Aavishkar_2026-27_Poster.{pptx,pdf,png}`; `_v2` = teal/coral variant with the "GeoAI" title | Figures from `make_figures.py`; layout in `build_poster.py` |
| Research paper | `docs/paper/` (sn-article template) | Other session, see §12 |

## 9. How to redo common tasks

```bash
# full Chhota Shigri pipeline (hours)
./run_pipeline.sh

# any other glacier, e.g. Bara Shigri (~23 h on the M4)
./run_site.sh bara_shigri

# one step for one site
GEOAI_SITE=bara_shigri ./.env/bin/python -m src.change_detection.change --model M2_bs_selftrain

# cross-fitted 9-year series
./run_crossfit.sh <site> <M2 prefix>

# rebuild demo data and images
./.env/bin/python -m src.visualization.demo_assets
GEOAI_SITE=bara_shigri ./.env/bin/python -m src.visualization.demo_assets

# poster figures (writes docs/poster/fig/*.png)
./.env/bin/python docs/poster/make_figures.py
```

**Poster PDF.** Export from Keynote, as the original was. From the shell:

```applescript
tell application "Keynote"
  set d to open POSIX file "/abs/path/Aavishkar_2026-27_Poster.pptx"
  export d to POSIX file "/abs/path/out.pdf" as PDF
  close d saving no
end tell
```

Make the 5905 px PNG with `qlmanage -t -s 5905 -o . out.pdf`.

**Adding a glacier:**
1. Copy `configs/bara_shigri.yaml`.
2. Change the `site` block (RGI 6/7 and GLIMS ids, display name, `m2_model`, published areas) and `inventories.bbox_lonlat` (glacier + 2.5 km buffer + neighbours).
3. Set `terminus_reliable: false` if the snout is debris-covered and the detector is unstable.

**Pushing (only when asked):**
```bash
git switch -c <new-branch>
git add <topic files> && git commit -m "..."     # several topic commits, no co-author lines
gh auth switch --hostname github.com --user r3b1e
git push -u origin <new-branch>
gh auth switch --hostname github.com --user sunny-periscope
```

## 10. Problems met and how they were fixed

The full list is in `docs/experiments.md` (incidents 1–16). The most useful ones to remember:

**Data and inputs**
* **Planetary Computer has no L1C.** L1C TOA comes from the Google public bucket, to match the model's training domain.
* **Benchmark HDF5 shards were corrupted** when workers were killed. Replaced by atomic per-tile files.
* **Sentinel-1:** only RTC γ⁰ is available without SNAP; it is converted to approximate σ⁰. M3 2022 for Bara Shigri is NOT RUN (no descending pass).
* **Empty scene 2024-08-31:** detected and dropped automatically.
* **Invalid RGI neighbour polygon (Bara Shigri):** repaired with `make_valid`; Chhota Shigri is unchanged.

**Runtime**
* **Metal SIGBUS in predict:** inference moved to CPU.
* **Metal graph errors during training:** `train_with_retry.sh` resumes from the last epoch.
* **Two trainings on one GPU:** now serialised.

**Analysis**
* **Year mixing after the even-year demo runs:** change, patterns, plots and validation now use only the analysis years from the config.
* **Weight name collision (`M2_cs` vs `M2_cs_oddtrain`):** weights resolved by exact name first.
* **Box-method bug:** inverted sign and 400 m width; fixed.

**Bara Shigri demo**
* **Hard-coded "terminus retreat" texts** would have been false for Bara Shigri; they are now conditional on `terminus_reliable`.
* **Zoom strip centred mid-trunk:** now centred on the median terminus position.

**Documents**
* **`.docx` validation failure:** `<w:shd>` must come right after `<w:tcBorders>` in `tcPr`.

**Git**
* **Slow `git push` (Oct):** rasters and weights had been committed. Repo cleaned and `.gitignore` extended; `sites/*/` rules mirror the top-level ones.

## 11. NOT RUN items, limitations and next steps

**NOT RUN**
* Bara Shigri cross-fit (user choice; estimated 3.5–4 h).
* M3 2022 for Bara Shigri (no Sentinel-1 descending pass).
* `gee/` Earth Engine ports.

**Limitations**
* No independent field / DGPS outlines; validation is the HMA benchmark plus RGI 2002.
* Area change is below detection on both glaciers.
* The terminus can't be measured on debris-covered snouts.
* M1-local is a reduced fine-tune.

**Next steps**
* Open a PR from `bara-shigri-second-glacier` to `main`.
* Compile the report in Overleaf.
* Possible extensions:
  * a debris-aware terminus method;
  * Landsat for pre-2017 years;
  * glacial-lake mapping and GLOF risk scoring;
  * a live monitoring dashboard;
  * more glaciers through new configs.

## 12. Related sessions

Separate chats on the same repo:

* **2–8 Dec (poster session):**
  * poster designed for Aavishkar 2026–27, then imported into Canva for teammates;
  * colour palette redone, giving the `_v2` teal/coral variant;
  * title simplified at the guide's request;
  * pushed in several commits as r3b1e with no co-author;
  * the Aavishkar guidelines deck was removed from the repo and git-ignored.
* **5 Oct – 17 Dec (explanation and paper session):** explanations of the GlaViTU architecture (ASD-STE100 style and "as for a 10-year-old"), pseudo-labels, isotonic calibration, snow vs ice, co-registration, error sources and preprocessing. It also produced:
  * advanced tables for the paper;
  * a research paper in the sn-article LaTeX template;
  * synopsis fixes (keywords, at most 1–2 citations at a time, an intro paragraph under each chapter, test summaries as paragraphs);
  * the resume update;
  * the choice of the next glacier.
