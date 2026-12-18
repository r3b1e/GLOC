"""Figures for the Aavishkar 2026-27 poster.

Every number is read from the pipeline outputs (outputs/statistics, experiments, demo/demo_data.json).
Run from the repository root:  ./.env/bin/python docs/poster/make_figures.py
"""
import csv
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "fig"
OUT.mkdir(exist_ok=True)
STATS = ROOT / "outputs" / "statistics"

# Palette: deep spruce, glacier teal, meltwater mint, coral accent, neutral grey.
# Teal and coral are validated for colour-blind separation (dataviz validator, light surface).
NAVY, TEAL, CYAN, AMBER, GREY, RED, INK = "#0B3C40", "#0A9396", "#94D2BD", "#E4572E", "#9AA5A6", "#E4572E", "#14282B"
CM = 1 / 2.54
FS = 21  # chart text, pt at print size

for f in ("Arial.ttf", "Arial Bold.ttf"):
    p = Path("/System/Library/Fonts/Supplemental") / f
    if p.exists():
        font_manager.fontManager.addfont(str(p))
plt.rcParams.update({
    "font.family": "Arial", "font.size": FS, "axes.edgecolor": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 1.4, "xtick.major.width": 1.4, "ytick.major.width": 1.4,
})


def rows(name):
    with open(STATS / name) as fh:
        return list(csv.DictReader(fh))


def save(fig, name, dpi=300):
    fig.savefig(OUT / name, dpi=dpi, facecolor="white")
    plt.close(fig)
    print("wrote", name)


def subpaths(d):
    for sp in d.split("M")[1:]:
        pts = [tuple(map(float, p.split(","))) for p in re.findall(r"[-\d.]+,[-\d.]+", sp)]
        if len(pts) > 2:
            pts.append(pts[0])
            yield zip(*pts)


demo = json.loads((ROOT / "demo" / "demo_data.json").read_text())
bench = json.loads((ROOT / "experiments" / "benchmark_eval_test_summary.json").read_text())
sar = json.loads((ROOT / "experiments" / "benchmark_eval_test_sar_summary.json").read_text())
sar_pair = json.loads((ROOT / "experiments" / "benchmark_eval_test_sar_pairwise.json").read_text())

W, H = 15.7 * CM, 8.9 * CM  # chart cell


# 1. benchmark IoU ---------------------------------------------------------------------------
def fig_benchmark():
    keys = ["M0_global", "M1_hma_official", "M1_hma_local", "M2_cs_selftrain"]
    labels = ["M0\nglobal", "M1\nregional", "M1-local\nre-run", "M2\nadapted"]
    vals = [bench[k]["pooled_iou"] for k in keys]
    fig, ax = plt.subplots(figsize=(W, H), constrained_layout=True)
    bars = ax.bar(labels, vals, color=[GREY, GREY, GREY, TEAL], width=0.66)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.3f}", ha="center", va="bottom",
                fontsize=FS + 3, fontweight="bold", color=INK)
    ax.set_ylim(0.60, 0.82)
    ax.set_yticks([0.60, 0.65, 0.70, 0.75, 0.80])
    ax.set_ylabel("Pooled IoU")
    ax.tick_params(axis="x", length=0, labelsize=FS - 2)
    save(fig, "benchmark.png")


# 2. input ablation --------------------------------------------------------------------------
def fig_ablation():
    keys = ["M1_sarsubset_optonly", "M1_sarsubset_nosar", "M3_hma_sar"]
    labels = ["Optical\nonly", "Optical\n+ DEM", "Optical + DEM\n+ SAR"]
    vals = [sar[k]["pooled_iou"] for k in keys]
    fig, ax = plt.subplots(figsize=(W, H), constrained_layout=True)
    bars = ax.bar(labels, vals, color=[GREY, TEAL, CYAN], width=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.3f}", ha="center", va="bottom",
                fontsize=FS + 3, fontweight="bold", color=INK)
    ax.annotate("", xy=(0.68, vals[1] - 0.055), xytext=(0, vals[0] + 0.035),
                arrowprops=dict(arrowstyle="-|>", color=AMBER, lw=3.5, connectionstyle="arc3,rad=-0.25"))
    delta = sar_pair["M1_sarsubset_nosar - M1_sarsubset_optonly"]["delta"]
    ax.text(-0.36, 0.835, f"+{delta:.3f} IoU\nfrom terrain", color=INK, fontsize=FS - 1,
            fontweight="bold", ha="left", va="center")
    ax.set_ylim(0.60, 0.87)
    ax.set_yticks([0.60, 0.70, 0.80])
    ax.set_ylabel("Pooled IoU")
    ax.tick_params(axis="x", length=0, labelsize=FS - 2)
    save(fig, "ablation.png")


# 3. terminus retreat 2021-2025 per model -----------------------------------------------------
def fig_terminus():
    r = next(x for x in rows("summary_terminus_periods.csv") if x["period"] == "2021-2025")
    models = [("M0_global", "M0"), ("M1_hma_official", "M1"), ("M1_hma_local", "M1-local"),
              ("M2_cs_selftrain", "M2"), ("M3_hma_sar", "M3")]
    sig = float(r["sigma_measurement_m"])
    fig, ax = plt.subplots(figsize=(W, H), constrained_layout=True)
    ax.axvspan(0, sig, color="#E6ECEC", zorder=0)
    ax.text(sig + 3, -0.55, f"grey band = ±{sig:.0f} m measurement noise", ha="left", va="center", fontsize=FS - 4, color="#5A6B6E")
    for i, (k, lab) in enumerate(models):
        y = len(models) - 1 - i
        c, b = float(r[f"{k}_centerline_m"]), float(r[f"{k}_box_m"])
        ax.plot([c, b], [y, y], color="#C9D3D3", lw=5, zorder=1, solid_capstyle="round")
        ax.scatter(c, y, s=330, color=TEAL, zorder=3)
        ax.scatter(b, y, s=300, color=AMBER, marker="D", zorder=3)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([m[1] for m in models][::-1])
    ax.set_xlim(0, 175)
    ax.set_ylim(-0.85, 5.3)
    ax.set_xlabel("Terminus retreat 2021–2025 (m)")
    ax.tick_params(axis="y", length=0)
    ax.legend(handles=[Line2D([], [], marker="o", color="w", markerfacecolor=TEAL, markersize=15, label="Centerline"),
                       Line2D([], [], marker="D", color="w", markerfacecolor=AMBER, markersize=14, label="Box method")],
              loc="upper center", ncol=2, frameon=False, fontsize=FS - 3, handletextpad=0.1, borderaxespad=0.0, columnspacing=1.2)
    save(fig, "terminus.png")


# 4. area time series -------------------------------------------------------------------------
def fig_area():
    rs = rows("summary_area_by_year.csv")
    yrs = [int(x["year"]) for x in rs]
    fig, ax = plt.subplots(figsize=(W, H), constrained_layout=True)
    ax.axhspan(15.5, 15.7, color="#FBDDD3", zorder=0)
    ax.text(2025.3, 15.6, "published\n15.5–15.7", fontsize=FS - 4, color="#8A3A22", va="center", ha="right")
    for k in ["M0_global", "M1_hma_official", "M1_hma_local", "M3_hma_sar"]:
        ax.plot(yrs, [float(x[k]) for x in rs], color=GREY, lw=2, marker="o", ms=6, zorder=1)
    m2 = [float(x["M2_cs_selftrain"]) for x in rs]
    sg = [float(x["M2_cs_selftrain_sigma_km2"]) for x in rs]
    ax.errorbar(yrs, m2, yerr=sg, color=TEAL, lw=3.5, marker="o", ms=12, capsize=7, capthick=2.5, elinewidth=2.5, zorder=3)
    ax.set_xticks(yrs)
    ax.set_xlim(2016.3, 2025.7)
    ax.set_ylim(12.6, 17.6)
    ax.set_ylabel("Glacier area (km²)")
    ax.legend(handles=[Line2D([], [], color=TEAL, lw=3.5, marker="o", ms=10, label="M2 ± σ"),
                       Line2D([], [], color=GREY, lw=2, marker="o", ms=6, label="other 4 models")],
              loc="lower left", frameon=False, fontsize=FS - 4, ncol=2, columnspacing=1.0, borderaxespad=0.1)
    save(fig, "area.png")


# 5. where the ice is lost --------------------------------------------------------------------
def fig_loss():
    rs = [x for x in rows("M2_cs_selftrain_loss_by_terminus_distance.csv") if x["loss_fraction"]]
    labels = ["0–0.25", "0.25–0.5", "0.5–1", "1–2", "2–4", "4–8"]
    vals = [100 * float(x["loss_fraction"]) for x in rs]
    enr = [float(x["loss_enrichment"]) for x in rs]
    fig, ax = plt.subplots(figsize=(W, H), constrained_layout=True)
    bars = ax.bar(labels, vals, color=["#E4572E", "#F08F72", "#F08F72", "#F7C6B6", GREY, GREY], width=0.7)
    for b, v, e in zip(bars, vals, enr):
        ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.0f}%", ha="center", va="bottom",
                fontsize=FS + 1, fontweight="bold", color=INK)
    ax.text(0.55, 40, f"{enr[0]:.1f}× the\nglacier average", fontsize=FS - 2, color=INK, fontweight="bold", va="center")
    ax.set_ylim(0, 50)
    ax.set_yticks([0, 20, 40])
    ax.set_ylabel("2017 ice lost (%)")
    ax.set_xlabel("Distance from terminus (km)")
    ax.tick_params(axis="x", length=0, labelsize=FS - 5)
    save(fig, "loss_distance.png")


# 6. snout close-up, 2021 vs 2025 -------------------------------------------------------------
def fig_snout():
    z = demo["zoom"]
    px = z["pixel_m"]
    fig, axes = plt.subplots(1, 2, figsize=(W, H), constrained_layout=True)
    x0, x1, y0, y1 = 185, 555, 750, 290  # crop, zoom pixels
    for ax, yr in zip(axes, ("2021", "2025")):
        ax.imshow(Image.open(ROOT / "demo" / f"zoom_{yr}.jpg"), interpolation="bicubic")
        if yr == "2025":
            for xs, ys in subpaths(z["outlines"]["2021"]):
                ax.plot(xs, ys, color="#8FE3DC", lw=2.6, ls=(0, (4, 2)))
        for xs, ys in subpaths(z["outlines"][yr]):
            ax.plot(xs, ys, color="#8FE3DC" if yr == "2021" else "#FF7A59", lw=3.6)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        tx, ty = z["terminus"][yr]
        ax.scatter(tx, ty, s=260, color="white", edgecolor="#14282B", linewidth=2.5, zorder=5)
        ax.text(x0 + 14, y1 + 14, yr, color="white", fontsize=FS + 5, fontweight="bold", va="top")
        bar = 200 / px
        ax.plot([x1 - 16 - bar, x1 - 16], [y1 + 62, y1 + 62], color="white", lw=5, solid_capstyle="butt")
        ax.text(x1 - 16 - bar / 2, y1 + 52, "200 m", color="white", fontsize=FS - 5, ha="center", va="bottom")
    save(fig, "snout.png")


# 7. hero map ---------------------------------------------------------------------------------
def fig_map():
    img = Image.open(ROOT / "demo" / "s2_2025.jpg")
    wpx, hpx = img.size
    wcm = 31.0
    fig = plt.figure(figsize=(wcm * CM, wcm * CM * hpx / wpx))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img, interpolation="bicubic")
    cols = {"2017": "#9BE7FF", "2019": "#3DD6C6", "2021": "#F4E285", "2023": "#FF9F68", "2025": "#FF4D2E"}  # cool to warm = old to new
    for yr, c in cols.items():
        for xs, ys in subpaths(demo["outlines"]["M2_cs_selftrain"][yr]):
            ax.plot(xs, ys, color=c, lw=2.6 if yr != "2025" else 3.4, alpha=0.95)
    for xs, ys in subpaths(demo["centerline"] + "Z"):
        xs, ys = list(xs)[:-1], list(ys)[:-1]
        ax.plot(xs, ys, color="white", lw=2, ls=(0, (1, 2.5)))
    ax.set_xlim(0, wpx)
    ax.set_ylim(hpx, 0)
    ax.axis("off")
    box = dict(boxstyle="round,pad=0.35", fc="#0B3C40", ec="none", alpha=0.88)
    tx, ty = demo["terminus"]["M2_cs_selftrain"]["2025"]
    ax.annotate("Terminus (snout)\nretreating", xy=(tx - 10, ty + 10), xytext=(1010, 150), color="white", fontsize=22,
                fontweight="bold", ha="center", va="center", bbox=box,
                arrowprops=dict(arrowstyle="-|>", color="white", lw=3))
    ax.text(1150, 760, "Tongue\n(debris-covered)", color="white", fontsize=18, ha="center", va="center", bbox=box)
    ax.text(1830, 1560, "Accumulation zone\n(stable)", color="white", fontsize=18, ha="center", va="center", bbox=box)
    ax.legend(handles=[Line2D([], [], color=c, lw=5, label=y) for y, c in cols.items()] +
              [Line2D([], [], color="white", lw=2.5, ls=(0, (1, 2.5)), label="centerline")],
              loc="lower left", fontsize=20, facecolor="#0B3C40", edgecolor="none", labelcolor="white",
              framealpha=0.9, title="AI outline", title_fontproperties={"weight": "bold", "size": 20},
              borderpad=0.7).get_title().set_color("white")
    bar = 2000 / demo["pixel_m"]
    bx = wpx - 90 - bar
    ax.plot([bx, bx + bar], [hpx - 80, hpx - 80], color="white", lw=7, solid_capstyle="butt")
    ax.text(bx + bar / 2, hpx - 100, "2 km", color="white", fontsize=20, fontweight="bold", ha="center", va="bottom")
    ax.annotate("", xy=(wpx - 110, 120), xytext=(wpx - 110, 290), arrowprops=dict(arrowstyle="-|>", color="white", lw=4))
    ax.text(wpx - 110, 75, "N", color="white", fontsize=24, fontweight="bold", ha="center", va="center")
    fig.savefig(OUT / "map.jpg", dpi=300, pil_kwargs={"quality": 93})
    plt.close(fig)
    print("wrote map.jpg")


# 8. second glacier: Bara Shigri debris tongue, M0 vs M2 (replaces the loss-by-distance chart) ------------
def fig_bara():
    import os
    import sys
    import numpy as np
    os.environ["GEOAI_SITE"] = "bara_shigri"
    sys.path.insert(0, str(ROOT))
    from src.common import SITE_DATA, SITE_EXP, Grid, read_raster
    from src.postprocessing.mask import reference_masks
    g = Grid.load(SITE_DATA / "inventories" / "grid.json")
    _, rgi, _ = reference_masks(g)
    elev = read_raster(SITE_DATA / "dem" / "elevation.tif")
    hs = read_raster(SITE_DATA / "dem" / "hillshade.tif")
    low = rgi & (elev < 4800)                       # lower glacier in the 2002 outline
    rr, cc = np.where(low)
    r0, r1, c0, c1 = rr.min() - 40, rr.max() + 40, cc.min() - 40, cc.max() + 40
    fig, axes = plt.subplots(1, 2, figsize=(W, H), constrained_layout=True)
    for ax, (mod, name) in zip(axes, (("M0_global", "Global model"), ("M2_bs_selftrain", "Adapted model"))):
        m = read_raster(SITE_EXP / mod / "2017" / "mask.tif").astype(bool)
        missed = (low & ~m).sum() * g.res ** 2 / 1e6
        rgba = np.zeros(m.shape + (4,))
        rgba[m & rgi] = (0.04, 0.58, 0.59, 0.70)    # TEAL: mapped
        rgba[rgi & ~m] = (0.89, 0.34, 0.18, 0.85)   # coral: 2002 glacier not mapped
        ax.imshow(hs[r0:r1, c0:c1], cmap="gray", interpolation="bilinear")
        ax.imshow(rgba[r0:r1, c0:c1], interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(f"{name}\n{missed:.1f} km² missed", fontsize=FS - 2, fontweight="bold", linespacing=1.0,
                     color=RED if mod == "M0_global" else TEAL, pad=4)
    fig.supxlabel("teal = mapped    coral = 2002 glacier missed", fontsize=FS - 5, color=INK)
    save(fig, "bara_shigri.png")


if __name__ == "__main__":
    fig_benchmark(); fig_ablation(); fig_terminus(); fig_area(); fig_loss(); fig_snout(); fig_map(); fig_bara()
