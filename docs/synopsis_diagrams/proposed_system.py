"""Proposed system diagram for the synopsis (layered block diagram)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

layers = [
    ("1. Data Sources", "#eef3fb", "#7a93c4",
     ["Sentinel-2\nL1C / L2A (SCL)", "Copernicus DEM\nGLO-30", "Sentinel-1 RTC\n(model M3)", "RGI 6.0 / 7.0,\nGLIMS outlines", "GlaViTU HMA\nbenchmark tiles"]),
    ("2. Data Acquisition and Preprocessing", "#f4f4f2", "#9a9a94",
     ["Scene screening\n(15 Aug-15 Oct,\ncloud and snow tests)", "TOA reflectance\nand cloud mask", "Elevation, slope\nand co-registration", "Normalisation on\n10 m grid and domain"]),
    ("3. GeoAI Model (GlaViTU)", "#eceafb", "#8b84c9",
     ["Transfer learning\nM0 -> M1 (HMA)", "Isotonic\ncalibration", "Consensus pseudo-\nlabels (even years)", "Self-training M2\nwith HMA replay"]),
    ("4. Inference and Post-processing", "#f4f4f2", "#9a9a94",
     ["Multi-date ensemble\n(odd years, median)", "Outlier-scene\nrejection", "Threshold, filtering\nand polygons"]),
    ("5. Change Analysis and Validation", "#fbf1e6", "#d0a070",
     ["Area change with\nuncertainty", "Terminus retreat\n(centerline, box)", "Spatial patterns\nand hotspots", "Validation\n(benchmark, RGI,\nliterature)"]),
    ("6. Outputs", "#e6f2ea", "#5f9a72",
     ["Glacier outlines", "Statistics and\nreports", "Maps and figures"]),
]

W, band_h, gap = 16.0, 1.55, 0.55
H = len(layers) * band_h + (len(layers) - 1) * gap
fig, ax = plt.subplots(figsize=(W * 0.62, H * 0.62))
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

label_w = 3.75
for k, (title, fill, edge, boxes) in enumerate(layers):
    y0 = H - (k + 1) * band_h - k * gap
    ax.add_patch(FancyBboxPatch((0.05, y0), W - 0.1, band_h, boxstyle="round,pad=0,rounding_size=0.15",
                                fc=fill, ec=edge, lw=1.4))
    ax.text(0.25, y0 + band_h / 2, title, ha="left", va="center", fontsize=10.5, fontweight="bold",
            color="#222222", wrap=True)
    n = len(boxes); x_start, x_end = label_w + 0.2, W - 0.25
    bw = (x_end - x_start - (n - 1) * 0.25) / n
    for i, txt in enumerate(boxes):
        bx = x_start + i * (bw + 0.25)
        ax.add_patch(FancyBboxPatch((bx, y0 + 0.2), bw, band_h - 0.4, boxstyle="round,pad=0,rounding_size=0.12",
                                    fc="white", ec="#444444", lw=1.0))
        ax.text(bx + bw / 2, y0 + band_h / 2, txt, ha="center", va="center", fontsize=8.2, color="#111111")
    if k < len(layers) - 1:
        ya, yb = y0 - 0.03, y0 - gap + 0.03
        ax.add_patch(FancyArrowPatch(((label_w + W) / 2, ya), ((label_w + W) / 2, yb), arrowstyle="-|>",
                                     mutation_scale=18, lw=1.8, color="#333333"))

# wrap long layer titles manually
for t in ax.texts:
    if t.get_text().startswith("2. Data Acquisition"):
        t.set_text("2. Data Acquisition\nand Preprocessing")
    if t.get_text().startswith("4. Inference"):
        t.set_text("4. Inference and\nPost-processing")
    if t.get_text().startswith("5. Change"):
        t.set_text("5. Change Analysis\nand Validation")
    if t.get_text().startswith("3. GeoAI"):
        t.set_text("3. GeoAI Model\n(GlaViTU)")

fig.savefig("proposed_system.png", dpi=220, bbox_inches="tight", facecolor="white")
print("ok")
