"""UML use case diagram for the synopsis."""
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch

fig, ax = plt.subplots(figsize=(13, 11))
ax.set_xlim(0, 13); ax.set_ylim(0, 11); ax.axis("off")


def actor(x, y, name, stereo=None):
    ax.add_patch(Circle((x, y + 0.55), 0.17, fc="white", ec="black", lw=1.4))
    ax.plot([x, x], [y + 0.38, y - 0.05], "k", lw=1.4)
    ax.plot([x - 0.28, x + 0.28], [y + 0.22, y + 0.22], "k", lw=1.4)
    ax.plot([x, x - 0.22], [y - 0.05, y - 0.38], "k", lw=1.4)
    ax.plot([x, x + 0.22], [y - 0.05, y - 0.38], "k", lw=1.4)
    label = (f"«{stereo}»\n" if stereo else "") + name
    ax.text(x, y - 0.5, label, ha="center", va="top", fontsize=10.5)
    return (x, y + 0.1)


def usecase(x, y, text, w=2.9, h=0.62):
    ax.add_patch(Ellipse((x, y), w, h, fc="#fffbea", ec="black", lw=1.2))
    ax.text(x, y, text, ha="center", va="center", fontsize=9.6)
    return (x, y, w, h)


def edge_pt(uc, toward):
    x, y, w, h = uc
    dx, dy = toward[0] - x, toward[1] - y
    t = 1 / math.sqrt((dx / (w / 2)) ** 2 + (dy / (h / 2)) ** 2)
    return (x + dx * t, y + dy * t)


def assoc(a, uc):
    p = edge_pt(uc, a)
    ax.plot([a[0], p[0]], [a[1], p[1]], "k", lw=1.0)


def include(src, dst):
    p1 = edge_pt(src, (dst[0], dst[1]))
    p2 = edge_pt(dst, (src[0], src[1]))
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="->", mutation_scale=13, lw=1.0,
                                 ls=(0, (4, 3)), color="black"))
    ang = math.degrees(math.atan2(p2[1] - p1[1], p2[0] - p1[0]))
    mx, my = (p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2
    nx, ny = -math.sin(math.radians(ang)) * 0.14, math.cos(math.radians(ang)) * 0.14
    ax.text(mx + nx, my + ny, "«include»", fontsize=8.3, ha="center", va="center",
            color="#333333", rotation=ang, rotation_mode="anchor")


def generalize(child, parent):
    ax.add_patch(FancyArrowPatch((child[0], child[1] + 0.85), (parent[0], parent[1] - 0.95),
                                 arrowstyle="-|>,head_width=0.35,head_length=0.5",
                                 mutation_scale=12, lw=1.2, fc="white", ec="black"))


# system boundary
ax.add_patch(FancyBboxPatch((2.4, 0.35), 7.4, 10.2, boxstyle="square,pad=0", fc="white", ec="black", lw=1.5))
ax.text(6.1, 10.3, "Glacier Retreat Analysis System (GeoAI)", ha="center", va="center",
        fontsize=12, fontweight="bold")

# primary actors with generalisation (Engineer -> Scientist -> Visitor)
visitor = actor(1.1, 8.3, "Visitor")
scientist = actor(1.1, 5.5, "Scientist")
engineer = actor(1.1, 2.9, "Engineer")
generalize(scientist, visitor)
generalize(engineer, scientist)

u_view = usecase(4.6, 9.4, "View glacier outlines\nby year")
u_years = usecase(4.6, 8.55, "Compare two years\n(e.g. 2021 vs 2025)")
u_models = usecase(4.6, 7.7, "Compare models\n(M0 - M3)")
u_loss = usecase(4.6, 6.85, "View loss and\nhotspot maps")
u_stats = usecase(4.6, 5.85, "Inspect area and\nterminus statistics")
u_nb = usecase(4.6, 5.0, "Explore analysis\nnotebooks")
u_cfg = usecase(4.6, 4.0, "Configure study area\nand parameters")
u_run = usecase(4.6, 2.85, "Run end-to-end\npipeline")

u_acq = usecase(8.1, 4.95, "Acquire and preprocess\nsatellite data", w=3.0)
u_train = usecase(8.1, 3.6, "Train and adapt\nGlaViTU model", w=3.0)
u_det = usecase(8.1, 2.15, "Detect glacier\nchange", w=3.0)
u_val = usecase(8.1, 0.8, "Validate results", w=3.0)

for u in (u_view, u_years, u_models, u_loss):
    assoc(visitor, u)
for u in (u_stats, u_nb):
    assoc(scientist, u)
for u in (u_cfg, u_run):
    assoc(engineer, u)
for u in (u_acq, u_train, u_det, u_val):
    include(u_run, u)

# secondary actors (external systems)
sat = actor(11.9, 7.4, "Satellite Data\nProviders", "system")
gl = actor(11.9, 4.6, "Glacier Inventory\nService (GLIMS)", "system")
bm = actor(11.9, 1.8, "Benchmark and\nWeights Archive", "system")
assoc(sat, u_acq)
assoc(gl, u_acq)
assoc(bm, u_train)

fig.savefig("usecase.png", dpi=200, bbox_inches="tight", facecolor="white")
print("ok")
