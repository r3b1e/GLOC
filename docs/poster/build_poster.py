"""Build the Aavishkar 2026-27 poster (1 m x 1 m, editable PowerPoint).

Needs python-pptx. Figures come from make_figures.py (run that first).
    python docs/poster/build_poster.py
"""
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Cm, Pt

HERE = Path(__file__).resolve().parent
FIG = HERE / "fig"
OUT = HERE / "Aavishkar_2026-27_Poster_v2.pptx"

# Palette: deep spruce (dominant dark), glacier teal (primary accent), coral (alert accent), mint/ice neutrals.
NAVY, SLATE, INK, MUTED = "0B3C40", "0B6E72", "14282B", "5A6B6E"
TEAL, CYAN, AMBER, RED = "0A9396", "8FE3DC", "E4572E", "E4572E"
ICE, WHITE, LINE, TINT, WARM = "F2F7F6", "FFFFFF", "D3DEDD", "E0F1EE", "FCE9E2"
FONT = "Arial"
BODY = 25

prs = Presentation()
prs.slide_width = prs.slide_height = Cm(100)
slide = prs.slides.add_slide(prs.slide_layouts[6])


def rgb(h):
    return RGBColor.from_string(h)


def box(x, y, w, h, fill=WHITE, line=None, radius=0.0, shape=None, name=None, line_w=1.5):
    kind = shape or (MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE)
    s = slide.shapes.add_shape(kind, Cm(x), Cm(y), Cm(w), Cm(h))
    if radius and shape is None:
        s.adjustments[0] = min(0.5, radius / min(w, h))
    if fill:
        s.fill.solid()
        s.fill.fore_color.rgb = rgb(fill)
    else:
        s.fill.background()
    if line:
        s.line.color.rgb = rgb(line)
        s.line.width = Pt(line_w)
    else:
        s.line.fill.background()
    s.shadow.inherit = False
    if name:
        s.name = name
    return s


def _bullet(p, size, char, color):
    pPr = p._p.get_or_add_pPr()
    indent = int(Pt(size * 1.0))
    pPr.set("marL", str(indent))
    pPr.set("indent", str(-indent))
    for tag, attrs in (("a:buClr", None), ("a:buFont", {"typeface": FONT}), ("a:buChar", {"char": char})):
        el = pPr.makeelement(qn(tag), attrs or {})
        if tag == "a:buClr":
            el.append(el.makeelement(qn("a:srgbClr"), {"val": color}))
        pPr.append(el)


def text(x, y, w, h, paras, size=BODY, color=INK, bold=False, align="l", anchor="t", bullet=None,
         bullet_color=TEAL, space=8, line=1.06, name=None, shape=None):
    """paras: list of paragraphs; a paragraph is a str or a list of (text, {bold,color,size,italic})."""
    s = shape or slide.shapes.add_textbox(Cm(x), Cm(y), Cm(w), Cm(h))
    if name:
        s.name = name
    tf = s.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}[anchor]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[align]
        p.line_spacing = line
        p.space_after = Pt(space if i < len(paras) - 1 else 0)
        if bullet:
            _bullet(p, size, bullet, bullet_color)
        for run in ([(para, {})] if isinstance(para, str) else para):
            t, o = run
            r = p.add_run()
            r.text = t
            f = r.font
            f.name = FONT
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.italic = o.get("italic", False)
            f.color.rgb = rgb(o.get("color", color))
    return s


def B(t, color=None):
    return (t, {"bold": True, **({"color": color} if color else {})})


def N(t):
    return (t, {})


def card(x, y, w, h, num, title, fill=WHITE, title_color=NAVY, badge=TEAL):
    box(x, y, w, h, fill=fill, line=LINE if fill == WHITE else None, radius=0.9, name=f"Card {title}")
    tx = x + 1.1
    if num:
        b = box(x + 1.1, y + 0.95, 2.1, 2.1, fill=badge, shape=MSO_SHAPE.OVAL, name=f"Badge {num}")
        text(0, 0, 0, 0, [num], size=34, color=WHITE, bold=True, align="c", anchor="m", shape=b)
        tx = x + 3.8
    text(tx, y + 0.95, w - (tx - x) - 1.0, 2.1, [title], size=36, color=title_color, bold=True, anchor="m",
         name=f"Heading {title}")
    return x + 1.1, y + 3.7, w - 2.2  # content origin and width


def picture(name, x, y, w=None, h=None):
    kw = {}
    if w:
        kw["width"] = Cm(w)
    if h:
        kw["height"] = Cm(h)
    p = slide.shapes.add_picture(str(FIG / name), Cm(x), Cm(y), **kw)
    p.name = f"Figure {name}"
    return p


# ---------------------------------------------------------------------------------------------
# background + header
box(0, 0, 100, 100, fill=ICE, name="Background")
box(0, 0, 100, 13.6, fill=NAVY, name="Header")
text(2.5, 1.7, 74, 1.4, ["AAVISHKAR 2026–27   •   CATEGORY 5: ENGINEERING & TECHNOLOGY   •   UG LEVEL"],
     size=27, color=CYAN, bold=True, name="Kicker")
text(2.5, 3.3, 76, 6.6, ["Tracking a Shrinking Himalayan Glacier", "from Space using AI"],
     size=82, color=WHITE, bold=True, space=0, line=0.98, name="Title")
text(2.5, 10.25, 76, 2.6,
     [[B("Label-free deep learning tracks Chhota Shigri Glacier from open satellite data, 2017–2025; "
         "the same code then maps a second glacier, Bara Shigri.", WHITE)],
      "Reliable glacier monitoring is the first step towards glacial-lake flood (GLOF) early warning."],
     size=27, color="C9E4E1", line=1.05, space=2, name="Subtitle")
box(80.5, 2.6, 17, 8.4, fill=AMBER, radius=0.9, name="Slot box")
text(80.5, 3.3, 17, 1.6, ["SLOT NUMBER"], size=30, color=WHITE, bold=True, align="c", name="Slot label")
box(82.3, 5.3, 13.4, 4.5, fill=WHITE, radius=0.5, name="Slot number field")
text(82.3, 5.3, 13.4, 4.5, [" "], size=66, color=NAVY, bold=True, align="c", anchor="m", name="Slot number")

# ---------------------------------------------------------------------------------------------
# headline numbers
stats = [
    ("0", TEAL, "hand-drawn outlines: fully automatic, no manual labels"),
    ("0.779", TEAL, "IoU on 57 unseen Himalayan test tiles (global model: 0.678)"),
    ("+0.149", TEAL, "IoU gained by adding terrain (elevation, slope) to optical"),
    ("70–160 m", RED, "terminus retreat 2021–2025, seen by all 5 models (≈ 20–28 m/yr)"),
    ("43%", RED, "of ice within 250 m of the terminus lost since 2017"),
]
sw, sg = (95 - 4 * 1.2) / 5, 1.2
for i, (big, col, lab) in enumerate(stats):
    sx = 2.5 + i * (sw + sg)
    box(sx, 15.0, sw, 7.9, fill=WHITE, line=LINE, radius=0.9, name=f"Stat {big}")
    text(sx + 0.8, 15.5, sw - 1.6, 3.3, [big], size=74, color=col, bold=True, anchor="m", name=f"Stat value {big}")
    text(sx + 0.8, 19.1, sw - 1.6, 3.4, [lab], size=25, color=INK, line=1.03, name=f"Stat label {big}")

# ---------------------------------------------------------------------------------------------
# left column
LX, LW = 2.5, 28.0
cx, cy, cw = card(LX, 24.2, LW, 21.8, "1", "BACKGROUND & PROBLEM")
text(cx, cy, cw, 13.6, [
    [B("Water and hazard: "), N("Himalayan glaciers feed major rivers, and most are losing mass.")],
    [B("GLOF risk: "), N("Retreat forms glacial lakes that can burst and flood valleys downstream.")],
    [B("Manual mapping fails: "), N("Hand-traced outlines are slow and differ between analysts.")],
    [B("Evidence: "), N("Seven inventory outlines of this one glacier range from 11.6 to 16.8 km².")],
    [B("Hard to see: "), N("Cloud, seasonal snow and debris-covered ice hide the true boundary.")],
], bullet="•", name="Background bullets")
box(cx, cy + 13.2, cw, 4.1, fill=WARM, radius=0.5, name="Research question box")
text(cx + 0.7, cy + 13.2, cw - 1.4, 4.1,
     [[B("Research question: ", "B23A1B"), B("Can a pretrained AI model track one Himalayan glacier year by year, "
                                             "with no manual tracing?")]],
     size=24, anchor="m", line=1.04, name="Research question")

cx, cy, cw = card(LX, 47.1, LW, 17.4, None, "RESEARCH GAP & INNOVATION", fill=NAVY, title_color=WHITE)
text(cx, cy, cw, 13.0, [
    [B("Gap: ", "FFB199"), N("Global AI glacier models are weakest on debris-rich Himalayan ice.")],
    [B("Gap: ", "FFB199"), N("Adapting to a new glacier normally needs fresh manual labels.")],
    [B("New: ", CYAN), N("Calibrated multi-year pseudo-labels adapt the model with zero manual labels.")],
    [B("New: ", CYAN), N("Multi-date ensembles separate real retreat from snow and cloud noise.")],
    [B("New: ", CYAN), N("Five-model agreement puts an honest uncertainty on every number.")],
], color=WHITE, bullet="•", bullet_color=CYAN, name="Gap and innovation bullets")

cx, cy, cw = card(LX, 65.6, LW, 14.4, "2", "OBJECTIVES")
text(cx, cy, cw, 10.0, [
    [B("Automate "), N("the search, cloud screening and alignment of open satellite data.")],
    [B("Transfer "), N("the GlaViTU model to the Himalaya and adapt it without manual labels.")],
    [B("Measure "), N("area and terminus change, 2017–2025, with uncertainty.")],
    [B("Locate "), N("loss hotspots and validate against independent references.")],
], bullet="▸", name="Objectives list")

cx, cy, cw = card(LX, 81.1, LW, 12.3, None, "DATA & TOOLS")
text(cx, cy, cw, 7.8, [
    [B("Satellite: "), N("Sentinel-2 optical (29 clear scenes kept of 105 screened), Sentinel-1 radar")],
    [B("Terrain and benchmark: "), N("Copernicus DEM 30 m; 277 High Mountain Asia tiles")],
    [B("Stack: "), N("Python, TensorFlow, rasterio, GeoPandas; runs on one laptop")],
], size=23, bullet="•", space=6, name="Data and tools bullets")

# ---------------------------------------------------------------------------------------------
# methodology
RX, RW = 31.7, 65.8
cx, cy, cw = card(RX, 24.2, RW, 19.0, "3", "METHODOLOGY: FROM SATELLITE IMAGE TO RETREAT MEASUREMENT")
steps = [
    ("Acquire", "Sentinel-2 optical + Copernicus DEM, 2017–2025", False),
    ("Screen & align", "Cloud and snow tests; co-registered to ≤ 1.6 m", False),
    ("Transfer learning", "GlaViTU global model fine-tuned on High Mountain Asia", True),
    ("Self-training", "Calibrated pseudo-labels; zero manual labels", True),
    ("Ensemble", "Per-pixel median of all clear scenes gives one outline a year", False),
    ("Measure change", "Area, terminus, loss hotspots, uncertainty", False),
]
gap = 1.5
stw = (cw - 5 * gap) / 6
for i, (ttl, det, ai) in enumerate(steps):
    sx = cx + i * (stw + gap)
    box(sx, cy, stw, 8.2, fill=TEAL if ai else TINT, radius=0.6, name=f"Step {i + 1}")
    b = box(sx + 0.6, cy + 0.55, 1.5, 1.5, fill=WHITE if ai else NAVY, shape=MSO_SHAPE.OVAL, name=f"Step badge {i + 1}")
    text(0, 0, 0, 0, [str(i + 1)], size=22, color=TEAL if ai else WHITE, bold=True, align="c", anchor="m", shape=b)
    if ai:
        text(sx + 2.4, cy + 0.55, stw - 2.9, 1.5, ["AI CORE"], size=17, color=CYAN, bold=True, anchor="m",
             name=f"Step tag {i + 1}")
    text(sx + 0.6, cy + 2.4, stw - 1.0, 1.2, [ttl], size=23, color=WHITE if ai else NAVY, bold=True,
         name=f"Step title {i + 1}")
    text(sx + 0.6, cy + 3.75, stw - 1.0, 4.2, [det], size=21, color=WHITE if ai else INK, line=1.03,
         name=f"Step detail {i + 1}")
    if i < 5:
        box(sx + stw + 0.25, cy + 3.5, gap - 0.5, 1.2, fill=AMBER, shape=MSO_SHAPE.RIGHT_ARROW, name=f"Arrow {i + 1}")
facts = [
    ("Model", "GlaViTU: transformer encoder + residual U-Net, about 10 M parameters, 8 input channels."),
    ("No leakage", "Pseudo-labels come from even years (2018–24); every measured year (2017–25) is held out."),
    ("Calibration", "Isotonic regression cuts confidence error (ECE) from 0.239 to 0.011."),
]
fw = (cw - 2 * 1.0) / 3
for i, (k, v) in enumerate(facts):
    fx = cx + i * (fw + 1.0)
    box(fx, cy + 9.1, fw, 5.3, fill=ICE, radius=0.5, name=f"Method fact {k}")
    text(fx + 0.7, cy + 9.1, fw - 1.4, 5.3, [[B(k + ": ", SLATE), N(v)]], size=24, anchor="m", line=1.05,
         name=f"Method fact text {k}")

# ---------------------------------------------------------------------------------------------
# results
cx, cy, cw = card(RX, 44.3, RW, 35.7, "4", "RESULTS & ANALYSIS")
MW = 29.5
MH = MW * 3041 / 3661
text(cx, cy - 0.1, MW, 1.1, ["Automated outlines 2017–2025 on the 2025 Sentinel-2 image"], size=20, color=NAVY,
     bold=True, name="Map title")
picture("map.jpg", cx, cy + 1.15, w=MW)
ky = cy + 1.15 + MH + 0.55
box(cx, ky, MW, 44.3 + 35.7 - 0.9 - ky, fill=WARM, radius=0.5, name="Key finding box")
text(cx + 0.7, ky, MW - 1.4, 44.3 + 35.7 - 0.9 - ky,
     [[B("Key finding: ", "B23A1B"), N("the snout retreats in every model, well above the ±14 m noise. "
                                       "Total area change (±0.9–1.4 km² a year) is not yet detectable.")]],
     size=24, anchor="m", line=1.04, name="Key finding")

charts = [
    ("Accuracy rises with each adaptation", "benchmark.png"),
    ("Terrain data matters most", "ablation.png"),
    ("Every model sees the snout retreat", "terminus.png"),
    ("Snout close-up, 2021 vs 2025", "snout.png"),
    ("Second glacier: Bara Shigri tongue, 2017", "bara_shigri.png"),
    ("Area change stays within uncertainty", "area.png"),
]
gx0 = cx + MW + 1.3
gw = (cx + cw - gx0 - 1.0) / 2
CH = 8.9
for i, (ttl, f) in enumerate(charts):
    gx = gx0 + (i % 2) * (gw + 1.0)
    gy = cy - 0.1 + (i // 2) * (1.15 + CH + 0.3)
    text(gx, gy, gw, 1.1, [ttl], size=20, color=NAVY, bold=True, name=f"Chart title {i + 1}")
    picture(f, gx, gy + 1.15, h=CH)

# ---------------------------------------------------------------------------------------------
# conclusion + impact
HW = (RW - 1.1) / 2
cx, cy, cw = card(RX, 81.1, HW, 12.3, "5", "CONCLUSION")
text(cx, cy, cw, 7.8, [
    [B("Works without labels: "), N("a published AI model adapts to one Himalayan glacier using open data only.")],
    [B("Retreat is real: "), N("70–160 m in four years, matching the long-term 22–23 m/yr.")],
    [B("Second glacier: "), N("unchanged code maps debris-covered Bara Shigri; adaptation recovers 9.8 km² "
                               "of tongue the global model missed.")],
    [B("Honest limit: "), N("eight-year area change stays below detection on both glaciers; Bara Shigri's "
                             "debris-covered snout cannot yet be measured.")],
], size=22, bullet="•", space=5, name="Conclusion bullets")

cx, cy, cw = card(RX + HW + 1.1, 81.1, HW, 12.3, "6", "IMPACT & FUTURE SCOPE")
text(cx, cy, cw, 7.8, [
    [B("Who benefits: "), N("disaster agencies, hydropower planners and downstream communities.")],
    [B("Low cost: "), N("free satellite data and open-source code replace costly field surveys.")],
    [B("Next: "), N("glacial-lake mapping, GLOF risk scoring, a debris-aware snout method and a live "
                     "monitoring dashboard.")],
], size=24, bullet="•", space=7, name="Impact bullets")

# ---------------------------------------------------------------------------------------------
# references
text(2.5, 94.5, 95, 4.4, [
    [B("REFERENCES   ", NAVY),
     N("[1] Maslov et al., Globally scalable glacier mapping by deep learning matches expert delineation accuracy, "
       "Nature Communications 16, 43 (2025).   "
       "[2] Taylor et al., Glacial lake outburst floods threaten millions globally, Nature Communications 14, 487 (2023).   "
       "[3] Hugonnet et al., Accelerated global glacier mass loss in the early twenty-first century, Nature 592 (2021).   "
       "[4] Mandal et al., Chhota Shigri Glacier 2002–2019, Journal of Glaciology 66 (2020).   "
       "[5] RGI 7.0 Consortium, Randolph Glacier Inventory 7.0, NSIDC (2023).")],
    [B("DATA   ", NAVY), N("Copernicus Sentinel-2 and Sentinel-1 (ESA), Copernicus DEM GLO-30, GlaViTU benchmark. "
                           "All figures on this poster are generated from the project's own result files.")],
], size=18, color=MUTED, space=5, line=1.08, name="References")

prs.save(OUT)
print("wrote", OUT)
