#!/usr/bin/env python3
"""
Turnkey Section 5 Real-Data Publication Figure Generator (Figures 5, 6, and Supplement Fig. S1).
Reads committed outputs from results/ghcn_*.csv and results/wbd_huc2_conus_boundaries.csv
(NEVER uses provisional or synthetic values) and generates publication-grade SVG + 2x headless-Chrome 300-DPI PNG figures adhering strictly to
stat-journal-figures standards:

  - Pure white (#FFFFFF) canvas, open L-frame on statistical plots, thin black
    frame on Albers EPSG:5070 spatial maps, ZERO rotated labels, no super-titles.
  - Crameri (2020) perceptually uniform colormaps (`vik` diverging, `batlow_r`
    sequential) and Okabe-Ito / Paul Tol colorblind-safe method encodings.
  - Synchronized outputs:
      figures/fig5_ghcn_conus_202301.svg
      paper/figures/fig5_ghcn_conus_202301.png
      figures/fig6_ghcn_ca_ar_and_reliability.svg
      paper/figures/fig6_ghcn_ca_ar_and_reliability.png
      figures/figS1_wbd_huc2_and_folds.svg
      paper/figures/figS1_wbd_huc2_and_folds.png

Usage:
  python3 figures/generate_sec5_figures.py
"""

import csv
import math
import pathlib
import subprocess
import sys
from collections import defaultdict
from PIL import Image

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
RES_DIR = REPO_ROOT / "results"
FIG_DIR = REPO_ROOT / "figures"
PAPER_FIG_DIR = REPO_ROOT / "paper" / "figures"

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from conus_boundaries import albers_epsg5070_km, conus_albers_polylines  # noqa: E402

FONT = "Helvetica, Arial, Liberation Sans, DejaVu Sans, sans-serif"

INK = "#1A1A1A"
MUTED = "#555555"
GRID = "#E5E7EB"
ROW_GUIDE = "#F1F5F9"
BAND_SB = "#EFF6FB"
TARGET_ZONE = "#EAF4EE"

# Crameri (2020) vik diverging palette (dry brown -> off-white -> wet deep blue)
VIK_STOPS = [
    (0.00, (89, 18, 12)),
    (0.25, (186, 108, 63)),
    (0.50, (242, 241, 238)),
    (0.75, (72, 134, 182)),
    (1.00, (0, 29, 92)),
]

# Crameri (2020) batlow reversed sequential palette (light cream-amber -> teal -> deep Prussian)
# High contrast on pure white #FFFFFF background; darker = wider uncertainty interval.
BATLOW_R_STOPS = [
    (0.000, (253, 232, 200)),
    (0.125, (246, 182, 103)),
    (0.250, (209, 148, 60)),
    (0.375, (156, 135, 54)),
    (0.500, (104, 123, 62)),
    (0.625, (62, 108, 84)),
    (0.750, (30, 91, 99)),
    (0.875, (16, 63, 96)),
    (1.000, (1, 25, 89)),
]

METHOD_ORDER = [
    "SB-BPP (bspmgp)",
    "Hard-Partition Gaussian NNGP",
    "Cell-Wise Yeo-Johnson NNGP",
    "GpGp (CRAN Vecchia GP)",
    "LatticeKrig (CRAN Multiresolution GP)",
]

TOL_COLORS = {
    "SB-BPP (bspmgp)": "#0072B2",
    "Hard-Partition Gaussian NNGP": "#D55E00",
    "Cell-Wise Yeo-Johnson NNGP": "#009E73",
    "GpGp (CRAN Vecchia GP)": "#CC79A7",
    "LatticeKrig (CRAN Multiresolution GP)": "#E69F00",
}

METHOD_STYLES = {
    "SB-BPP (bspmgp)": {
        "color": "#0072B2",
        "shape": "circle",
        "dash": "",
        "lw": 2.4,
        "tex_color": "sbBlue",
        "tex_style": "sbBlue, solid, mark=*, mark size=2.2pt, line width=1.2pt",
    },
    "Hard-Partition Gaussian NNGP": {
        "color": "#D55E00",
        "shape": "square",
        "dash": "6,3",
        "lw": 1.8,
        "tex_color": "hpOrange",
        "tex_style": "hpOrange, dashed, mark=square*, mark size=2.1pt, line width=0.95pt",
    },
    "Cell-Wise Yeo-Johnson NNGP": {
        "color": "#009E73",
        "shape": "diamond",
        "dash": "6,3,2,3",
        "lw": 1.8,
        "tex_color": "yjGreen",
        "tex_style": "yjGreen, dashdotted, mark=diamond*, mark size=2.4pt, line width=0.95pt",
    },
    "GpGp (CRAN Vecchia GP)": {
        "color": "#CC79A7",
        "shape": "triangle",
        "dash": "2,2.5",
        "lw": 1.9,
        "tex_color": "gpgpPink",
        "tex_style": "gpgpPink, dotted, mark=triangle*, mark size=2.3pt, line width=1.0pt",
    },
    "LatticeKrig (CRAN Multiresolution GP)": {
        "color": "#E69F00",
        "shape": "open_circle",
        "dash": "10,3.5",
        "lw": 1.8,
        "tex_color": "lkAmber",
        "tex_style": "lkAmber, densely dashed, mark=o, mark size=2.2pt, line width=1.0pt",
    },
}

HUC2_NAMES = {
    "01": "New England",
    "02": "Mid Atlantic",
    "03": "South Atlantic-Gulf",
    "04": "Great Lakes",
    "05": "Ohio",
    "06": "Tennessee",
    "07": "Upper Mississippi",
    "08": "Lower Mississippi",
    "09": "Souris-Red-Rainy",
    "10": "Missouri",
    "11": "Arkansas-White-Red",
    "12": "Texas-Gulf",
    "13": "Rio Grande",
    "14": "Upper Colorado",
    "15": "Lower Colorado",
    "16": "Great Basin",
    "17": "Pacific Northwest",
    "18": "California",
}


def interp_palette(stops, t):
    t = max(0.0, min(1.0, t))
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        if t <= t1:
            u = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
            r = int(round(c0[0] + u * (c1[0] - c0[0])))
            g = int(round(c0[1] + u * (c1[1] - c0[1])))
            b = int(round(c0[2] + u * (c1[2] - c0[2])))
            return f"#{r:02x}{g:02x}{b:02x}"
    c = stops[-1][1]
    return f"#{c[0]:02x}{c[1]:02x}{c[2]:02x}"


def load_csv(path):
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def fval(row, key, default=0.0):
    try:
        return float(row.get(key, default))
    except (TypeError, ValueError):
        return default


def xml_esc(s):
    return (
        str(s)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def tex_esc(s):
    return (
        str(s)
        .replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
        .replace("#", "\\#")
    )


def quantile_sorted(sorted_vals, p):
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    pos = p * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def nice_ceil(val):
    val = max(float(val), 1e-6)
    if val <= 5.0:
        step = 1.0
    elif val <= 20.0:
        step = 2.0
    elif val <= 60.0:
        step = 5.0
    elif val <= 150.0:
        step = 10.0
    elif val <= 400.0:
        step = 25.0
    else:
        step = 50.0
    return math.ceil(val / step) * step


def nice_floor(val):
    val = float(val)
    if val <= 0.0:
        return 0.0
    if val <= 20.0:
        step = 2.0
    elif val <= 60.0:
        step = 5.0
    elif val <= 150.0:
        step = 10.0
    else:
        step = 25.0
    return math.floor(val / step) * step


def norm_huc2(raw):
    s = str(raw).strip()
    try:
        return f"{int(float(s)):02d}"
    except ValueError:
        return s.zfill(2)


def draw_marker(cx, cy, r, method, stroke_white=True):
    st = METHOD_STYLES[method]
    col = st["color"]
    shp = st["shape"]
    sw_col = "#FFFFFF" if stroke_white else col
    if shp == "circle":
        return f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" fill="{col}" stroke="{sw_col}" stroke-width="0.9"/>'
    if shp == "open_circle":
        return f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{max(r - 0.3, 2.5):.2f}" fill="#FFFFFF" stroke="{col}" stroke-width="2.1"/>'
    if shp == "square":
        sr = r * 0.86
        return f'<rect x="{cx - sr:.2f}" y="{cy - sr:.2f}" width="{2 * sr:.2f}" height="{2 * sr:.2f}" fill="{col}" stroke="{sw_col}" stroke-width="0.9"/>'
    if shp == "diamond":
        dr = r * 1.12
        pts = f"{cx:.2f},{cy - dr:.2f} {cx + dr:.2f},{cy:.2f} {cx:.2f},{cy + dr:.2f} {cx - dr:.2f},{cy:.2f}"
        return f'<polygon points="{pts}" fill="{col}" stroke="{sw_col}" stroke-width="0.9"/>'
    # triangle
    h = r * 1.15
    tr = r * 1.02
    pts = f"{cx:.2f},{cy - h:.2f} {cx + tr:.2f},{cy + h * 0.72:.2f} {cx - tr:.2f},{cy + h * 0.72:.2f}"
    return f'<polygon points="{pts}" fill="{col}" stroke="{sw_col}" stroke-width="0.9"/>'


def svg_grad_stops(stops):
    return "".join(
        f'<stop offset="{int(round(t * 100))}%" stop-color="rgb({c[0]},{c[1]},{c[2]})"/>'
        for t, c in stops
    )


def render_svg_to_png(svg_path, png_path, width_px, height_px):
    PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
    tmp_png = PAPER_FIG_DIR / f"_tmp_{png_path.name}"
    cmd = [
        "google-chrome",
        "--headless",
        "--disable-gpu",
        "--no-sandbox",
        "--hide-scrollbars",
        f"--screenshot={tmp_png}",
        f"--window-size={width_px + 40},{height_px + 40}",
        "--force-device-scale-factor=2",
        f"file://{svg_path.resolve()}",
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    im = Image.open(tmp_png)
    crop_box = (0, 0, min(im.width, width_px * 2), min(im.height, height_px * 2))
    im_cropped = im.crop(crop_box)
    im_cropped.save(png_path, dpi=(300, 300))
    tmp_png.unlink(missing_ok=True)
    print(f"Rendered {png_path.name} ({im_cropped.width}x{im_cropped.height})")


# ---------------------------------------------------------------------------
# Figure 5: CONUS Jan 2023 Anomaly + SB-BPP 95% PI Width/Splits + HUC-2 Cov
# ---------------------------------------------------------------------------
def generate_fig5(preds_rows, splits_rows, huc2_rows):
    coast_km, states_km = conus_albers_polylines()
    sb_rows = [r for r in preds_rows if r.get("method") == "SB-BPP (bspmgp)"]
    if not sb_rows:
        sb_rows = [r for r in preds_rows if "SB-BPP" in r.get("method", "")]
    if not sb_rows:
        raise ValueError("No SB-BPP rows found in ghcn_jan2023_predictions.csv")

    all_x = [p[0] for p in coast_km] + [fval(r, "x_km") for r in sb_rows]
    all_y = [p[1] for p in coast_km] + [fval(r, "y_km") for r in sb_rows]
    xmin, xmax = min(all_x) - 110.0, max(all_x) + 110.0
    ymin, ymax = min(all_y) - 110.0, max(all_y) + 110.0
    aspect = (ymax - ymin) / max(xmax - xmin, 1.0)

    # Anomaly scale (symmetric around 0 with 99th-pct abs cap when extreme outliers exist)
    obs_vals = [fval(r, "y_obs_mm") for r in sb_rows]
    obs_min, obs_max = min(obs_vals), max(obs_vals)
    abs_sorted = sorted(abs(v) for v in obs_vals)
    q99_abs = quantile_sorted(abs_sorted, 0.99)
    max_abs = max(abs(obs_min), abs(obs_max), 1.0)
    if max_abs > 1.15 * max(q99_abs, 1.0):
        vmax_anom = nice_ceil(q99_abs)
        clipped_a = True
    else:
        vmax_anom = nice_ceil(max_abs)
        clipped_a = False

    # 95% PI width scale (Crameri batlow_r, with 99th-pct upper cap if extreme outliers exist)
    w95_vals = [fval(r, "y_hi95") - fval(r, "y_lo95") for r in sb_rows]
    w_raw_min, w_raw_max = min(w95_vals), max(w95_vals)
    w_sorted = sorted(w95_vals)
    q99_w = quantile_sorted(w_sorted, 0.99)
    wmin_disp = nice_floor(w_raw_min)
    if w_raw_max > 1.20 * max(q99_w, wmin_disp + 1.0):
        wmax_disp = nice_ceil(q99_w)
        clipped_b = True
    else:
        wmax_disp = max(nice_ceil(w_raw_max), wmin_disp + 1.0)
        clipped_b = False

    # Filter Jan 2023 splits strictly to random_holdout (fold 1 if multiple split_ids)
    rand_splits = [sp for sp in splits_rows if sp.get("split_type") == "random_holdout"]
    split_ids = sorted({str(sp.get("split_id", "1")) for sp in rand_splits})
    if len(split_ids) > 1 and "1" in split_ids:
        rand_splits = [sp for sp in rand_splits if str(sp.get("split_id")) == "1"]

    # Layout geometry: W=1220, H=740
    W, H = 1220, 740
    ox = 26
    ph_map = 262
    pw_map = int(round(ph_map / aspect))  # ~416 px preserving exact 1:1 Albers km aspect
    oy_a = 48
    oy_b = oy_a + ph_map + 96  # 406

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="{FONT}">',
        '<rect width="100%" height="100%" fill="#FFFFFF"/>',
        "<defs>",
        f'<clipPath id="clipFig5a"><rect x="{ox}" y="{oy_a}" width="{pw_map}" height="{ph_map}"/></clipPath>',
        f'<clipPath id="clipFig5b"><rect x="{ox}" y="{oy_b}" width="{pw_map}" height="{ph_map}"/></clipPath>',
        f'<linearGradient id="vikGrad5a" x1="0" y1="0" x2="1" y2="0">{svg_grad_stops(VIK_STOPS)}</linearGradient>',
        f'<linearGradient id="batlowGrad5b" x1="0" y1="0" x2="1" y2="0">{svg_grad_stops(BATLOW_R_STOPS)}</linearGradient>',
        "</defs>",
    ]

    def sx_m(x_km):
        return ox + (x_km - xmin) / (xmax - xmin) * pw_map

    def sy_m(y_km, oy0):
        return oy0 + ph_map - (y_km - ymin) / (ymax - ymin) * ph_map

    # --- Panel (a): Jan 2023 Observed Anomaly ---
    parts.append(f'<text x="{ox}" y="{oy_a - 24}" font-size="13" font-weight="bold" fill="{INK}">(a)</text>')
    parts.append(f'<text x="{ox + 22}" y="{oy_a - 24}" font-size="11.5" font-weight="600" fill="{INK}">Jan 2023 GHCN Observed Anomaly (mm)</text>')
    parts.append(f'<text x="{ox + 22}" y="{oy_a - 9}" font-size="9.5" fill="{MUTED}">Albers EPSG:5070 (km); Crameri vik centered at 0</text>')

    parts.append('<g clip-path="url(#clipFig5a)">')
    for line in states_km:
        pts = " ".join(f"{sx_m(x):.1f},{sy_m(y, oy_a):.1f}" for x, y in line)
        parts.append(f'<polyline points="{pts}" fill="none" stroke="#B8C2CC" stroke-width="0.75"/>')
    cpts_a = " ".join(f"{sx_m(x):.1f},{sy_m(y, oy_a):.1f}" for x, y in coast_km)
    parts.append(f'<polyline points="{cpts_a}" fill="none" stroke="#2A3038" stroke-width="1.2"/>')

    # Draw near-zero anomalies first and extreme anomalies on top
    sb_sorted_anom = sorted(sb_rows, key=lambda r: abs(fval(r, "y_obs_mm")))
    for r in sb_sorted_anom:
        xk, yk = fval(r, "x_km"), fval(r, "y_km")
        val = fval(r, "y_obs_mm")
        col = interp_palette(VIK_STOPS, 0.5 + 0.5 * (val / vmax_anom))
        parts.append(
            f'<circle cx="{sx_m(xk):.1f}" cy="{sy_m(yk, oy_a):.1f}" r="2.2" '
            f'fill="{col}" fill-opacity="0.90" stroke="#374151" stroke-width="0.30" stroke-opacity="0.45"/>'
        )
    parts.append("</g>")
    parts.append(f'<rect x="{ox}" y="{oy_a}" width="{pw_map}" height="{ph_map}" fill="none" stroke="{INK}" stroke-width="1.0"/>')

    # Horizontal colorbar below Panel (a)
    cb_w = pw_map - 56
    cb_x = ox + 28
    cb_y_a = oy_a + ph_map + 14
    cb_h = 11
    parts.append(f'<rect x="{cb_x}" y="{cb_y_a}" width="{cb_w}" height="{cb_h}" fill="url(#vikGrad5a)" stroke="{INK}" stroke-width="0.8"/>')
    lo_lbl_a = f"&#8804; -{vmax_anom:.0f}" if clipped_a else f"-{vmax_anom:.0f}"
    hi_lbl_a = f"&#8805; +{vmax_anom:.0f} mm" if clipped_a else f"+{vmax_anom:.0f} mm"
    ticks_a = [
        (0.00, lo_lbl_a),
        (0.25, f"-{0.5 * vmax_anom:.0f}"),
        (0.50, "0"),
        (0.75, f"+{0.5 * vmax_anom:.0f}"),
        (1.00, hi_lbl_a),
    ]
    for frac, tlbl in ticks_a:
        tx = cb_x + frac * cb_w
        parts.append(f'<line x1="{tx:.1f}" y1="{cb_y_a + cb_h}" x2="{tx:.1f}" y2="{cb_y_a + cb_h + 3.5}" stroke="{INK}" stroke-width="0.8"/>')
        parts.append(f'<text x="{tx:.1f}" y="{cb_y_a + cb_h + 15}" text-anchor="middle" font-size="9.5" fill="{INK}">{tlbl}</text>')
    parts.append(
        f'<text x="{cb_x + cb_w / 2:.1f}" y="{cb_y_a + cb_h + 29}" text-anchor="middle" font-size="9.0" fill="{MUTED}">'
        f'True obs. range: [{obs_min:+.1f}, {obs_max:+.1f}] mm (n = {len(sb_rows):,} held-out stations)</text>'
    )

    # --- Panel (b): SB-BPP 95% PI Width + Parent-Cell-Bounded BCH Spatial-GEB Splits ---
    parts.append(f'<text x="{ox}" y="{oy_b - 24}" font-size="13" font-weight="bold" fill="{INK}">(b)</text>')
    parts.append(f'<text x="{ox + 22}" y="{oy_b - 24}" font-size="11.5" font-weight="600" fill="{INK}">SB-BPP 95% PI Width (mm) &amp; Spatial-GEB Splits</text>')
    parts.append(f'<text x="{ox + 22}" y="{oy_b - 9}" font-size="9.5" fill="{MUTED}">Solid: cliff (s &#8805; 0.5); dashed: smooth (opacity &#8733; s)</text>')

    parts.append('<g clip-path="url(#clipFig5b)">')
    for line in states_km:
        pts = " ".join(f"{sx_m(x):.1f},{sy_m(y, oy_b):.1f}" for x, y in line)
        parts.append(f'<polyline points="{pts}" fill="none" stroke="#B8C2CC" stroke-width="0.75"/>')
    cpts_b = " ".join(f"{sx_m(x):.1f},{sy_m(y, oy_b):.1f}" for x, y in coast_km)
    parts.append(f'<polyline points="{cpts_b}" fill="none" stroke="#2A3038" stroke-width="1.2"/>')

    sb_sorted_w = sorted(sb_rows, key=lambda r: fval(r, "y_hi95") - fval(r, "y_lo95"))
    w_span = max(wmax_disp - wmin_disp, 1e-6)
    for r in sb_sorted_w:
        xk, yk = fval(r, "x_km"), fval(r, "y_km")
        w95 = fval(r, "y_hi95") - fval(r, "y_lo95")
        col = interp_palette(BATLOW_R_STOPS, (w95 - wmin_disp) / w_span)
        parts.append(
            f'<circle cx="{sx_m(xk):.1f}" cy="{sy_m(yk, oy_b):.1f}" r="2.2" '
            f'fill="{col}" fill-opacity="0.90" stroke="#374151" stroke-width="0.30" stroke-opacity="0.45"/>'
        )

    # Overlay parent-cell-bounded BCH Spatial-GEB splits (random_holdout)
    for sp in rand_splits:
        sdim = int(float(sp["split_dim"]))
        sval = fval(sp, "split_val_km")
        bxmin = fval(sp, "bbox_xmin_km", xmin)
        bxmax = fval(sp, "bbox_xmax_km", xmax)
        bymin = fval(sp, "bbox_ymin_km", ymin)
        bymax = fval(sp, "bbox_ymax_km", ymax)
        scliff = max(0.0, min(1.0, fval(sp, "s_cliff", 0.5)))
        op = 0.30 + 0.70 * scliff
        dash = "" if scliff >= 0.5 else ' stroke-dasharray="5,3"'
        if sdim == 1:
            x1 = x2 = sx_m(sval)
            y1, y2 = sy_m(bymax, oy_b), sy_m(bymin, oy_b)
        else:
            y1 = y2 = sy_m(sval, oy_b)
            x1, x2 = sx_m(bxmin), sx_m(bxmax)
        parts.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="#FFFFFF" stroke-width="3.0" stroke-opacity="{0.80 * op:.2f}"/>'
        )
        parts.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="#111111" stroke-width="1.6" stroke-opacity="{op:.2f}"{dash}/>'
        )
    parts.append("</g>")
    parts.append(f'<rect x="{ox}" y="{oy_b}" width="{pw_map}" height="{ph_map}" fill="none" stroke="{INK}" stroke-width="1.0"/>')

    # Horizontal colorbar below Panel (b)
    cb_y_b = oy_b + ph_map + 14
    parts.append(f'<rect x="{cb_x}" y="{cb_y_b}" width="{cb_w}" height="{cb_h}" fill="url(#batlowGrad5b)" stroke="{INK}" stroke-width="0.8"/>')
    w_hi_lbl = f"&#8805; {wmax_disp:.0f} mm" if clipped_b else f"{wmax_disp:.0f} mm"
    ticks_b = [
        (0.00, f"{wmin_disp:.0f}"),
        (0.25, f"{wmin_disp + 0.25 * w_span:.0f}"),
        (0.50, f"{wmin_disp + 0.50 * w_span:.0f}"),
        (0.75, f"{wmin_disp + 0.75 * w_span:.0f}"),
        (1.00, w_hi_lbl),
    ]
    for frac, tlbl in ticks_b:
        tx = cb_x + frac * cb_w
        parts.append(f'<line x1="{tx:.1f}" y1="{cb_y_b + cb_h}" x2="{tx:.1f}" y2="{cb_y_b + cb_h + 3.5}" stroke="{INK}" stroke-width="0.8"/>')
        parts.append(f'<text x="{tx:.1f}" y="{cb_y_b + cb_h + 15}" text-anchor="middle" font-size="9.5" fill="{INK}">{tlbl}</text>')
    parts.append(
        f'<text x="{cb_x + cb_w / 2:.1f}" y="{cb_y_b + cb_h + 29}" text-anchor="middle" font-size="9.0" fill="{MUTED}">'
        f'True 95% PI width range: [{w_raw_min:.1f}, {w_raw_max:.1f}] mm ({len(rand_splits)} BCH cuts)</text>'
    )

    # --- Panel (c): All 18 CONUS USGS HUC-2 Basins Areal 95% Coverage ---
    cx_hdr = 468
    cx = 592
    cy = 96
    cw = 588
    ch = 576
    basins = sorted(HUC2_NAMES.keys())
    nb = len(basins)
    row_step = ch / nb

    parts.append(f'<text x="{cx_hdr}" y="24" font-size="13" font-weight="bold" fill="{INK}">(c)</text>')
    parts.append(f'<text x="{cx_hdr + 22}" y="24" font-size="11.5" font-weight="600" fill="{INK}">Official USGS WBD HUC-2 Regions: Area-Weighted 95% Coverage (Random Holdout)</text>')

    # Two-row horizontal legend aligned cleanly over Panel (c)
    leg_row1 = [
        (cx_hdr + 22, 46, "SB-BPP (bspmgp)"),
        (cx_hdr + 206, 46, "Hard-Partition Gaussian NNGP"),
        (cx_hdr + 452, 46, "Cell-Wise Yeo-Johnson NNGP"),
    ]
    leg_row2 = [
        (cx_hdr + 22, 66, "GpGp (CRAN Vecchia GP)"),
        (cx_hdr + 248, 66, "LatticeKrig (CRAN Multiresolution GP)"),
    ]
    for lx, ly, meth in leg_row1 + leg_row2:
        parts.append(draw_marker(lx, ly - 3.5, 4.4, meth))
        fw = "bold" if meth == "SB-BPP (bspmgp)" else "normal"
        lcol = TOL_COLORS[meth] if meth == "SB-BPP (bspmgp)" else INK
        parts.append(f'<text x="{lx + 10}" y="{ly}" font-size="9.8" font-weight="{fw}" fill="{lcol}">{xml_esc(meth)}</text>')

    # Index HUC-2 rows for random_holdout
    huc_lookup = {}
    cov_vals_c = []
    for r in huc2_rows:
        if r.get("split_type") == "random_holdout":
            h_code = norm_huc2(r.get("huc2", ""))
            huc_lookup[(h_code, r.get("method", ""))] = r
            cov_vals_c.append(100.0 * fval(r, "ar_cov95"))

    # Data-driven x-axis floor (5% steps, clamped to <= 85%) + slight right breathing margin (101%)
    min_cov_c = min(cov_vals_c) if cov_vals_c else 75.0
    xmin_c = max(0.0, min(85.0, math.floor(min_cov_c - 1.5)))
    xmax_c = 101.2
    def sx_c(pct):
        return cx + (min(max(pct, xmin_c), xmax_c) - xmin_c) / (xmax_c - xmin_c) * cw

    x90 = sx_c(90.0)
    x95 = sx_c(95.0)
    x100 = sx_c(100.0)
    parts.append(f'<rect x="{x90:.1f}" y="{cy}" width="{x100 - x90:.1f}" height="{ch}" fill="{TARGET_ZONE}"/>')

    step_c = 5 if (100.0 - xmin_c) <= 30.0 else 10
    ticks_c = []
    tv = int(math.ceil(xmin_c / step_c) * step_c)
    while tv <= 100:
        ticks_c.append(tv)
        xx = sx_c(tv)
        parts.append(f'<line x1="{xx:.1f}" y1="{cy}" x2="{xx:.1f}" y2="{cy + ch}" stroke="{GRID}" stroke-width="0.7"/>')
        parts.append(f'<line x1="{xx:.1f}" y1="{cy + ch}" x2="{xx:.1f}" y2="{cy + ch + 4}" stroke="{INK}" stroke-width="0.9"/>')
        parts.append(f'<text x="{xx:.1f}" y="{cy + ch + 16}" text-anchor="middle" font-size="9.8" fill="{MUTED}">{tv}%</text>')
        tv += step_c

    parts.append(f'<line x1="{x95:.1f}" y1="{cy}" x2="{x95:.1f}" y2="{cy + ch}" stroke="{INK}" stroke-width="1.2" stroke-dasharray="4,3"/>')
    parts.append(f'<text x="{x95:.1f}" y="{cy - 6}" text-anchor="middle" font-size="9.0" font-weight="600" fill="{INK}">95% target</text>')

    # Open L-frame spines for Panel (c)
    parts.append(f'<line x1="{cx}" y1="{cy}" x2="{cx}" y2="{cy + ch}" stroke="{INK}" stroke-width="1.0"/>')
    parts.append(f'<line x1="{cx}" y1="{cy + ch}" x2="{cx + cw}" y2="{cy + ch}" stroke="{INK}" stroke-width="1.0"/>')

    # Subtle vertical sub-offsets per method so overlapping points at 100% stay legible
    dy_offsets = {
        "LatticeKrig (CRAN Multiresolution GP)": 3.2,
        "GpGp (CRAN Vecchia GP)": 1.6,
        "Cell-Wise Yeo-Johnson NNGP": -1.6,
        "Hard-Partition Gaussian NNGP": -3.2,
        "SB-BPP (bspmgp)": 0.0,
    }
    draw_order = list(reversed(METHOD_ORDER))

    for bi, hcode in enumerate(basins):
        yc = cy + (bi + 0.5) * row_step
        if bi % 2 == 0:
            parts.append(f'<rect x="{cx + 0.5}" y="{cy + bi * row_step:.1f}" width="{cw - 0.5}" height="{row_step:.1f}" fill="#F8FAFC" fill-opacity="0.7"/>')
        parts.append(f'<line x1="{cx}" y1="{yc:.1f}" x2="{cx + cw}" y2="{yc:.1f}" stroke="{ROW_GUIDE}" stroke-width="0.8"/>')
        lbl = f"{hcode} {HUC2_NAMES[hcode]}"
        parts.append(f'<text x="{cx - 10}" y="{yc + 3.5:.1f}" text-anchor="end" font-size="9.8" fill="{INK}">{xml_esc(lbl)}</text>')

        row_covs = [
            100.0 * fval(huc_lookup[(hcode, m)], "ar_cov95")
            for m in METHOD_ORDER
            if (hcode, m) in huc_lookup
        ]
        if len(row_covs) >= 2:
            x_rmin = sx_c(min(row_covs))
            x_rmax = sx_c(max(row_covs))
            if x_rmax - x_rmin > 2.0:
                parts.append(f'<line x1="{x_rmin:.1f}" y1="{yc:.1f}" x2="{x_rmax:.1f}" y2="{yc:.1f}" stroke="#CBD5E1" stroke-width="1.5"/>')

        for meth in draw_order:
            row = huc_lookup.get((hcode, meth))
            if not row:
                continue
            cov_pct = 100.0 * fval(row, "ar_cov95")
            xx = sx_c(cov_pct)
            yy = yc + dy_offsets[meth]
            r_pt = 4.6 if meth == "SB-BPP (bspmgp)" else 4.0
            parts.append(draw_marker(xx, yy, r_pt, meth))

    parts.append(f'<text x="{cx + cw / 2:.1f}" y="{cy + ch + 38}" text-anchor="middle" font-size="10.5" fill="{INK}">Thiessen area-weighted basin 95% coverage (%, 6 months &#215; 5 splits)</text>')
    parts.append("</svg>")

    out_svg = FIG_DIR / "fig5_ghcn_conus_202301.svg"
    out_svg.write_text("\n".join(parts), encoding="utf-8")
    print(f"Wrote {out_svg}")


    render_svg_to_png(out_svg, PAPER_FIG_DIR / "fig5_ghcn_conus_202301.png", W, H)


# ---------------------------------------------------------------------------
# Figure 6: Zoomed CA AR Map + 10-Decile PIT Density + Upper-Tail Reliability
# ---------------------------------------------------------------------------
def generate_fig6(preds_rows, pit_rows):
    coast_km, states_km = conus_albers_polylines()

    sb_all = [r for r in preds_rows if r.get("method") == "SB-BPP (bspmgp)"]
    if not sb_all:
        sb_all = [r for r in preds_rows if "SB-BPP" in r.get("method", "")]
    if not sb_all:
        raise ValueError("No SB-BPP rows found in ghcn_jan2023_predictions.csv")

    # 95th percentile of Jan 2023 observed anomalies across all held-out CONUS stations
    all_jan_obs_sorted = sorted(fval(r, "y_obs_mm") for r in sb_all)
    q95_jan = quantile_sorted(all_jan_obs_sorted, 0.95)

    ca_rows = [
        r for r in sb_all
        if str(r.get("in_ca_zoom", "")).strip().lower() in {"true", "1", "t"}
    ]
    if not ca_rows:
        ca_rows = [
            r for r in sb_all
            if -124.5 <= fval(r, "lon") <= -114.0 and 32.0 <= fval(r, "lat") <= 43.0
        ]

    # Bounding box in Albers km for CA zoom
    ca_corners = [
        albers_epsg5070_km(-124.5, 32.3),
        albers_epsg5070_km(-114.1, 32.3),
        albers_epsg5070_km(-124.5, 42.5),
        albers_epsg5070_km(-114.1, 42.5),
    ]
    ca_xs = [fval(r, "x_km") for r in ca_rows] + [c[0] for c in ca_corners]
    ca_ys = [fval(r, "y_km") for r in ca_rows] + [c[1] for c in ca_corners]
    cxmin, cxmax = min(ca_xs) - 45.0, max(ca_xs) + 45.0
    cymin, cymax = min(ca_ys) - 45.0, max(ca_ys) + 45.0
    ca_aspect = (cymax - cymin) / max(cxmax - cxmin, 1.0)

    # Symmetric Crameri vik range for SB-BPP predictive mean inside CA zoom
    ca_pmeans = [fval(r, "pred_mean") for r in ca_rows]
    ca_min, ca_max = min(ca_pmeans), max(ca_pmeans)
    ca_abs_sorted = sorted(abs(v) for v in ca_pmeans)
    ca_q99 = quantile_sorted(ca_abs_sorted, 0.99)
    ca_max_abs = max(abs(ca_min), abs(ca_max), 1.0)
    if ca_max_abs > 1.15 * max(ca_q99, 1.0):
        vmax_ca = nice_ceil(ca_q99)
        clipped_ca = True
    else:
        vmax_ca = nice_ceil(ca_max_abs)
        clipped_ca = False

    # Panel (b) PIT data: diag_type == "pit_decile", split_type == "random_holdout"
    pit_dec = defaultdict(list)
    n_tot_pit = 0
    for r in pit_rows:
        if r.get("diag_type") == "pit_decile" and r.get("split_type") == "random_holdout":
            pit_dec[r["method"]].append(r)
            if r["method"] == "SB-BPP (bspmgp)" or n_tot_pit == 0:
                n_tot_pit = max(n_tot_pit, int(float(r.get("n_total", 0))))
    for m in pit_dec:
        pit_dec[m].sort(key=lambda r: fval(r, "bin_mid"))

    all_emp_pit = [fval(r, "emp_rate") for rows in pit_dec.values() for r in rows]
    max_emp_pit = max(all_emp_pit) if all_emp_pit else 0.20
    y_max_pit = max(0.20, math.ceil((max_emp_pit * 1.12) / 0.05) * 0.05)
    se_pit = math.sqrt(0.10 * 0.90 / max(n_tot_pit, 1)) if n_tot_pit > 0 else 0.0
    pit_band_lo = max(0.0, 0.10 - 1.96 * se_pit)
    pit_band_hi = min(y_max_pit, 0.10 + 1.96 * se_pit)

    # Panel (c) Upper-tail reliability: diag_type == "tail_reliability", split_type == "random_holdout", tau=0.95
    tail_rel = defaultdict(list)
    for r in pit_rows:
        if (
            r.get("diag_type") == "tail_reliability"
            and r.get("split_type") == "random_holdout"
            and str(r.get("bin_or_tau", "")).startswith("tau=0.95|")
        ):
            tail_rel[r["method"]].append(r)
    for m in tail_rel:
        tail_rel[m].sort(key=lambda r: fval(r, "pred_rate"))

    max_rel = 0.0
    for m, rows in tail_rel.items():
        for r in rows:
            max_rel = max(max_rel, fval(r, "pred_rate"), fval(r, "emp_rate"))
            if m == "SB-BPP (bspmgp)":
                max_rel = max(max_rel, fval(r, "ci_hi95"))
    ax_max_c = 1.0 if max_rel > 0.72 else max(0.6, math.ceil((max_rel * 1.08) / 0.2) * 0.2)
    ax_max_c = min(1.0, ax_max_c)

    # Layout: W=1280, H=468 (3 clean side-by-side panels + shared top legend, ZERO rotated labels)
    W, H = 1280, 468
    py = 96
    ph = 258
    aw = min(255, int(round(ph / max(ca_aspect, 0.5))))
    ax = 34 + (270 - aw) // 2  # center CA map cleanly inside left column [34..304]
    bx, bw = 420, 355
    cx, cw = 875, 365

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="{FONT}">',
        '<rect width="100%" height="100%" fill="#FFFFFF"/>',
        "<defs>",
        f'<clipPath id="clipFig6a"><rect x="{ax}" y="{py}" width="{aw}" height="{ph}"/></clipPath>',
        f'<linearGradient id="vikGrad6a" x1="0" y1="0" x2="1" y2="0">{svg_grad_stops(VIK_STOPS)}</linearGradient>',
        "</defs>",
    ]

    # Shared top legend across all 5 methods (zero overlap)
    shared_leg = [
        (48, "SB-BPP (bspmgp)"),
        (225, "Hard-Partition Gaussian NNGP"),
        (465, "Cell-Wise Yeo-Johnson NNGP"),
        (705, "GpGp (CRAN Vecchia GP)"),
        (920, "LatticeKrig (CRAN Multiresolution GP)"),
    ]
    for lx, meth in shared_leg:
        st = METHOD_STYLES[meth]
        dash = f' stroke-dasharray="{st["dash"]}"' if st["dash"] else ""
        parts.append(f'<line x1="{lx}" y1="22" x2="{lx + 26}" y2="22" stroke="{st["color"]}" stroke-width="{st["lw"]}"{dash}/>')
        parts.append(draw_marker(lx + 13, 22, 4.2, meth))
        fw = "bold" if meth == "SB-BPP (bspmgp)" else "normal"
        lcol = st["color"] if meth == "SB-BPP (bspmgp)" else INK
        parts.append(f'<text x="{lx + 33}" y="25.5" font-size="10.2" font-weight="{fw}" fill="{lcol}">{xml_esc(meth)}</text>')

    # --- Panel (a): CA / Sierra-Nevada Atmospheric River Diagnostic ---
    def sx_ca(x_km):
        return ax + (x_km - cxmin) / (cxmax - cxmin) * aw

    def sy_ca(y_km):
        return py + ph - (y_km - cymin) / (cymax - cymin) * ph

    parts.append(f'<text x="34" y="60" font-size="13" font-weight="bold" fill="{INK}">(a)</text>')
    parts.append(f'<text x="56" y="60" font-size="11.5" font-weight="600" fill="{INK}">CA / Sierra-Nevada AR (Jan 2023)</text>')
    parts.append(f'<text x="56" y="76" font-size="9.3" fill="{MUTED}">SB-BPP pred. mean (mm); black ring = obs &#8805; q&#8329;&#8325; ({q95_jan:.0f} mm)</text>')

    parts.append('<g clip-path="url(#clipFig6a)">')
    for line in states_km:
        pts = " ".join(f"{sx_ca(x):.1f},{sy_ca(y):.1f}" for x, y in line)
        parts.append(f'<polyline points="{pts}" fill="none" stroke="#B8C2CC" stroke-width="0.9"/>')
    cpts_ca = " ".join(f"{sx_ca(x):.1f},{sy_ca(y):.1f}" for x, y in coast_km)
    parts.append(f'<polyline points="{cpts_ca}" fill="none" stroke="#2A3038" stroke-width="1.3"/>')

    non_ext = [r for r in ca_rows if fval(r, "y_obs_mm") < q95_jan]
    ext_rows = [r for r in ca_rows if fval(r, "y_obs_mm") >= q95_jan]
    for r in sorted(non_ext, key=lambda r: abs(fval(r, "pred_mean"))):
        col = interp_palette(VIK_STOPS, 0.5 + 0.5 * (fval(r, "pred_mean") / vmax_ca))
        parts.append(
            f'<circle cx="{sx_ca(fval(r, "x_km")):.1f}" cy="{sy_ca(fval(r, "y_km")):.1f}" r="3.2" '
            f'fill="{col}" fill-opacity="0.90" stroke="#374151" stroke-width="0.40" stroke-opacity="0.50"/>'
        )
    for r in sorted(ext_rows, key=lambda r: fval(r, "y_obs_mm")):
        col = interp_palette(VIK_STOPS, 0.5 + 0.5 * (fval(r, "pred_mean") / vmax_ca))
        parts.append(
            f'<circle cx="{sx_ca(fval(r, "x_km")):.1f}" cy="{sy_ca(fval(r, "y_km")):.1f}" r="4.3" '
            f'fill="{col}" fill-opacity="0.95" stroke="#111111" stroke-width="1.6"/>'
        )
    parts.append("</g>")
    parts.append(f'<rect x="{ax}" y="{py}" width="{aw}" height="{ph}" fill="none" stroke="{INK}" stroke-width="1.0"/>')

    # Compact legend + horizontal colorbar below Panel (a)
    cb_w_ca = 236
    cb_x_ca = ax + aw / 2 - cb_w_ca / 2
    cb_y_ca = py + ph + 16
    cb_h_ca = 11
    parts.append(f'<rect x="{cb_x_ca:.1f}" y="{cb_y_ca}" width="{cb_w_ca}" height="{cb_h_ca}" fill="url(#vikGrad6a)" stroke="{INK}" stroke-width="0.8"/>')
    lo_ca = f"&#8804; -{vmax_ca:.0f}" if clipped_ca else f"-{vmax_ca:.0f}"
    hi_ca = f"&#8805; +{vmax_ca:.0f}" if clipped_ca else f"+{vmax_ca:.0f}"
    for frac, tlbl in [(0.0, lo_ca), (0.5, "0 mm"), (1.0, hi_ca)]:
        tx = cb_x_ca + frac * cb_w_ca
        parts.append(f'<line x1="{tx:.1f}" y1="{cb_y_ca + cb_h_ca}" x2="{tx:.1f}" y2="{cb_y_ca + cb_h_ca + 3.5}" stroke="{INK}" stroke-width="0.8"/>')
        parts.append(f'<text x="{tx:.1f}" y="{cb_y_ca + cb_h_ca + 15}" text-anchor="middle" font-size="9.3" fill="{INK}">{tlbl}</text>')

    parts.append(f'<circle cx="{cb_x_ca + 14:.1f}" cy="{cb_y_ca + 44}" r="4.1" fill="#4886B6" stroke="#111111" stroke-width="1.5"/>')
    parts.append(
        f'<text x="{cb_x_ca + 23:.1f}" y="{cb_y_ca + 47.5}" font-size="9.0" fill="{MUTED}">'
        f'Obs &#8805; q&#8329;&#8325; ({len(ext_rows)}/{len(ca_rows)} CA stations); pred. [{ca_min:+.0f}, {ca_max:+.0f}] mm</text>'
    )

    # --- Panel (b): Multi-Month Pooled 10-Decile PIT Density ---
    def sx_b(u):
        return bx + min(max(u, 0.0), 1.0) * bw

    def sy_b(p):
        return py + ph - min(max(p, 0.0), y_max_pit) / y_max_pit * ph

    parts.append(f'<text x="{bx}" y="60" font-size="13" font-weight="bold" fill="{INK}">(b)</text>')
    parts.append(f'<text x="{bx + 22}" y="60" font-size="11.5" font-weight="600" fill="{INK}">Pooled 10-Decile PIT Density</text>')
    parts.append(f'<text x="{bx + 22}" y="76" font-size="9.3" fill="{MUTED}">Empirical bin proportion (95% uniform band; Random Holdout)</text>')

    # 95% binomial acceptance band
    yb_hi = sy_b(pit_band_hi)
    yb_lo = sy_b(pit_band_lo)
    parts.append(f'<rect x="{bx}" y="{yb_hi:.1f}" width="{bw}" height="{max(yb_lo - yb_hi, 0.5):.1f}" fill="{TARGET_ZONE}"/>')

    # Gridlines & ticks
    y_step_b = 0.05
    n_ysteps = int(round(y_max_pit / y_step_b))
    for k in range(n_ysteps + 1):
        yv = k * y_step_b
        yy = sy_b(yv)
        parts.append(f'<line x1="{bx}" y1="{yy:.1f}" x2="{bx + bw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="0.7"/>')
        parts.append(f'<line x1="{bx - 4}" y1="{yy:.1f}" x2="{bx}" y2="{yy:.1f}" stroke="{INK}" stroke-width="0.9"/>')
        parts.append(f'<text x="{bx - 8}" y="{yy + 3.5:.1f}" text-anchor="end" font-size="9.5" fill="{MUTED}">{yv:.2f}</text>')

    for xv in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        xx = sx_b(xv)
        parts.append(f'<line x1="{xx:.1f}" y1="{py}" x2="{xx:.1f}" y2="{py + ph}" stroke="{GRID}" stroke-width="0.7"/>')
        parts.append(f'<line x1="{xx:.1f}" y1="{py + ph}" x2="{xx:.1f}" y2="{py + ph + 4}" stroke="{INK}" stroke-width="0.9"/>')
        parts.append(f'<text x="{xx:.1f}" y="{py + ph + 16}" text-anchor="middle" font-size="9.5" fill="{MUTED}">{xv:.1f}</text>')

    # Dashed 0.10 uniform reference line
    y10 = sy_b(0.10)
    parts.append(f'<line x1="{bx}" y1="{y10:.1f}" x2="{bx + bw}" y2="{y10:.1f}" stroke="{INK}" stroke-width="1.2" stroke-dasharray="4,3"/>')

    # Open L-frame
    parts.append(f'<line x1="{bx}" y1="{py}" x2="{bx}" y2="{py + ph}" stroke="{INK}" stroke-width="1.0"/>')
    parts.append(f'<line x1="{bx}" y1="{py + ph}" x2="{bx + bw}" y2="{py + ph}" stroke="{INK}" stroke-width="1.0"/>')

    # Curves (draw SB-BPP last on top)
    for meth in reversed(METHOD_ORDER):
        rows = pit_dec.get(meth, [])
        if not rows:
            continue
        st = METHOD_STYLES[meth]
        dash = f' stroke-dasharray="{st["dash"]}"' if st["dash"] else ""
        pts = " ".join(f"{sx_b(fval(r, 'bin_mid')):.1f},{sy_b(fval(r, 'emp_rate')):.1f}" for r in rows)
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{st["color"]}" stroke-width="{st["lw"]}"{dash}/>')
        for r in rows:
            parts.append(draw_marker(sx_b(fval(r, "bin_mid")), sy_b(fval(r, "emp_rate")), 3.8, meth))

    parts.append(f'<text x="{bx + bw / 2:.1f}" y="{py + ph + 36}" text-anchor="middle" font-size="10.2" fill="{INK}">PIT decile midpoint (10 bins)</text>')

    # --- Panel (c): Multi-Month Pooled Upper-Tail Reliability (tau = 0.95) ---
    def sx_c(v):
        return cx + min(max(v, 0.0), ax_max_c) / ax_max_c * cw

    def sy_c(v):
        return py + ph - min(max(v, 0.0), ax_max_c) / ax_max_c * ph

    parts.append(f'<text x="{cx}" y="60" font-size="13" font-weight="bold" fill="{INK}">(c)</text>')
    parts.append(f'<text x="{cx + 22}" y="60" font-size="11.5" font-weight="600" fill="{INK}">Upper-Tail Reliability (&#964; = 0.95)</text>')
    parts.append(f'<text x="{cx + 22}" y="76" font-size="9.3" fill="{MUTED}">Empirical exceedance rate (&#177;95% binomial CI on SB-BPP)</text>')

    n_ticks_c = int(round(ax_max_c / 0.2))
    for k in range(n_ticks_c + 1):
        tv = k * 0.2
        xx = sx_c(tv)
        yy = sy_c(tv)
        parts.append(f'<line x1="{xx:.1f}" y1="{py}" x2="{xx:.1f}" y2="{py + ph}" stroke="{GRID}" stroke-width="0.7"/>')
        parts.append(f'<line x1="{cx}" y1="{yy:.1f}" x2="{cx + cw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="0.7"/>')
        parts.append(f'<line x1="{xx:.1f}" y1="{py + ph}" x2="{xx:.1f}" y2="{py + ph + 4}" stroke="{INK}" stroke-width="0.9"/>')
        parts.append(f'<line x1="{cx - 4}" y1="{yy:.1f}" x2="{cx}" y2="{yy:.1f}" stroke="{INK}" stroke-width="0.9"/>')
        parts.append(f'<text x="{xx:.1f}" y="{py + ph + 16}" text-anchor="middle" font-size="9.5" fill="{MUTED}">{tv:.1f}</text>')
        parts.append(f'<text x="{cx - 8}" y="{yy + 3.5:.1f}" text-anchor="end" font-size="9.5" fill="{MUTED}">{tv:.1f}</text>')

    # Ideal 45-degree dashed diagonal
    parts.append(f'<line x1="{sx_c(0.0):.1f}" y1="{sy_c(0.0):.1f}" x2="{sx_c(ax_max_c):.1f}" y2="{sy_c(ax_max_c):.1f}" stroke="{INK}" stroke-width="1.2" stroke-dasharray="4,3"/>')
    parts.append(f'<text x="{sx_c(0.50 * ax_max_c):.1f}" y="{sy_c(0.72 * ax_max_c):.1f}" font-size="9.0" fill="{MUTED}">Ideal 1:1</text>')

    # Open L-frame
    parts.append(f'<line x1="{cx}" y1="{py}" x2="{cx}" y2="{py + ph}" stroke="{INK}" stroke-width="1.0"/>')
    parts.append(f'<line x1="{cx}" y1="{py + ph}" x2="{cx + cw}" y2="{py + ph}" stroke="{INK}" stroke-width="1.0"/>')

    # Draw comparators first, then SB-BPP error bars & curve on top
    for meth in reversed(METHOD_ORDER):
        rows = tail_rel.get(meth, [])
        if not rows:
            continue
        st = METHOD_STYLES[meth]
        dash = f' stroke-dasharray="{st["dash"]}"' if st["dash"] else ""
        if meth == "SB-BPP (bspmgp)":
            for r in rows:
                xp = sx_c(fval(r, "pred_rate"))
                ylo = sy_c(fval(r, "ci_lo95"))
                yhi = sy_c(fval(r, "ci_hi95"))
                parts.append(f'<line x1="{xp:.1f}" y1="{ylo:.1f}" x2="{xp:.1f}" y2="{yhi:.1f}" stroke="{st["color"]}" stroke-width="1.3"/>')
                parts.append(f'<line x1="{xp - 3.0:.1f}" y1="{ylo:.1f}" x2="{xp + 3.0:.1f}" y2="{ylo:.1f}" stroke="{st["color"]}" stroke-width="1.2"/>')
                parts.append(f'<line x1="{xp - 3.0:.1f}" y1="{yhi:.1f}" x2="{xp + 3.0:.1f}" y2="{yhi:.1f}" stroke="{st["color"]}" stroke-width="1.2"/>')
        pts = " ".join(f"{sx_c(fval(r, 'pred_rate')):.1f},{sy_c(fval(r, 'emp_rate')):.1f}" for r in rows)
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{st["color"]}" stroke-width="{st["lw"]}"{dash}/>')
        for r in rows:
            parts.append(draw_marker(sx_c(fval(r, "pred_rate")), sy_c(fval(r, "emp_rate")), 4.0, meth))

    parts.append(f'<text x="{cx + cw / 2:.1f}" y="{py + ph + 36}" text-anchor="middle" font-size="10.2" fill="{INK}">Predicted exceedance probability (&#964; = 0.95)</text>')
    parts.append("</svg>")

    out_svg = FIG_DIR / "fig6_ghcn_ca_ar_and_reliability.svg"
    out_svg.write_text("\n".join(parts), encoding="utf-8")
    print(f"Wrote {out_svg}")


    render_svg_to_png(out_svg, PAPER_FIG_DIR / "fig6_ghcn_ca_ar_and_reliability.png", W, H)


def generate_figS1(bounds_rows, folds_rows, preds_rows):
    """Supplement Figure S1: Official USGS WBD HUC-2 boundaries + 5 contiguous spatial-block CV folds."""
    # Group WBD boundary vertices by (huc2, ring_id)
    rings_by_huc = defaultdict(lambda: defaultdict(list))
    for r in bounds_rows:
        hc = norm_huc2(r.get("huc2", ""))
        rid = int(float(r.get("ring_id", 0)))
        vidx = int(float(r.get("vert_idx", 0)))
        rings_by_huc[hc][rid].append((vidx, fval(r, "x_km"), fval(r, "y_km")))

    # Collect unique January 2023 held-out station positions (Albers km)
    seen_st = set()
    st_pts = []
    for r in preds_rows:
        if r.get("method") == "SB-BPP (bspmgp)":
            sid = r.get("station_id", "")
            if sid and sid not in seen_st:
                seen_st.add(sid)
                st_pts.append((fval(r, "x_km"), fval(r, "y_km")))

    # Extract Jan 2023 contiguous easting-band folds
    jan_folds = [r for r in folds_rows if r.get("month") == "2023-01"]
    if not jan_folds:
        first_m = folds_rows[0]["month"] if folds_rows else ""
        jan_folds = [r for r in folds_rows if r.get("month") == first_m]
    jan_folds.sort(key=lambda r: int(float(r.get("fold_id", 0))))
    total_jan_st = sum(int(float(r.get("n_test", 0))) for r in jan_folds)

    coast_km, state_lines_km = conus_albers_polylines()

    # Shared Albers bounding box (raised ymax to 3,550 km so HUC-2 region 17 is not clipped)
    xmin, xmax = -2450.0, 2350.0
    ymin, ymax = 200.0, 3550.0

    W, H = 1280, 560
    pw, ph = 570, 360
    ax0, ay0 = 36, 54
    bx0, by0 = 674, 54

    def sx(x_km, ox0):
        return ox0 + (x_km - xmin) / (xmax - xmin) * pw

    def sy(y_km, oy0):
        return oy0 + (1.0 - (y_km - ymin) / (ymax - ymin)) * ph

    # Planar 6-color Paul Tol light pastel assignment for the 18 HUC-2 regions
    tol_pastels = [
        "#D6EAF8",  # light blue
        "#D5F5E3",  # light green
        "#FCF3CF",  # light yellow
        "#FADBD8",  # light rose
        "#E8DAEF",  # light lavender
        "#D1F2EB",  # light teal
    ]
    huc_color_idx = {
        "01": 0, "02": 2, "03": 1, "04": 3, "05": 4, "06": 0,
        "07": 2, "08": 5, "09": 1, "10": 0, "11": 3, "12": 2,
        "13": 4, "14": 1, "15": 5, "16": 2, "17": 3, "18": 0,
    }
    # Small visual nudges (dx_km, dy_km) so tight eastern basins keep non-overlapping 2-digit codes
    label_nudge_km = {
        "01": (45.0, 30.0),
        "02": (35.0, -35.0),
        "04": (20.0, 35.0),
        "05": (15.0, 10.0),
        "06": (25.0, -25.0),
        "08": (0.0, -25.0),
        "09": (0.0, 15.0),
        "13": (-15.0, 20.0),
    }

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="{FONT}">',
        '<rect width="100%" height="100%" fill="#FFFFFF"/>',
        "<defs>",
        f'<clipPath id="clipS1a"><rect x="{ax0}" y="{ay0}" width="{pw}" height="{ph}"/></clipPath>',
        f'<clipPath id="clipS1b"><rect x="{bx0}" y="{by0}" width="{pw}" height="{ph}"/></clipPath>',
    ]
    # CONUS coastline clip path for Panel (b) easting bands
    coast_pts_b = " ".join(f"{sx(x, bx0):.1f},{sy(y, by0):.1f}" for x, y in coast_km)
    parts.append(f'<clipPath id="clipConusB"><polygon points="{coast_pts_b}"/></clipPath>')
    parts.append("</defs>")

    # --- Panel (a): Official USGS WBD HUC-2 Hydrologic Regions (01-18) ---
    parts.append(f'<text x="{ax0}" y="26" font-size="13" font-weight="bold" fill="{INK}">(a)</text>')
    parts.append(f'<text x="{ax0 + 24}" y="26" font-size="12" font-weight="600" fill="{INK}">Official USGS WBD HUC-2 Hydrologic Regions (01&#8211;18) &amp; GHCN Stations</text>')
    parts.append(f'<text x="{ax0 + 24}" y="43" font-size="9.5" fill="{MUTED}">Albers EPSG:5070; USGS WBD polygons (sf::st_within); {len(st_pts):,} Jan 2023 held-out stations plotted</text>')
    parts.append(f'<rect x="{ax0}" y="{ay0}" width="{pw}" height="{ph}" fill="#F8FAFC"/>')

    parts.append('<g clip-path="url(#clipS1a)">')
    huc_centroids = {}
    for hc in sorted(rings_by_huc.keys()):
        fill_c = tol_pastels[huc_color_idx.get(hc, 0)]
        best_area = -1.0
        best_cent = None
        for rid, vlist in rings_by_huc[hc].items():
            vlist_s = sorted(vlist, key=lambda t: t[0])
            pts_str = " ".join(f"{sx(x, ax0):.1f},{sy(y, ay0):.1f}" for _, x, y in vlist_s)
            parts.append(f'<polygon points="{pts_str}" fill="{fill_c}" fill-opacity="0.88" stroke="#334155" stroke-width="0.85"/>')
            # Polygon shoelace area & centroid in Albers km for label placement
            n_v = len(vlist_s)
            area2 = 0.0
            cx_a = 0.0
            cy_a = 0.0
            for idx_v in range(n_v):
                x0, y0 = vlist_s[idx_v][1], vlist_s[idx_v][2]
                x1, y1 = vlist_s[(idx_v + 1) % n_v][1], vlist_s[(idx_v + 1) % n_v][2]
                cr = x0 * y1 - x1 * y0
                area2 += cr
                cx_a += (x0 + x1) * cr
                cy_a += (y0 + y1) * cr
            abs_a = abs(area2) * 0.5
            if abs_a > best_area and abs(area2) > 1e-6:
                best_area = abs_a
                best_cent = (cx_a / (3.0 * area2), cy_a / (3.0 * area2))
        if best_cent is not None:
            huc_centroids[hc] = best_cent

    # Subtle station dots
    for xk, yk in st_pts:
        parts.append(f'<circle cx="{sx(xk, ax0):.1f}" cy="{sy(yk, ay0):.1f}" r="1.05" fill="#1E293B" fill-opacity="0.28"/>')

    # Bold 2-digit HUC-2 labels with white halo
    for hc, (cxk, cyk) in sorted(huc_centroids.items()):
        dxk, dyk = label_nudge_km.get(hc, (0.0, 0.0))
        px = sx(cxk + dxk, ax0)
        py = sy(cyk + dyk, ay0) + 3.5
        parts.append(
            f'<text x="{px:.1f}" y="{py:.1f}" text-anchor="middle" font-size="10.2" font-weight="bold" '
            f'fill="#0F172A" stroke="#FFFFFF" stroke-width="2.8" paint-order="stroke">{hc}</text>'
        )
    parts.append("</g>")
    parts.append(f'<rect x="{ax0}" y="{ay0}" width="{pw}" height="{ph}" fill="none" stroke="{INK}" stroke-width="1.0"/>')

    # Compact 3-column numbered legend below Panel (a)
    basins = sorted(HUC2_NAMES.keys())
    col_w = pw / 3.0
    leg_y0 = ay0 + ph + 18
    for idx_b, hc in enumerate(basins):
        col_i = idx_b // 6
        row_i = idx_b % 6
        lx = ax0 + col_i * col_w
        ly = leg_y0 + row_i * 18
        fc = tol_pastels[huc_color_idx.get(hc, 0)]
        parts.append(f'<rect x="{lx:.1f}" y="{ly - 9:.1f}" width="11" height="10" fill="{fc}" stroke="#334155" stroke-width="0.7"/>')
        parts.append(f'<text x="{lx + 16:.1f}" y="{ly:.1f}" font-size="9.4" fill="{INK}"><tspan font-weight="bold">{hc}</tspan> {xml_esc(HUC2_NAMES[hc])}</text>')

    # --- Panel (b): 5 Contiguous Geographic Easting-Band Folds + 100 km Buffers ---
    parts.append(f'<text x="{bx0}" y="26" font-size="13" font-weight="bold" fill="{INK}">(b)</text>')
    parts.append(f'<text x="{bx0 + 24}" y="26" font-size="12" font-weight="600" fill="{INK}">Contiguous Spatial-Block CV Folds (Jan 2023 Illustrative)</text>')
    parts.append(f'<text x="{bx0 + 24}" y="43" font-size="9.5" fill="{MUTED}">5 monthly easting quintile bands; shaded &#177;100 km cut corridors are illustrative</text>')
    parts.append(f'<rect x="{bx0}" y="{by0}" width="{pw}" height="{ph}" fill="#F8FAFC"/>')

    fold_fills = ["#D6EAF8", "#D5F5E3", "#FCF3CF", "#FADBD8", "#E8DAEF"]
    fold_accents = ["#0072B2", "#009E73", "#B7791F", "#D55E00", "#882255"]
    fold_names = ["West Coast", "Intermountain", "Plains", "Midwest/South", "East Coast"]

    # Compute internal cut x_km values between adjacent folds
    cuts_km = []
    for fi in range(len(jan_folds) - 1):
        c_mid = 0.5 * (fval(jan_folds[fi], "x_max_km") + fval(jan_folds[fi + 1], "x_min_km"))
        cuts_km.append(c_mid)
    band_edges = [xmin] + cuts_km + [xmax]

    parts.append('<g clip-path="url(#clipS1b)">')
    # Draw WBD outline silhouette or CONUS coastline clip filled with 5 bands
    parts.append('<g clip-path="url(#clipConusB)">')
    for fi in range(min(5, len(band_edges) - 1)):
        x_l = sx(band_edges[fi], bx0)
        x_r = sx(band_edges[fi + 1], bx0)
        parts.append(f'<rect x="{x_l:.1f}" y="{by0}" width="{max(0.0, x_r - x_l):.1f}" height="{ph}" fill="{fold_fills[fi]}" fill-opacity="0.90"/>')
    # Shade ±100 km illustrative corridors around each of the 4 internal January cut boundaries
    for ck in cuts_km:
        bl = sx(ck - 100.0, bx0)
        br = sx(ck + 100.0, bx0)
        parts.append(f'<rect x="{bl:.1f}" y="{by0}" width="{br - bl:.1f}" height="{ph}" fill="#475569" fill-opacity="0.22"/>')
    parts.append("</g>")

    # Faint state lines & bold CONUS coastline
    for poly in state_lines_km:
        pts_s = " ".join(f"{sx(x, bx0):.1f},{sy(y, by0):.1f}" for x, y in poly)
        parts.append(f'<polyline points="{pts_s}" fill="none" stroke="#94A3B8" stroke-width="0.55" stroke-opacity="0.65"/>')
    parts.append(f'<polygon points="{coast_pts_b}" fill="none" stroke="#1E293B" stroke-width="1.05"/>')

    # Station overlay (dark = outside +-100 km Jan cut corridors, muted = inside +-100 km corridors)
    for xk, yk in st_pts:
        near_cut = any(abs(xk - ck) < 100.0 for ck in cuts_km)
        scol = "#64748B" if near_cut else "#0F172A"
        sop = "0.28" if near_cut else "0.52"
        parts.append(f'<circle cx="{sx(xk, bx0):.1f}" cy="{sy(yk, by0):.1f}" r="1.15" fill="{scol}" fill-opacity="{sop}"/>')

    # Internal dashed boundary lines
    for ck in cuts_km:
        cx_px = sx(ck, bx0)
        parts.append(f'<line x1="{cx_px:.1f}" y1="{by0}" x2="{cx_px:.1f}" y2="{by0 + ph}" stroke="#0F172A" stroke-width="1.4" stroke-dasharray="5,3"/>')

    # Top Fold labels cleanly positioned inside each band (extra margin for Fold 1 WA border)
    for fi, fr in enumerate(jan_folds[:5]):
        x_mid = 0.5 * (max(xmin + 120.0, band_edges[fi]) + min(xmax - 120.0, band_edges[fi + 1]))
        mx_px = sx(x_mid, bx0)
        nt = int(float(fr.get("n_test", 0)))
        nbuf = int(float(fr.get("n_test_buf100", 0)))
        lbl_y = by0 + (32 if fi == 0 else 18)
        parts.append(
            f'<text x="{mx_px:.1f}" y="{lbl_y}" text-anchor="middle" font-size="10.2" font-weight="bold" '
            f'fill="{fold_accents[fi]}" stroke="#FFFFFF" stroke-width="2.6" paint-order="stroke">Fold {fi + 1}</text>'
        )
        parts.append(
            f'<text x="{mx_px:.1f}" y="{lbl_y + 13}" text-anchor="middle" font-size="8.6" '
            f'fill="#334155" stroke="#FFFFFF" stroke-width="2.2" paint-order="stroke">{fold_names[fi]}</text>'
        )
        parts.append(
            f'<text x="{mx_px:.1f}" y="{by0 + ph - 10}" text-anchor="middle" font-size="8.6" '
            f'fill="#1E293B" stroke="#FFFFFF" stroke-width="2.2" paint-order="stroke">n={nt} (buf:{nbuf})</text>'
        )
    parts.append("</g>")
    parts.append(f'<rect x="{bx0}" y="{by0}" width="{pw}" height="{ph}" fill="none" stroke="{INK}" stroke-width="1.0"/>')

    # Legend below Panel (b)
    ly_b = by0 + ph + 22
    for fi, fr in enumerate(jan_folds[:5]):
        col_i = fi % 3
        row_i = fi // 3
        lx = bx0 + col_i * 192
        ly = ly_b + row_i * 22
        lmin = fval(fr, "lon_min")
        lmax = fval(fr, "lon_max")
        parts.append(f'<rect x="{lx:.1f}" y="{ly - 9:.1f}" width="12" height="10" fill="{fold_fills[fi]}" stroke="{fold_accents[fi]}" stroke-width="0.9"/>')
        parts.append(f'<text x="{lx + 17:.1f}" y="{ly:.1f}" font-size="9.4" fill="{INK}"><tspan font-weight="bold">Fold {fi+1}:</tspan> {lmin:.1f}&#176; to {lmax:.1f}&#176;E</text>')
    # Buffer strip legend item in slot (col 2, row 1)
    lx_buf = bx0 + 2 * 192
    ly_buf = ly_b + 22
    parts.append(f'<rect x="{lx_buf:.1f}" y="{ly_buf - 9:.1f}" width="12" height="10" fill="#475569" fill-opacity="0.28" stroke="#0F172A" stroke-width="0.8" stroke-dasharray="2,1"/>')
    parts.append(f'<text x="{lx_buf + 17:.1f}" y="{ly_buf:.1f}" font-size="9.4" fill="{INK}">&#177;100 km cut corridor (illustr.)</text>')
    parts.append(
        f'<text x="{bx0}" y="{ly_b + 47}" font-size="8.8" fill="{MUTED}">'
        f'Note: {len(st_pts):,} held-out Jan 2023 stations plotted (Jan 2023 total n = {total_jan_st:,}; 23,061 unique CONUS stations over 6 months).</text>'
    )
    parts.append(
        f'<text x="{bx0}" y="{ly_b + 60}" font-size="8.8" fill="{MUTED}">'
        f'Jan 2023 easting quintiles shown (cuts recomputed monthly); shaded &#177;100 km corridors are illustrative, while buf100</text>'
    )
    parts.append(
        f'<text x="{bx0}" y="{ly_b + 72}" font-size="8.8" fill="{MUTED}">'
        f'filters in code by exact Euclidean Albers distance (&#8805; 100 km) to the nearest training station.</text>'
    )

    parts.append("</svg>")
    out_svg = FIG_DIR / "figS1_wbd_huc2_and_folds.svg"
    out_svg.write_text("\n".join(parts), encoding="utf-8")
    print(f"Wrote {out_svg}")


    render_svg_to_png(out_svg, PAPER_FIG_DIR / "figS1_wbd_huc2_and_folds.png", W, H)


def main():
    req = [
        RES_DIR / "ghcn_jan2023_predictions.csv",
        RES_DIR / "ghcn_jan2023_splits.csv",
        RES_DIR / "ghcn_huc2_areal.csv",
        RES_DIR / "ghcn_pit_reliability.csv",
        RES_DIR / "wbd_huc2_conus_boundaries.csv",
        RES_DIR / "ghcn_block_folds.csv",
    ]
    missing = [str(p.relative_to(REPO_ROOT)) for p in req if not p.exists()]
    if missing:
        print("Error: required Section 5 input CSVs are missing; refusing to fabricate provisional plots.", file=sys.stderr)
        print("Missing files:", ", ".join(missing), file=sys.stderr)
        sys.exit(1)

    preds = load_csv(req[0])
    splits = load_csv(req[1])
    huc2 = load_csv(req[2])
    pit = load_csv(req[3])
    bounds = load_csv(req[4])
    folds = load_csv(req[5])
    generate_fig5(preds, splits, huc2)
    generate_fig6(preds, pit)
    generate_figS1(bounds, folds, preds)


if __name__ == "__main__":
    main()
