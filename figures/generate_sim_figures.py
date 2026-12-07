#!/usr/bin/env python3
"""
figures/generate_sim_figures.py
Publication-grade vector figure generator for M2LabOrg/bsp-mgp-paper simulation benchmarks.

  - All data loaded programmatically from results/sim_*.csv (including
    results/sim_conus_map.csv and results/sim_conus_splits.csv) and
    figures/conus_boundaries.py.
  - Paul Tol / Okabe-Ito colorblind-safe palette:
      #0072B2 SB-BPP (Proposed)
      #D55E00 Hard-Partition Gaussian NNGP
      #009E73 Cell-Wise Yeo-Johnson NNGP
      #CC79A7 Global Stationary NNGP
      #E69F00 i.i.d.-Bagged Ablation
      #4D4D4D True Oracle GP
  - Open L-frame axes (left + bottom spines only, subtle #E5E7EB gridlines).
  - ZERO rotated x-axis labels.
  - Synchronized outputs:
      figures/fig1_coverage_calibration.svg
      figures/fig2_extreme_tail_exceedance.svg
      figures/fig3_halo_seam_and_scaling.svg
      figures/fig4_conus_precip_application.svg
      paper/figures/fig{1..4}_*.png (rendered via headless google-chrome + cleanly cropped)
"""

import csv
import math
import os
import pathlib
import subprocess
import sys
from collections import defaultdict
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
PAPER_FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(FIG_DIR))
from conus_boundaries import conus_unit_square_polylines  # noqa: E402

FONT = "Helvetica, Arial, Liberation Sans, DejaVu Sans, sans-serif"

# Okabe-Ito / Paul Tol colorblind-safe palette (exact specification)
PAL = {
    "SB-BPP (Proposed)": "#0072B2",
    "Hard-Partition Gaussian NNGP": "#D55E00",
    "Cell-Wise Yeo-Johnson NNGP": "#009E73",
    "Global Stationary NNGP": "#CC79A7",
    "i.i.d.-Bagged Ablation": "#E69F00",
    "True Oracle GP": "#4D4D4D",
}

INK = "#1A1A1A"
MUTED = "#555555"
GRID = "#E5E7EB"
ROW_GUIDE = "#F1F5F9"
DUMB = "#B0BAC5"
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


def interp_vik(t):
    t = max(0.0, min(1.0, t))
    for i in range(len(VIK_STOPS) - 1):
        t0, c0 = VIK_STOPS[i]
        t1, c1 = VIK_STOPS[i + 1]
        if t <= t1:
            u = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
            r = int(round(c0[0] + u * (c1[0] - c0[0])))
            g = int(round(c0[1] + u * (c1[1] - c0[1])))
            b = int(round(c0[2] + u * (c1[2] - c0[2])))
            return f"#{r:02x}{g:02x}{b:02x}"
    c = VIK_STOPS[-1][1]
    return f"#{c[0]:02x}{c[1]:02x}{c[2]:02x}"


def read_csv(path):
    with open(path, "r", encoding="utf-8", newline="") as f:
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


def svg_square(cx, cy, r, fill, stroke="#FFFFFF", sw=1.0):
    return f'<rect x="{cx-r:.2f}" y="{cy-r:.2f}" width="{2*r:.2f}" height="{2*r:.2f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'


def svg_diamond(cx, cy, r, fill, stroke="#FFFFFF", sw=1.0):
    pts = f"{cx:.2f},{cy-r:.2f} {cx+r:.2f},{cy:.2f} {cx:.2f},{cy+r:.2f} {cx-r:.2f},{cy:.2f}"
    return f'<polygon points="{pts}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'


def svg_triangle(cx, cy, r, fill, stroke="#FFFFFF", sw=1.0):
    h = r * 1.15
    pts = f"{cx:.2f},{cy-h:.2f} {cx+r:.2f},{cy+h*0.72:.2f} {cx-r:.2f},{cy+h*0.72:.2f}"
    return f'<polygon points="{pts}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'


def render_svg_to_png(svg_path, png_path, width_px, height_px):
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
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    im = Image.open(tmp_png)
    # Exact 2x crop corresponding to the SVG canvas (0, 0, 2*width_px, 2*height_px)
    crop_box = (0, 0, min(im.width, width_px * 2), min(im.height, height_px * 2))
    im_cropped = im.crop(crop_box)
    im_cropped.save(png_path, dpi=(300, 300))
    tmp_png.unlink(missing_ok=True)
    print(f"Rendered {png_path.name} ({im_cropped.width}x{im_cropped.height})")


# ---------------------------------------------------------------------------
# Figure 1: 2x2 Cleveland Multiway Dot Plot across Suites 1-4
# ---------------------------------------------------------------------------
def make_fig1(suites_rows, r_suites=500):
    if suites_rows and "R" in suites_rows[0]:
        r_suites = int(float(suites_rows[0]["R"]))
    by_suite = defaultdict(dict)
    for r in suites_rows:
        by_suite[r["suite"]][r["method"]] = r

    panels = [
        ("a", "sharp_jump", "Suite 1: Sharp Jump"),
        ("b", "smooth_nonstationary", "Suite 2: Smooth Nonstationary"),
        ("c", "extreme_right_tail", "Suite 3: Heavy Right Tail"),
        ("d", "multi_regime_cov", "Suite 4: Multi-Regime + Covariates"),
    ]

    methods_6 = [
        "True Oracle GP",
        "SB-BPP (Proposed)",
        "Hard-Partition Gaussian NNGP",
        "Cell-Wise Yeo-Johnson NNGP",
        "Global Stationary NNGP",
        "i.i.d.-Bagged Ablation",
    ]
    short_6 = {
        "True Oracle GP": "True Oracle GP",
        "SB-BPP (Proposed)": "SB-BPP (Proposed)",
        "Hard-Partition Gaussian NNGP": "Hard-Partition NNGP",
        "Cell-Wise Yeo-Johnson NNGP": "Cell-Wise YJ NNGP",
        "Global Stationary NNGP": "Global Stationary NNGP",
        "i.i.d.-Bagged Ablation": "i.i.d.-Bagged Ablation",
    }

    W, H = 1120, 565
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="{FONT}">',
        '<rect width="100%" height="100%" fill="#FFFFFF"/>',
    ]

    # Top Legend (generous >= 18px clearance)
    lx_c = 580
    parts.append(f'<circle cx="{lx_c - 320}" cy="22" r="5.0" fill="{PAL["SB-BPP (Proposed)"]}" stroke="#FFFFFF" stroke-width="1.0"/>')
    parts.append(f'<line x1="{lx_c - 333}" y1="22" x2="{lx_c - 307}" y2="22" stroke="{PAL["SB-BPP (Proposed)"]}" stroke-width="1.8"/>')
    parts.append(f'<text x="{lx_c - 300}" y="26" font-size="11" fill="{INK}">Areal Mean 95% Cov. (&#177;1.96 MCSE)</text>')

    parts.append(f'<line x1="{lx_c - 58}" y1="22" x2="{lx_c - 32}" y2="22" stroke="{MUTED}" stroke-width="1.8"/>')
    parts.append(svg_square(lx_c - 45, 22, 4.4, "#FFFFFF", MUTED, 1.8))
    parts.append(f'<text x="{lx_c - 24}" y="26" font-size="11" fill="{INK}">Observation Y 95% Cov. (&#177;1.96 MCSE)</text>')

    parts.append(f'<line x1="{lx_c + 215}" y1="15" x2="{lx_c + 215}" y2="29" stroke="{INK}" stroke-width="1.3" stroke-dasharray="4,3"/>')
    parts.append(f'<text x="{lx_c + 223}" y="26" font-size="11" fill="{INK}">Nominal 95% Target</text>')

    # 2x2 Geometry
    # Col 0: left_lbl=168, plot_w=280, right_col=120 -> ends around 568
    # Col 1: left_lbl=592, plot_w=280, right_col=120 -> ends around 992 + 120 = 1112
    col_x = [172, 646]
    row_y = [74, 336]
    pw, ph = 290, 174
    num_col_off = 12  # offset from right edge of plot to numeric columns
    xmin, xmax = 70.0, 100.0
    nm = len(methods_6)
    row_step = ph / nm

    def sx(pct):
        return (pct - xmin) / (xmax - xmin) * pw

    for p_idx, (pletter, sname, stitle) in enumerate(panels):
        c_idx = p_idx % 2
        r_idx = p_idx // 2
        px = col_x[c_idx]
        py = row_y[r_idx]
        sdata = by_suite[sname]

        # Panel header
        parts.append(f'<text x="{px}" y="{py - 16}" font-size="13" font-weight="bold" fill="{INK}">({pletter})</text>')
        parts.append(f'<text x="{px + 22}" y="{py - 16}" font-size="12" font-weight="600" fill="{INK}">{xml_esc(stitle)}</text>')

        # Column headers for right-hand numeric summary
        nc_x1 = px + pw + num_col_off
        nc_x2 = nc_x1 + 56
        parts.append(f'<text x="{nc_x1 + 20}" y="{py - 10}" text-anchor="end" font-size="9.5" font-weight="600" fill="{MUTED}">W/cal</text>')
        parts.append(f'<text x="{nc_x2 + 42}" y="{py - 10}" text-anchor="end" font-size="9.5" font-weight="600" fill="{MUTED}">ArWink95</text>')

        # Subtle highlight band for SB-BPP row (index 1)
        sb_y = py + 1 * row_step
        parts.append(f'<rect x="{px}" y="{sb_y:.1f}" width="{pw + 114}" height="{row_step:.1f}" fill="{BAND_SB}"/>')

        # Target +/- 2% gentle tint around 95% [93%, 97%] or gridlines
        for tv in [70, 75, 80, 85, 90, 95, 100]:
            xx = px + sx(tv)
            parts.append(f'<line x1="{xx:.1f}" y1="{py}" x2="{xx:.1f}" y2="{py + ph}" stroke="{GRID}" stroke-width="0.7"/>')
            parts.append(f'<line x1="{xx:.1f}" y1="{py + ph}" x2="{xx:.1f}" y2="{py + ph + 4}" stroke="{INK}" stroke-width="0.9"/>')
            parts.append(f'<text x="{xx:.1f}" y="{py + ph + 16}" text-anchor="middle" font-size="10" fill="{MUTED}">{tv}%</text>')

        # Nominal 95% dashed line
        x95 = px + sx(95.0)
        parts.append(f'<line x1="{x95:.1f}" y1="{py}" x2="{x95:.1f}" y2="{py + ph}" stroke="{INK}" stroke-width="1.3" stroke-dasharray="4,3"/>')

        # Open L-frame spines
        parts.append(f'<line x1="{px}" y1="{py}" x2="{px}" y2="{py + ph}" stroke="{INK}" stroke-width="1.0"/>')
        parts.append(f'<line x1="{px}" y1="{py + ph}" x2="{px + pw}" y2="{py + ph}" stroke="{INK}" stroke-width="1.0"/>')

        for i, m in enumerate(methods_6):
            yc = py + (i + 0.5) * row_step
            is_sb = (m == "SB-BPP (Proposed)")
            col = PAL[m]
            parts.append(f'<line x1="{px}" y1="{yc:.1f}" x2="{px + pw}" y2="{yc:.1f}" stroke="{ROW_GUIDE}" stroke-width="0.8"/>')

            # Method labels on the left of column 0
            if c_idx == 0:
                fw = "bold" if is_sb else "normal"
                lbl_col = col if is_sb else INK
                parts.append(f'<text x="{px - 10}" y="{yc + 3.5:.1f}" text-anchor="end" font-size="10.5" font-weight="{fw}" fill="{lbl_col}">{xml_esc(short_6[m])}</text>')

            row = sdata.get(m)
            if not row:
                continue

            ar_cov = 100.0 * fval(row, "ArCov95")
            ar_mcse = 100.0 * fval(row, "ArCov95_MCSE")
            y_cov = 100.0 * fval(row, "YCov95")
            y_mcse = 100.0 * fval(row, "YCov95_MCSE")
            wcal = fval(row, "ArWcal")
            arwink = fval(row, "ArWinkler95")

            # YCov95 (open square + 1.96*MCSE error bar, shifted slightly up/down if close to ArCov95)
            dy_y = -4.2 if abs(y_cov - ar_cov) < 2.2 else 0.0
            dy_a = 4.2 if abs(y_cov - ar_cov) < 2.2 else 0.0

            if y_cov >= xmin:
                yx = px + sx(min(y_cov, xmax))
                yx_lo = px + sx(max(xmin, y_cov - 1.96 * y_mcse))
                yx_hi = px + sx(min(xmax, y_cov + 1.96 * y_mcse))
                parts.append(f'<line x1="{yx_lo:.1f}" y1="{yc + dy_y:.1f}" x2="{yx_hi:.1f}" y2="{yc + dy_y:.1f}" stroke="{col}" stroke-width="1.5"/>')
                parts.append(svg_square(yx, yc + dy_y, 3.9, "#FFFFFF", col, 1.7))

            # ArCov95 (filled circle + 1.96*MCSE error bar)
            if ar_cov >= xmin:
                ax_p = px + sx(min(ar_cov, xmax))
                ax_lo = px + sx(max(xmin, ar_cov - 1.96 * ar_mcse))
                ax_hi = px + sx(min(xmax, ar_cov + 1.96 * ar_mcse))
                parts.append(f'<line x1="{ax_lo:.1f}" y1="{yc + dy_a:.1f}" x2="{ax_hi:.1f}" y2="{yc + dy_a:.1f}" stroke="{col}" stroke-width="{"2.2" if is_sb else "1.7"}"/>')
                parts.append(f'<line x1="{ax_lo:.1f}" y1="{yc + dy_a - 2.5:.1f}" x2="{ax_lo:.1f}" y2="{yc + dy_a + 2.5:.1f}" stroke="{col}" stroke-width="1.2"/>')
                parts.append(f'<line x1="{ax_hi:.1f}" y1="{yc + dy_a - 2.5:.1f}" x2="{ax_hi:.1f}" y2="{yc + dy_a + 2.5:.1f}" stroke="{col}" stroke-width="1.2"/>')
                parts.append(f'<circle cx="{ax_p:.1f}" cy="{yc + dy_a:.1f}" r="{"5.2" if is_sb else "4.5"}" fill="{col}" stroke="#FFFFFF" stroke-width="1.0"/>')
            else:
                # Off-scale left break/arrow annotation for coverage below xmin
                parts.append(f'<line x1="{px + 24:.1f}" y1="{yc + dy_a:.1f}" x2="{px + 5:.1f}" y2="{yc + dy_a:.1f}" stroke="{col}" stroke-width="1.8"/>')
                parts.append(f'<polygon points="{px + 2:.1f},{yc + dy_a:.1f} {px + 9:.1f},{yc + dy_a - 3.2:.1f} {px + 9:.1f},{yc + dy_a + 3.2:.1f}" fill="{col}"/>')
                parts.append(f'<text x="{px + 28:.1f}" y="{yc + dy_a + 3.2:.1f}" font-size="9.5" font-weight="600" fill="{col}">Ar: {ar_cov:.1f}%</text>')

            # Right-hand numeric values (W/cal and ArWinkler95)
            fw_n = "bold" if is_sb else "normal"
            col_n = col if is_sb else INK
            parts.append(f'<text x="{nc_x1 + 20}" y="{yc + 3.5:.1f}" text-anchor="end" font-size="10" font-weight="{fw_n}" fill="{col_n}">{wcal:.2f}</text>')
            parts.append(f'<text x="{nc_x2 + 42}" y="{yc + 3.5:.1f}" text-anchor="end" font-size="10" font-weight="{fw_n}" fill="{col_n}">{arwink:.3f}</text>')

        if r_idx == 1:
            parts.append(f'<text x="{px + pw/2:.1f}" y="{py + ph + 35}" text-anchor="middle" font-size="10.8" fill="{INK}">Empirical 95% coverage (%, rescaled 70%&#8211;100%)</text>')

    parts.append("</svg>")
    svg_path = FIG_DIR / "fig1_coverage_calibration.svg"
    svg_path.write_text("\n".join(parts), encoding="utf-8")

    render_svg_to_png(svg_path, PAPER_FIG_DIR / "fig1_coverage_calibration.png", W, H)


# ---------------------------------------------------------------------------
# Figure 2: Extreme Tail Exceedance (Suite 3 Dumbbell) + Prop 3.1 Collapse
# ---------------------------------------------------------------------------
def make_fig2(suites_rows, fact_rows, r_fact=500):
    if fact_rows and "R" in fact_rows[0]:
        r_fact = int(float(fact_rows[0]["R"]))
    s3 = {r["method"]: r for r in suites_rows if r["suite"] == "extreme_right_tail"}
    methods_6 = [
        "SB-BPP (Proposed)",
        "i.i.d.-Bagged Ablation",
        "True Oracle GP",
        "Hard-Partition Gaussian NNGP",
        "Cell-Wise Yeo-Johnson NNGP",
        "Global Stationary NNGP",
    ]
    short_6 = {
        "SB-BPP (Proposed)": "SB-BPP (Proposed)",
        "i.i.d.-Bagged Ablation": "i.i.d.-Bagged Ablation",
        "True Oracle GP": "True Oracle GP",
        "Hard-Partition Gaussian NNGP": "Hard-Partition NNGP",
        "Cell-Wise Yeo-Johnson NNGP": "Cell-Wise YJ NNGP",
        "Global Stationary NNGP": "Global Stationary NNGP",
    }

    W, H = 1140, 400
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="{FONT}">',
        '<rect width="100%" height="100%" fill="#FFFFFF"/>',
    ]

    # --- Panel (a): Suite 3 Asymmetric Tail Calibration Dumbbell Plot ---
    ax0, ay0, aw, ah = 172, 82, 290, 240
    max_pct = 5.5
    nm = len(methods_6)
    row_step = ah / nm

    parts.append(f'<text x="{ax0}" y="{ay0 - 50}" font-size="13" font-weight="bold" fill="{INK}">(a)</text>')
    parts.append(f'<text x="{ax0 + 24}" y="{ay0 - 50}" font-size="12" font-weight="600" fill="{INK}">Suite 3: Heavy Right-Tail Asymmetric Miscoverage</text>')

    # Legend cleanly above Panel (a), strictly within ax0..ax0+aw
    parts.append(f'<circle cx="{ax0 + 6}" cy="{ay0 - 26}" r="4.3" fill="#FFFFFF" stroke="{INK}" stroke-width="1.9"/>')
    parts.append(f'<text x="{ax0 + 15}" y="{ay0 - 22.5}" font-size="9.8" fill="{INK}">Lower 2.5%</text>')
    parts.append(f'<circle cx="{ax0 + 92}" cy="{ay0 - 26}" r="4.6" fill="{INK}" stroke="#FFFFFF" stroke-width="0.9"/>')
    parts.append(f'<text x="{ax0 + 101}" y="{ay0 - 22.5}" font-size="9.8" fill="{INK}">Upper 2.5%</text>')
    parts.append(f'<line x1="{ax0 + 178}" y1="{ay0 - 26}" x2="{ax0 + 196}" y2="{ay0 - 26}" stroke="{INK}" stroke-width="1.2" stroke-dasharray="4,3"/>')
    parts.append(f'<text x="{ax0 + 201}" y="{ay0 - 22.5}" font-size="9.8" fill="{INK}">Nominal 2.5%</text>')

    # Right numeric headers (well clear of legend)
    nx1 = ax0 + aw + 18
    parts.append(f'<text x="{nx1}" y="{ay0 - 10}" font-size="9.5" font-weight="600" fill="{MUTED}">Pinb99 / YWink95</text>')

    # SB-BPP focal row highlight
    parts.append(f'<rect x="{ax0}" y="{ay0}" width="{aw + 120}" height="{row_step:.1f}" fill="{BAND_SB}"/>')

    # Nominal 2.5% vertical line + subtle [2%, 3%] band
    x20 = ax0 + (2.0 / max_pct) * aw
    x25 = ax0 + (2.5 / max_pct) * aw
    x30 = ax0 + (3.0 / max_pct) * aw
    parts.append(f'<rect x="{x20:.1f}" y="{ay0}" width="{x30 - x20:.1f}" height="{ah}" fill="{TARGET_ZONE}"/>')
    for v in [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]:
        xx = ax0 + (v / max_pct) * aw
        parts.append(f'<line x1="{xx:.1f}" y1="{ay0}" x2="{xx:.1f}" y2="{ay0 + ah}" stroke="{GRID}" stroke-width="0.7"/>')
        parts.append(f'<line x1="{xx:.1f}" y1="{ay0 + ah}" x2="{xx:.1f}" y2="{ay0 + ah + 4}" stroke="{INK}" stroke-width="0.9"/>')
        parts.append(f'<text x="{xx:.1f}" y="{ay0 + ah + 16}" text-anchor="middle" font-size="10" fill="{MUTED}">{v:.0f}%</text>')
    parts.append(f'<line x1="{x25:.1f}" y1="{ay0}" x2="{x25:.1f}" y2="{ay0 + ah}" stroke="{INK}" stroke-width="1.2" stroke-dasharray="4,3"/>')

    # Open L-frame
    parts.append(f'<line x1="{ax0}" y1="{ay0}" x2="{ax0}" y2="{ay0 + ah}" stroke="{INK}" stroke-width="1.0"/>')
    parts.append(f'<line x1="{ax0}" y1="{ay0 + ah}" x2="{ax0 + aw}" y2="{ay0 + ah}" stroke="{INK}" stroke-width="1.0"/>')

    for i, m in enumerate(methods_6):
        yc = ay0 + (i + 0.5) * row_step
        is_sb = (m == "SB-BPP (Proposed)")
        mcol = PAL[m]
        parts.append(f'<line x1="{ax0}" y1="{yc:.1f}" x2="{ax0 + aw}" y2="{yc:.1f}" stroke="{ROW_GUIDE}" stroke-width="0.8"/>')
        parts.append(f'<text x="{ax0 - 10}" y="{yc + 3.5:.1f}" text-anchor="end" font-size="10.5" font-weight="{"bold" if is_sb else "normal"}" fill="{mcol if is_sb else INK}">{xml_esc(short_6[m])}</text>')

        r = s3.get(m)
        if not r:
            continue
        ml = 100.0 * fval(r, "MissLo25")
        mh = 100.0 * fval(r, "MissHi25")
        p99 = fval(r, "Pinb99")
        yw = fval(r, "YWinkler95")
        xl = ax0 + (ml / max_pct) * aw
        xh = ax0 + (mh / max_pct) * aw
        parts.append(f'<line x1="{xl:.1f}" y1="{yc:.1f}" x2="{xh:.1f}" y2="{yc:.1f}" stroke="{mcol}" stroke-width="{"2.4" if is_sb else "1.8"}"/>')
        parts.append(f'<circle cx="{xl:.1f}" cy="{yc:.1f}" r="4.5" fill="#FFFFFF" stroke="{mcol}" stroke-width="2.0"/>')
        parts.append(f'<circle cx="{xh:.1f}" cy="{yc:.1f}" r="4.8" fill="{mcol}" stroke="#FFFFFF" stroke-width="0.9"/>')
        parts.append(f'<text x="{nx1}" y="{yc + 3.5:.1f}" font-size="9.8" font-weight="{"bold" if is_sb else "normal"}" fill="{mcol if is_sb else INK}">{p99:.4f} / {yw:.2f}</text>')

    parts.append(f'<text x="{ax0 + aw/2:.1f}" y="{ay0 + ah + 36}" text-anchor="middle" font-size="10.8" fill="{INK}">Tail miscoverage rate (%, nominal 2.5% each)</text>')

    # --- Panel (b): Prop 3.1 Mixed-Domain Density Collapse (L/ell = 6.0) ---
    bx0, by0, bw, bh = 665, 82, 325, 240
    parts.append(f'<text x="{bx0}" y="{by0 - 50}" font-size="13" font-weight="bold" fill="{INK}">(b)</text>')
    parts.append(f'<text x="{bx0 + 24}" y="{by0 - 50}" font-size="12" font-weight="600" fill="{INK}">Prop. 3.1 Mixed-Domain Density Collapse (L/&#8467; = 6.0)</text>')

    # Inline legend above Panel (b)
    parts.append(f'<line x1="{bx0}" y1="{by0 - 26}" x2="{bx0 + 22}" y2="{by0 - 26}" stroke="{PAL["SB-BPP (Proposed)"]}" stroke-width="2.2"/>')
    parts.append(f'<circle cx="{bx0 + 11}" cy="{by0 - 26}" r="4.0" fill="{PAL["SB-BPP (Proposed)"]}"/>')
    parts.append(f'<text x="{bx0 + 28}" y="{by0 - 22.5}" font-size="10" fill="{INK}">SB-BPP (Proposed)</text>')

    parts.append(f'<line x1="{bx0 + 135}" y1="{by0 - 26}" x2="{bx0 + 157}" y2="{by0 - 26}" stroke="{PAL["i.i.d.-Bagged Ablation"]}" stroke-width="2.2" stroke-dasharray="5,3"/>')
    parts.append(svg_square(bx0 + 146, by0 - 26, 3.8, PAL["i.i.d.-Bagged Ablation"], "#FFFFFF", 0.8))
    parts.append(f'<text x="{bx0 + 163}" y="{by0 - 22.5}" font-size="10" fill="{INK}">i.i.d.-Bagged</text>')

    parts.append(f'<text x="{bx0 + 246}" y="{by0 - 22.5}" font-size="9.5" fill="{MUTED}">Solid: Gauss | Dash: t&#8326;</text>')

    ymin_b, ymax_b = 30.0, 100.0
    ns = [800, 1600, 3200]
    lx_min, lx_max = math.log2(650.0), math.log2(4000.0)

    def bx(n_val):
        return bx0 + (math.log2(n_val) - lx_min) / (lx_max - lx_min) * bw

    def by(cov_pct):
        return by0 + (1.0 - (cov_pct - ymin_b) / (ymax_b - ymin_b)) * bh

    # Gridlines & Ticks
    for yv in [30, 40, 50, 60, 70, 80, 90, 100]:
        yy = by(yv)
        parts.append(f'<line x1="{bx0}" y1="{yy:.1f}" x2="{bx0 + bw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="0.7"/>')
        parts.append(f'<line x1="{bx0 - 4}" y1="{yy:.1f}" x2="{bx0}" y2="{yy:.1f}" stroke="{INK}" stroke-width="0.9"/>')
        parts.append(f'<text x="{bx0 - 8}" y="{yy + 3.5:.1f}" text-anchor="end" font-size="10" fill="{MUTED}">{yv}%</text>')
    for nv in ns:
        xx = bx(nv)
        parts.append(f'<line x1="{xx:.1f}" y1="{by0}" x2="{xx:.1f}" y2="{by0 + bh}" stroke="{GRID}" stroke-width="0.7"/>')
        parts.append(f'<line x1="{xx:.1f}" y1="{by0 + bh}" x2="{xx:.1f}" y2="{by0 + bh + 4}" stroke="{INK}" stroke-width="0.9"/>')
        parts.append(f'<text x="{xx:.1f}" y="{by0 + bh + 16}" text-anchor="middle" font-size="10" fill="{MUTED}">{nv:,}</text>')

    # Nominal 95% dashed line
    y95 = by(95.0)
    parts.append(f'<line x1="{bx0}" y1="{y95:.1f}" x2="{bx0 + bw}" y2="{y95:.1f}" stroke="{INK}" stroke-width="1.2" stroke-dasharray="4,3"/>')
    parts.append(f'<text x="{bx0 + 6}" y="{y95 - 5:.1f}" font-size="9.5" fill="{INK}">Nominal 95%</text>')

    # Open L-frame
    parts.append(f'<line x1="{bx0}" y1="{by0}" x2="{bx0}" y2="{by0 + bh}" stroke="{INK}" stroke-width="1.0"/>')
    parts.append(f'<line x1="{bx0}" y1="{by0 + bh}" x2="{bx0 + bw}" y2="{by0 + bh}" stroke="{INK}" stroke-width="1.0"/>')

    # Filter factorial rows for L_over_ell == 6.0
    sub = [r for r in fact_rows if abs(fval(r, "L_over_ell") - 6.0) < 1e-6]
    # Curve definitions: (method, noise, color, dash, label y-offset, label)
    curves = [
        ("SB-BPP (Proposed)", "Gaussian", PAL["SB-BPP (Proposed)"], "", -6, "SB-BPP (Gauss)"),
        ("SB-BPP (Proposed)", "HeavyTail_t6", PAL["SB-BPP (Proposed)"], "4,3", 9, "SB-BPP (t6)"),
        ("i.i.d.-Bagged Ablation", "Gaussian", PAL["i.i.d.-Bagged Ablation"], "", 10, "i.i.d. (Gauss)"),
        ("i.i.d.-Bagged Ablation", "HeavyTail_t6", PAL["i.i.d.-Bagged Ablation"], "4,3", -7, "i.i.d. (t6)"),
    ]
    for meth, noise, col, dash, y_off, dlbl in curves:
        pts = sorted(
            [r for r in sub if r["method"] == meth and r["noise"] == noise],
            key=lambda r: fval(r, "n"),
        )
        if not pts:
            continue
        dx_j = -5 if noise == "Gaussian" else 5
        poly = " ".join(
            f"{bx(fval(r, 'n')) + dx_j:.1f},{by(100.0 * fval(r, 'mu_bar_cov95')):.1f}"
            for r in pts
        )
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.1"{dash_attr} points="{poly}"/>')
        for r in pts:
            nv = fval(r, "n")
            cov = 100.0 * fval(r, "mu_bar_cov95")
            mcse = 100.0 * fval(r, "mu_bar_cov95_MCSE")
            xx = bx(nv) + dx_j
            yy = by(cov)
            y_lo = by(max(ymin_b, cov - 1.96 * mcse))
            y_hi = by(min(ymax_b, cov + 1.96 * mcse))
            parts.append(f'<line x1="{xx:.1f}" y1="{y_lo:.1f}" x2="{xx:.1f}" y2="{y_hi:.1f}" stroke="{col}" stroke-width="1.4"/>')
            if meth == "SB-BPP (Proposed)":
                if noise == "Gaussian":
                    parts.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="4.5" fill="{col}" stroke="#FFFFFF" stroke-width="0.9"/>')
                else:
                    parts.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="4.2" fill="#FFFFFF" stroke="{col}" stroke-width="1.8"/>')
            else:
                if noise == "Gaussian":
                    parts.append(svg_square(xx, yy, 4.0, col, "#FFFFFF", 0.9))
                else:
                    parts.append(svg_square(xx, yy, 3.8, "#FFFFFF", col, 1.8))

        # Direct endpoint label cleanly clear of both markers at n=3200
        last = pts[-1]
        cov_last = 100.0 * fval(last, "mu_bar_cov95")
        lx = bx(fval(last, "n")) + 14
        ly = by(cov_last) + y_off
        parts.append(f'<text x="{lx:.1f}" y="{ly:.1f}" font-size="9.5" font-weight="600" fill="{col}">{xml_esc(dlbl)} ({cov_last:.1f}%)</text>')

    parts.append(f'<text x="{bx0 + bw/2:.1f}" y="{by0 + bh + 36}" text-anchor="middle" font-size="10.8" fill="{INK}">Sample size n (infill density increases left to right)</text>')
    parts.append(f'<text x="{bx0 - 44}" y="{by0 + bh/2:.1f}" text-anchor="middle" font-size="10.8" fill="{INK}" transform="rotate(-90 {bx0 - 44},{by0 + bh/2:.1f})">Target &#956;&#772; 95% coverage (%)</text>')

    parts.append("</svg>")
    svg_path = FIG_DIR / "fig2_extreme_tail_exceedance.svg"
    svg_path.write_text("\n".join(parts), encoding="utf-8")

    render_svg_to_png(svg_path, PAPER_FIG_DIR / "fig2_extreme_tail_exceedance.png", W, H)


# ---------------------------------------------------------------------------
# Figure 3: Smooth-Seam & Cliff Adaptation + Log-Log Runtime Scaling
# ---------------------------------------------------------------------------
def make_fig3(suites_rows, diag_rows, scaling_rows):
    by_suite = defaultdict(dict)
    for r in suites_rows:
        by_suite[r["suite"]][r["method"]] = r
    diag = {r["suite"]: r for r in diag_rows}

    methods_a = [
        "True Oracle GP",
        "SB-BPP (Proposed)",
        "Hard-Partition Gaussian NNGP",
        "Cell-Wise Yeo-Johnson NNGP",
        "Global Stationary NNGP",
    ]
    short_a = {
        "True Oracle GP": "True Oracle GP",
        "SB-BPP (Proposed)": "SB-BPP (Proposed)",
        "Hard-Partition Gaussian NNGP": "Hard-Partition NNGP",
        "Cell-Wise Yeo-Johnson NNGP": "Cell-Wise YJ NNGP",
        "Global Stationary NNGP": "Global Stationary NNGP",
    }

    # Exact BCH cliff detection rates from sim_diagnostics.csv
    d1 = diag["sharp_jump"]
    d2 = diag["smooth_nonstationary"]
    rate_s1 = 100.0 * int(d1["center_cliff_s_gt_05_cnt"]) / int(d1["n_center_evals"])
    rate_s2 = 100.0 * int(d2["center_cliff_s_gt_05_cnt"]) / int(d2["n_center_evals"])

    # Determine clean x-axis bounds for Panel (a) across all 5 methods
    all_seam = []
    for m in methods_a:
        all_seam.append(fval(by_suite["smooth_nonstationary"][m], "SeamRMSE_Disc"))
        all_seam.append(fval(by_suite["sharp_jump"][m], "SeamRMSE_Disc"))
    rmin = 0.24
    rmax_raw = max(all_seam)
    rmax = max(0.42, math.ceil((rmax_raw + 0.03) * 25.0) / 25.0)
    # Build clean 0.04-step or 0.05-step ticks
    tick_step = 0.04 if (rmax - rmin) <= 0.20 else 0.05
    ticks_a = []
    tv = rmin
    while tv <= rmax + 1e-9:
        ticks_a.append(round(tv, 2))
        tv += tick_step

    W, H = 1160, 415
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="{FONT}">',
        '<rect width="100%" height="100%" fill="#FFFFFF"/>',
    ]

    # --- Panel (a): SeamRMSE_Disc across Suite 2 (Smooth) and Suite 1 (Sharp Jump) ---
    ax0, ay0, aw, ah = 170, 82, 345, 250
    nm = len(methods_a)
    row_step = ah / nm

    parts.append(f'<text x="{ax0}" y="{ay0 - 50}" font-size="13" font-weight="bold" fill="{INK}">(a)</text>')
    parts.append(f'<text x="{ax0 + 24}" y="{ay0 - 50}" font-size="12" font-weight="600" fill="{INK}">Boundary Seam RMSE around Discovered Cuts</text>')

    # Neutral shape-consistent legend matching all 5 rows
    parts.append(f'<circle cx="{ax0 + 8}" cy="{ay0 - 26}" r="4.6" fill="{INK}" stroke="#FFFFFF" stroke-width="0.9"/>')
    parts.append(f'<text x="{ax0 + 18}" y="{ay0 - 22.5}" font-size="10" fill="{INK}">Suite 2 Smooth (false cliff: {rate_s2:.2f}%)</text>')
    parts.append(svg_diamond(ax0 + 216, ay0 - 26, 5.2, "#FFFFFF", INK, 1.8))
    parts.append(f'<text x="{ax0 + 226}" y="{ay0 - 22.5}" font-size="10" fill="{INK}">Suite 1 Cliff (det.: {rate_s1:.1f}%)</text>')

    # Highlight SB-BPP row (index 1)
    parts.append(f'<rect x="{ax0}" y="{ay0 + 1*row_step:.1f}" width="{aw}" height="{row_step:.1f}" fill="{BAND_SB}"/>')

    for rv in ticks_a:
        xx = ax0 + (rv - rmin) / (rmax - rmin) * aw
        parts.append(f'<line x1="{xx:.1f}" y1="{ay0}" x2="{xx:.1f}" y2="{ay0 + ah}" stroke="{GRID}" stroke-width="0.7"/>')
        parts.append(f'<line x1="{xx:.1f}" y1="{ay0 + ah}" x2="{xx:.1f}" y2="{ay0 + ah + 4}" stroke="{INK}" stroke-width="0.9"/>')
        parts.append(f'<text x="{xx:.1f}" y="{ay0 + ah + 16}" text-anchor="middle" font-size="10" fill="{MUTED}">{rv:.2f}</text>')

    parts.append(f'<line x1="{ax0}" y1="{ay0}" x2="{ax0}" y2="{ay0 + ah}" stroke="{INK}" stroke-width="1.0"/>')
    parts.append(f'<line x1="{ax0}" y1="{ay0 + ah}" x2="{ax0 + aw}" y2="{ay0 + ah}" stroke="{INK}" stroke-width="1.0"/>')

    for i, m in enumerate(methods_a):
        yc = ay0 + (i + 0.5) * row_step
        is_sb = (m == "SB-BPP (Proposed)")
        mcol = PAL[m]
        parts.append(f'<line x1="{ax0}" y1="{yc:.1f}" x2="{ax0 + aw}" y2="{yc:.1f}" stroke="{ROW_GUIDE}" stroke-width="0.8"/>')
        if m == "Global Stationary NNGP":
            parts.append(f'<text x="{ax0 - 10}" y="{yc - 1.5:.1f}" text-anchor="end" font-size="10.5" font-weight="normal" fill="{INK}">{xml_esc(short_a[m])}</text>')
            parts.append(f'<text x="{ax0 - 10}" y="{yc + 10.5:.1f}" text-anchor="end" font-size="8.8" font-style="italic" fill="{MUTED}">overall RMSE (no cuts)</text>')
        else:
            parts.append(f'<text x="{ax0 - 10}" y="{yc + 3.5:.1f}" text-anchor="end" font-size="10.5" font-weight="{"bold" if is_sb else "normal"}" fill="{mcol if is_sb else INK}">{xml_esc(short_a[m])}</text>')

        s2_rmse = fval(by_suite["smooth_nonstationary"][m], "SeamRMSE_Disc")
        s1_rmse = fval(by_suite["sharp_jump"][m], "SeamRMSE_Disc")
        x2 = ax0 + (s2_rmse - rmin) / (rmax - rmin) * aw
        x1 = ax0 + (s1_rmse - rmin) / (rmax - rmin) * aw

        parts.append(f'<line x1="{min(x1, x2):.1f}" y1="{yc:.1f}" x2="{max(x1, x2):.1f}" y2="{yc:.1f}" stroke="{mcol if is_sb else DUMB}" stroke-width="{"2.2" if is_sb else "1.8"}"/>')
        parts.append(f'<circle cx="{x2:.1f}" cy="{yc:.1f}" r="5.0" fill="{mcol}" stroke="#FFFFFF" stroke-width="1.0"/>')
        parts.append(svg_diamond(x1, yc, 5.4, "#FFFFFF", mcol, 1.8))

        # Direct numeric tags cleanly placed left/right of dumbbell ends
        x_left = min(x1, x2)
        x_right = max(x1, x2)
        v_left = s2_rmse if x2 <= x1 else s1_rmse
        v_right = s1_rmse if x2 <= x1 else s2_rmse
        if abs(x_right - x_left) > 22:
            parts.append(f'<text x="{x_left - 7:.1f}" y="{yc + 3.2:.1f}" text-anchor="end" font-size="9.2" fill="{INK}">{v_left:.3f}</text>')
            parts.append(f'<text x="{x_right + 7:.1f}" y="{yc + 3.2:.1f}" text-anchor="start" font-size="9.2" fill="{INK}">{v_right:.3f}</text>')
        else:
            parts.append(f'<text x="{x_right + 8:.1f}" y="{yc + 3.2:.1f}" text-anchor="start" font-size="9.2" fill="{INK}">{s2_rmse:.3f} / {s1_rmse:.3f}</text>')

    parts.append(f'<text x="{ax0 + aw/2:.1f}" y="{ay0 + ah + 36}" text-anchor="middle" font-size="10.8" fill="{INK}">Discovered-cut seam RMSE (lower is better)</text>')

    # --- Panel (b): Log-Log Wall-Clock Runtime Scaling ---
    bx0, by0, bw, bh = 620, 82, 315, 250
    raw_cpu = scaling_rows[0].get("cpu_model", "CPU").strip() if scaling_rows else "CPU"
    omp_thr = scaling_rows[0].get("omp_threads", "4").strip() if scaling_rows else "4"
    r_scale = int(float(scaling_rows[0].get("R", 10))) if scaling_rows else 10
    # Compact clean CPU display string
    short_cpu = raw_cpu.replace("(R)", "").replace("(TM)", "").replace("CPU ", "").replace("  ", " ").strip()
    if len(short_cpu) > 36:
        short_cpu = short_cpu[:36].rsplit(" ", 1)[0]
    hw_subtitle = f"Hardware: {short_cpu}, {omp_thr} OpenMP threads"

    parts.append(f'<text x="{bx0}" y="{by0 - 50}" font-size="13" font-weight="bold" fill="{INK}">(b)</text>')
    parts.append(f'<text x="{bx0 + 24}" y="{by0 - 50}" font-size="12" font-weight="600" fill="{INK}">Log&#8211;Log Wall-Clock Runtime Scaling (R = {r_scale})</text>')
    parts.append(f'<text x="{bx0 + 24}" y="{by0 - 30}" font-size="10" fill="{MUTED}">{xml_esc(hw_subtitle)}</text>')

    series_data = defaultdict(list)
    all_ts = []
    for r in scaling_rows:
        key = (r["method"], r["loo_mode"])
        ts = fval(r, "total_ms") / 1000.0
        series_data[key].append((fval(r, "n"), ts, fval(r, "total_ms_MCSE") / 1000.0))
        all_ts.append(ts)

    lx_min, lx_max = math.log10(1300.0), math.log10(31000.0)
    tmin_obs = min(all_ts) if all_ts else 0.05
    tmax_obs = max(all_ts) if all_ts else 1.0
    ly_min = math.log10(min(0.035, tmin_obs * 0.72))
    ly_max = math.log10(max(1.20, tmax_obs * 1.45))

    def sx_b(nv):
        return bx0 + (math.log10(nv) - lx_min) / (lx_max - lx_min) * bw

    def sy_b(ts):
        return by0 + (1.0 - (math.log10(ts) - ly_min) / (ly_max - ly_min)) * bh

    # Grid & Ticks
    for nv, nlbl in [(1600, "1.6k"), (3200, "3.2k"), (6400, "6.4k"), (12800, "12.8k"), (25000, "25k")]:
        xx = sx_b(nv)
        parts.append(f'<line x1="{xx:.1f}" y1="{by0}" x2="{xx:.1f}" y2="{by0 + bh}" stroke="{GRID}" stroke-width="0.7"/>')
        parts.append(f'<line x1="{xx:.1f}" y1="{by0 + bh}" x2="{xx:.1f}" y2="{by0 + bh + 4}" stroke="{INK}" stroke-width="0.9"/>')
        parts.append(f'<text x="{xx:.1f}" y="{by0 + bh + 16}" text-anchor="middle" font-size="10" fill="{MUTED}">{nlbl}</text>')
    cand_yt = [(0.02, "0.02"), (0.05, "0.05"), (0.1, "0.10"), (0.2, "0.20"), (0.5, "0.50"), (1.0, "1.00"), (2.0, "2.00"), (5.0, "5.00")]
    for tv, tlbl in cand_yt:
        if math.log10(tv) < ly_min - 1e-6 or math.log10(tv) > ly_max + 1e-6:
            continue
        yy = sy_b(tv)
        parts.append(f'<line x1="{bx0}" y1="{yy:.1f}" x2="{bx0 + bw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="0.7"/>')
        parts.append(f'<line x1="{bx0 - 4}" y1="{yy:.1f}" x2="{bx0}" y2="{yy:.1f}" stroke="{INK}" stroke-width="0.9"/>')
        parts.append(f'<text x="{bx0 - 8}" y="{yy + 3.5:.1f}" text-anchor="end" font-size="10" fill="{MUTED}">{tlbl}</text>')

    # O(n) reference slope dashed line positioned cleanly in upper open space above all curves
    ref_t1 = 10 ** (ly_max - 0.06)
    ref_t0 = ref_t1 * (3200.0 / 25000.0)
    parts.append(f'<line x1="{sx_b(3200):.1f}" y1="{sy_b(ref_t0):.1f}" x2="{sx_b(25000):.1f}" y2="{sy_b(ref_t1):.1f}" stroke="#888888" stroke-width="1.2" stroke-dasharray="4,3"/>')
    parts.append(f'<text x="{sx_b(9200):.1f}" y="{sy_b(ref_t0 * (9200.0 / 3200.0)) - 10:.1f}" text-anchor="end" font-size="9.5" font-style="italic" fill="{MUTED}">O(n) slope</text>')

    # Open L-frame
    parts.append(f'<line x1="{bx0}" y1="{by0}" x2="{bx0}" y2="{by0 + bh}" stroke="{INK}" stroke-width="1.0"/>')
    parts.append(f'<line x1="{bx0}" y1="{by0 + bh}" x2="{bx0 + bw}" y2="{by0 + bh}" stroke="{INK}" stroke-width="1.0"/>')

    scale_cfg = [
        (("SB-BPP (Proposed)", "uncapped_nr"), PAL["SB-BPP (Proposed)"], "4,3", "circle_open", "SB-BPP (uncapped LOO)"),
        (("SB-BPP (Proposed)", "capped_1200"), PAL["SB-BPP (Proposed)"], "", "circle", "SB-BPP (capped LOO &#8804; 1,200)"),
        (("Hard-Partition Gaussian NNGP", "none"), PAL["Hard-Partition Gaussian NNGP"], "6,3", "square", "Hard-Partition NNGP"),
        (("Global Stationary NNGP", "none"), PAL["Global Stationary NNGP"], "2,2", "triangle", "Global Stationary NNGP"),
    ]
    end_labels = []
    for key, col, dash, shp, dlbl in scale_cfg:
        pts = sorted(series_data.get(key, []))
        if not pts:
            continue
        poly = " ".join(f"{sx_b(nv):.1f},{sy_b(ts):.1f}" for nv, ts, _ in pts)
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.0"{dash_attr} points="{poly}"/>')
        for nv, ts, mcse in pts:
            xx, yy = sx_b(nv), sy_b(ts)
            if shp == "circle":
                parts.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="4.5" fill="{col}" stroke="#FFFFFF" stroke-width="0.9"/>')
            elif shp == "circle_open":
                parts.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="4.2" fill="#FFFFFF" stroke="{col}" stroke-width="1.8"/>')
            elif shp == "square":
                parts.append(svg_square(xx, yy, 3.8, col, "#FFFFFF", 0.9))
            else:
                parts.append(svg_triangle(xx, yy, 4.4, col, "#FFFFFF", 0.9))

        nv_last, ts_last, _ = pts[-1]
        end_labels.append([sy_b(ts_last) + 3.0, sx_b(nv_last) + 9.0, key, col, dlbl, ts_last])

    # Collision-free vertical label spacing on the right margin (min 14px apart)
    end_labels.sort(key=lambda item: item[0])
    for idx in range(1, len(end_labels)):
        if end_labels[idx][0] - end_labels[idx - 1][0] < 14.0:
            end_labels[idx][0] = end_labels[idx - 1][0] + 14.0
    for ly, lx, key, col, dlbl, ts_last in end_labels:
        parts.append(f'<text x="{lx:.1f}" y="{ly:.1f}" font-size="9.4" font-weight="{"bold" if key[0]=="SB-BPP (Proposed)" else "normal"}" fill="{col}">{dlbl} ({ts_last:.2f}s)</text>')

    parts.append(f'<text x="{bx0 + bw/2:.1f}" y="{by0 + bh + 36}" text-anchor="middle" font-size="10.8" fill="{INK}">Training sample size n (log scale)</text>')
    parts.append(f'<text x="{bx0 - 44}" y="{by0 + bh/2:.1f}" text-anchor="middle" font-size="10.8" fill="{INK}" transform="rotate(-90 {bx0 - 44},{by0 + bh/2:.1f})">Total wall-clock time (s, log scale)</text>')

    parts.append("</svg>")
    svg_path = FIG_DIR / "fig3_halo_seam_and_scaling.svg"
    svg_path.write_text("\n".join(parts), encoding="utf-8")

    render_svg_to_png(svg_path, PAPER_FIG_DIR / "fig3_halo_seam_and_scaling.png", W, H)


# ---------------------------------------------------------------------------
# Figure 4: CONUS Map (after Crameri vik + Schematic US Outline) + Multi-Metric Dot Plot
# ---------------------------------------------------------------------------
def make_fig4(conus_rows, map_rows, split_rows):
    coast_n, states_n = conus_unit_square_polylines()

    # Exact symmetric unclipped diverging range for pred_f from sim_conus_map.csv
    pred_vals = [fval(r, "pred_f") for r in map_rows]
    vmax = max(abs(min(pred_vals)), abs(max(pred_vals)))

    W, H = 1140, 440
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="{FONT}">',
        '<rect width="100%" height="100%" fill="#FFFFFF"/>',
    ]

    # --- Panel (a): CONUS Orographic Precipitation Map on Albers-normalized Domain ---
    mx, my, mw, mh = 34, 62, 395, 252
    parts.append(f'<text x="{mx}" y="{my - 32}" font-size="13" font-weight="bold" fill="{INK}">(a)</text>')
    parts.append(f'<text x="{mx + 24}" y="{my - 32}" font-size="12" font-weight="600" fill="{INK}">CONUS Orographic Benchmark (n = 10,000, seed 20261299)</text>')
    parts.append(f'<text x="{mx + 24}" y="{my - 14}" font-size="10" fill="{MUTED}">SB-BPP latent mean, fitted Spatial-GEB splits &amp; block-CV box</text>')

    parts.append(f'<defs><clipPath id="conusMapClip"><rect x="{mx}" y="{my}" width="{mw}" height="{mh}"/></clipPath>')
    vik_stops_svg = "".join(
        f'<stop offset="{int(round((1.0 - t) * 100))}%" stop-color="rgb({c[0]},{c[1]},{c[2]})"/>'
        for t, c in reversed(VIK_STOPS)
    )
    parts.append(f'<linearGradient id="vikGrad" x1="0" y1="0" x2="0" y2="1">{vik_stops_svg}</linearGradient></defs>')

    parts.append('<g clip-path="url(#conusMapClip)">')
    gsize = int(round(math.sqrt(len(map_rows))))
    cw = mw / max(gsize, 1)
    ch = mh / max(gsize, 1)
    for r in map_rows:
        s1 = fval(r, "s1")
        s2 = fval(r, "s2")
        pf = fval(r, "pred_f")
        t_col = 0.5 + 0.5 * (pf / max(vmax, 1e-9))
        xx = mx + s1 * mw - cw * 0.5
        yy = my + (1.0 - s2) * mh - ch * 0.5
        parts.append(f'<rect x="{xx:.1f}" y="{yy:.1f}" width="{cw + 0.8:.1f}" height="{ch + 0.8:.1f}" fill="{interp_vik(t_col)}"/>')

    # Schematic US state boundaries & coastlines from figures/conus_boundaries.py
    for line in states_n:
        pts = " ".join(f"{mx + u * mw:.1f},{my + (1.0 - v) * mh:.1f}" for u, v in line)
        parts.append(f'<polyline points="{pts}" fill="none" stroke="#FFFFFF" stroke-width="0.9" stroke-opacity="0.55"/>')
    cpts = " ".join(f"{mx + u * mw:.1f},{my + (1.0 - v) * mh:.1f}" for u, v in coast_n)
    parts.append(f'<polyline points="{cpts}" fill="none" stroke="#111111" stroke-width="1.35" stroke-opacity="0.88"/>')

    # Fitted Spatial-GEB partition lines from results/sim_conus_splits.csv
    # Solid dark line: sharp cliff (s_cliff >= 0.5); dashed dark line: smooth halo split (s_cliff < 0.5)
    for sp in split_rows:
        dim = int(float(sp["dim"]))
        cut = fval(sp, "cut")
        s_cliff = fval(sp, "s_cliff")
        xmin = fval(sp, "xmin")
        xmax = fval(sp, "xmax")
        ymin = fval(sp, "ymin")
        ymax = fval(sp, "ymax")
        if dim == 0:
            x1 = x2 = mx + cut * mw
            y1 = my + (1.0 - ymax) * mh
            y2 = my + (1.0 - ymin) * mh
        else:
            x1 = mx + xmin * mw
            x2 = mx + xmax * mw
            y1 = y2 = my + (1.0 - cut) * mh
        is_cliff = s_cliff >= 0.5
        parts.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#FFFFFF" stroke-width="{3.2 if is_cliff else 2.6:.1f}" stroke-opacity="0.88"/>')
        dash_attr = '' if is_cliff else ' stroke-dasharray="5,3"'
        parts.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#111111" stroke-width="{1.9 if is_cliff else 1.4:.1f}"{dash_attr}/>')

    # Great Plains watershed block-CV holdout rectangle: [0.60, 0.75] x [0.45, 0.60]
    bx = mx + 0.60 * mw
    by = my + (1.0 - 0.60) * mh
    bw = 0.15 * mw
    bh_box = 0.15 * mh
    parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh_box:.1f}" fill="#E69F00" fill-opacity="0.18" stroke="#FFFFFF" stroke-width="3.6" stroke-opacity="0.92"/>')
    parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh_box:.1f}" fill="none" stroke="#E69F00" stroke-width="2.1"/>')
    parts.append(f'<text x="{bx + bw/2:.1f}" y="{by + bh_box/2 + 3.2:.1f}" text-anchor="middle" font-size="8.6" font-weight="700" fill="#111111" stroke="#FFFFFF" stroke-width="2.6" paint-order="stroke">Block-CV</text>')

    # Clean regime labels with white halo (positioned clear of splits and Block-CV box)
    for lx, ly, txt in [
        (mx + 0.058 * mw, my + 0.42 * mh, "Pacific /\nSierra"),
        (mx + 0.235 * mw, my + 0.28 * mh, "Intermtn."),
        (mx + 0.675 * mw, my + 0.22 * mh, "Great Plains"),
        (mx + 0.74 * mw, my + 0.78 * mh, "Gulf / SE"),
    ]:
        lines = txt.split("\n")
        for li, ln in enumerate(lines):
            parts.append(f'<text x="{lx:.1f}" y="{ly + li*12:.1f}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#111111" stroke="#FFFFFF" stroke-width="2.8" paint-order="stroke">{xml_esc(ln)}</text>')

    parts.append("</g>")
    parts.append(f'<rect x="{mx}" y="{my}" width="{mw}" height="{mh}" fill="none" stroke="{INK}" stroke-width="1.0"/>')

    # Horizontal ticks & normalized Albers coordinates
    for tv in [0.0, 0.25, 0.50, 0.75, 1.0]:
        xx = mx + tv * mw
        parts.append(f'<line x1="{xx:.1f}" y1="{my + mh}" x2="{xx:.1f}" y2="{my + mh + 4}" stroke="{INK}" stroke-width="0.8"/>')
        parts.append(f'<text x="{xx:.1f}" y="{my + mh + 16}" text-anchor="middle" font-size="9.5" fill="{MUTED}">{tv:.2f}</text>')
    parts.append(f'<text x="{mx + mw/2:.1f}" y="{my + mh + 34}" text-anchor="middle" font-size="10.2" fill="{INK}">Normalized Albers Easting (s&#8321;)</text>')

    # Concise legend for Panel (a) fitted splits and block-CV box
    ly1 = my + mh + 56
    parts.append(f'<line x1="{mx}" y1="{ly1}" x2="{mx + 18}" y2="{ly1}" stroke="#111111" stroke-width="1.9"/>')
    parts.append(f'<text x="{mx + 23}" y="{ly1 + 3.2}" font-size="9.2" fill="{INK}">Fitted cliff split (s_cliff &#8805; 0.5)</text>')
    parts.append(f'<line x1="{mx + 182}" y1="{ly1}" x2="{mx + 200}" y2="{ly1}" stroke="#111111" stroke-width="1.4" stroke-dasharray="5,3"/>')
    parts.append(f'<text x="{mx + 205}" y="{ly1 + 3.2}" font-size="9.2" fill="{INK}">Fitted smooth split (s_cliff &lt; 0.5)</text>')
    ly2 = ly1 + 17
    parts.append(f'<rect x="{mx + 2}" y="{ly2 - 6}" width="14" height="10" fill="#E69F00" fill-opacity="0.18" stroke="#E69F00" stroke-width="1.8"/>')
    parts.append(f'<text x="{mx + 23}" y="{ly2 + 3.0}" font-size="9.2" fill="{INK}">Block-CV holdout [0.60, 0.75] &#215; [0.45, 0.60]</text>')

    # Vertical diverging colorbar (after Crameri vik)
    cbx, cby, cbw, cbh = mx + mw + 14, my, 14, mh
    parts.append(f'<rect x="{cbx}" y="{cby}" width="{cbw}" height="{cbh}" fill="url(#vikGrad)" stroke="{INK}" stroke-width="0.8"/>')
    for frac, lbl in [(0.0, f"-{vmax:.1f}"), (0.25, f"-{vmax/2:.1f}"), (0.5, "0.0"), (0.75, f"+{vmax/2:.1f}"), (1.0, f"+{vmax:.1f}")]:
        yy = cby + (1.0 - frac) * cbh
        parts.append(f'<line x1="{cbx + cbw}" y1="{yy:.1f}" x2="{cbx + cbw + 4}" y2="{yy:.1f}" stroke="{INK}" stroke-width="0.8"/>')
        parts.append(f'<text x="{cbx + cbw + 7}" y="{yy + 3.2:.1f}" font-size="9.5" fill="{MUTED}">{lbl}</text>')
    parts.append(f'<text x="{cbx + 58}" y="{cby + cbh/2:.1f}" text-anchor="middle" font-size="10" fill="{INK}" transform="rotate(-90 {cbx + 58},{cby + cbh/2:.1f})">Predicted latent anomaly f&#770;(s)</text>')

    # --- Panel (b): Multi-Metric Cleveland Dot Plot from sim_conus.csv (CRPS, YWinkler95, TailAsym) ---
    c_rand = {r["method"]: r for r in conus_rows if r["suite"] == "conus_precip_random"}
    c_blk = {r["method"]: r for r in conus_rows if r["suite"] == "conus_precip_block"}

    methods_b = [
        "SB-BPP (Proposed)",
        "Hard-Partition Gaussian NNGP",
        "Cell-Wise Yeo-Johnson NNGP",
        "Global Stationary NNGP",
        "i.i.d.-Bagged Ablation",
    ]
    short_b = {
        "SB-BPP (Proposed)": "SB-BPP (Proposed)",
        "Hard-Partition Gaussian NNGP": "Hard-Partition NNGP",
        "Cell-Wise Yeo-Johnson NNGP": "Cell-Wise YJ NNGP",
        "Global Stationary NNGP": "Global Stat. NNGP",
        "i.i.d.-Bagged Ablation": "i.i.d.-Bagged Ablation",
    }

    # Three sub-columns for CRPS, YWinkler95, TailAsym with shared left method labels
    # Dynamically pad axis bounds so every marker sits cleanly inside the frame.
    r_conus = int(float(conus_rows[0]["R"])) if conus_rows and "R" in conus_rows[0] else 100

    crps_vals = [fval(c_rand[m], "CRPS") for m in methods_b] + [fval(c_blk[m], "CRPS") for m in methods_b]
    crps_min = min(0.34, round(min(crps_vals) - 0.008, 3))
    crps_max = max(0.405, round(max(crps_vals) + 0.012, 3))
    crps_ticks = [round(t, 2) for t in [0.35, 0.37, 0.39] if crps_min <= t <= crps_max]

    yw_vals = [fval(c_rand[m], "YWinkler95") for m in methods_b] + [fval(c_blk[m], "YWinkler95") for m in methods_b]
    yw_min = min(3.98, math.floor((min(yw_vals) - 0.08) * 20.0) / 20.0)
    yw_max = max(5.22, math.ceil((max(yw_vals) + 0.10) * 20.0) / 20.0)
    yw_ticks = []
    tv_yw = math.ceil(yw_min / 0.4) * 0.4
    while tv_yw <= yw_max + 1e-9:
        yw_ticks.append(round(tv_yw, 1))
        tv_yw += 0.4

    ta_vals = [fval(c_rand[m], "TailAsym") for m in methods_b] + [fval(c_blk[m], "TailAsym") for m in methods_b]
    ta_min = min(0.00, math.floor((min(ta_vals) - 0.004) * 100.0) / 100.0)
    ta_max = max(0.060, math.ceil((max(ta_vals) + 0.006) * 100.0) / 100.0)
    ta_ticks = [round(t, 2) for t in [0.00, 0.02, 0.04, 0.06] if ta_min - 1e-9 <= t <= ta_max + 1e-9]

    lbl_x = 648
    sub_specs = [
        ("CRPS", "CRPS", crps_min, crps_max, crps_ticks, "{:.3f}", 660, 132),
        ("YWinkler95", "YWinkler95", yw_min, yw_max, yw_ticks, "{:.2f}", 824, 132),
        ("TailAsym", "TailAsym", ta_min, ta_max, ta_ticks, "{:.3f}", 988, 132),
    ]
    by0, bh = 84, 230
    nm = len(methods_b)
    row_step = bh / nm

    parts.append(f'<text x="660" y="{my - 32}" font-size="13" font-weight="bold" fill="{INK}">(b)</text>')
    parts.append(f'<text x="684" y="{my - 32}" font-size="12" font-weight="600" fill="{INK}">CONUS Performance Across Holdout Protocols (R = {r_conus})</text>')

    # Legend for Random Holdout vs Block CV (matching filled circle vs open triangle)
    parts.append(f'<circle cx="684" cy="{my - 14}" r="4.4" fill="{INK}" stroke="#FFFFFF" stroke-width="0.9"/>')
    parts.append(f'<text x="694" y="{my - 10.5}" font-size="10" fill="{INK}">Random holdout</text>')
    parts.append(svg_triangle(804, my - 14, 4.6, "#FFFFFF", INK, 1.7))
    parts.append(f'<text x="814" y="{my - 10.5}" font-size="10" fill="{INK}">Watershed block CV (lower is better)</text>')

    # Method labels on left
    for i, m in enumerate(methods_b):
        yc = by0 + (i + 0.5) * row_step
        is_sb = (m == "SB-BPP (Proposed)")
        parts.append(f'<text x="{lbl_x}" y="{yc + 3.5:.1f}" text-anchor="end" font-size="10.2" font-weight="{"bold" if is_sb else "normal"}" fill="{PAL[m] if is_sb else INK}">{xml_esc(short_b[m])}</text>')

    for col_key, col_title, vmin, vmax_c, ticks, fmt, sx0, sw in sub_specs:
        parts.append(f'<text x="{sx0 + sw/2:.1f}" y="{by0 - 8}" text-anchor="middle" font-size="10.5" font-weight="600" fill="{INK}">{col_title}</text>')
        parts.append(f'<rect x="{sx0}" y="{by0}" width="{sw}" height="{row_step:.1f}" fill="{BAND_SB}"/>')

        for tv in ticks:
            xx = sx0 + (tv - vmin) / (vmax_c - vmin) * sw
            parts.append(f'<line x1="{xx:.1f}" y1="{by0}" x2="{xx:.1f}" y2="{by0 + bh}" stroke="{GRID}" stroke-width="0.7"/>')
            parts.append(f'<line x1="{xx:.1f}" y1="{by0 + bh}" x2="{xx:.1f}" y2="{by0 + bh + 4}" stroke="{INK}" stroke-width="0.9"/>')
            tstr = f"{tv:.2f}" if col_key != "YWinkler95" else f"{tv:.1f}"
            parts.append(f'<text x="{xx:.1f}" y="{by0 + bh + 16}" text-anchor="middle" font-size="9.5" fill="{MUTED}">{tstr}</text>')

        parts.append(f'<line x1="{sx0}" y1="{by0}" x2="{sx0}" y2="{by0 + bh}" stroke="{INK}" stroke-width="1.0"/>')
        parts.append(f'<line x1="{sx0}" y1="{by0 + bh}" x2="{sx0 + sw}" y2="{by0 + bh}" stroke="{INK}" stroke-width="1.0"/>')

        for i, m in enumerate(methods_b):
            yc = by0 + (i + 0.5) * row_step
            is_sb = (m == "SB-BPP (Proposed)")
            mcol = PAL[m]
            parts.append(f'<line x1="{sx0}" y1="{yc:.1f}" x2="{sx0 + sw}" y2="{yc:.1f}" stroke="{ROW_GUIDE}" stroke-width="0.8"/>')

            vr = fval(c_rand[m], col_key)
            vb = fval(c_blk[m], col_key)
            xr = sx0 + (vr - vmin) / (vmax_c - vmin) * sw
            xb = sx0 + (vb - vmin) / (vmax_c - vmin) * sw

            parts.append(f'<line x1="{min(xr, xb):.1f}" y1="{yc:.1f}" x2="{max(xr, xb):.1f}" y2="{yc:.1f}" stroke="{mcol if is_sb else DUMB}" stroke-width="{"2.0" if is_sb else "1.6"}"/>')
            parts.append(f'<circle cx="{xr:.1f}" cy="{yc - 3.0:.1f}" r="4.2" fill="{mcol}" stroke="#FFFFFF" stroke-width="0.8"/>')
            parts.append(svg_triangle(xb, yc + 3.0, 4.4, "#FFFFFF", mcol, 1.6))

            # Exact value annotation cleanly below/above markers
            v_txt = fmt.format(vr) + " / " + fmt.format(vb)
            parts.append(f'<text x="{sx0 + sw/2:.1f}" y="{yc + 16.5:.1f}" text-anchor="middle" font-size="8.4" fill="{mcol if is_sb else MUTED}" font-weight="{"bold" if is_sb else "normal"}">{v_txt}</text>')

    parts.append("</svg>")
    svg_path = FIG_DIR / "fig4_conus_precip_application.svg"
    svg_path.write_text("\n".join(parts), encoding="utf-8")

    render_svg_to_png(svg_path, PAPER_FIG_DIR / "fig4_conus_precip_application.png", W, H)


def main():
    suites_rows = read_csv(RES_DIR / "sim_goal3_suites.csv")
    fact_rows = read_csv(RES_DIR / "sim_goal2_factorial.csv")
    diag_rows = read_csv(RES_DIR / "sim_diagnostics.csv")
    scaling_rows = read_csv(RES_DIR / "sim_scaling.csv")
    conus_rows = read_csv(RES_DIR / "sim_conus.csv")
    map_rows = read_csv(RES_DIR / "sim_conus_map.csv")
    split_rows = read_csv(RES_DIR / "sim_conus_splits.csv")

    r_diag = int(float(diag_rows[0]["R"])) if diag_rows and "R" in diag_rows[0] else 500
    make_fig1(suites_rows, r_suites=r_diag)
    make_fig2(suites_rows, fact_rows, r_fact=r_diag)
    make_fig3(suites_rows, diag_rows, scaling_rows)
    make_fig4(conus_rows, map_rows, split_rows)
    print("All 4 simulation figures generated and rendered successfully.")


if __name__ == "__main__":
    main()
