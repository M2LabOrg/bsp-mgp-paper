"""
CONUS coastline and simplified US state boundary polylines + exact analytical
Snyder Albers Equal-Area Conic projection (EPSG:5070, kilometers) matching
analysis/ghcn_prism/run_ghcn_station_analysis.R.

Pure Python stdlib (zero external dependencies). Used by both the synthetic
CONUS figure (Figure 4) and the Section 5 real-data figure script
(figures/generate_sec5_figures.py) once Colab outputs are committed.
"""

import math


def albers_epsg5070_km(lon_deg, lat_deg):
    """Exact GRS80/WGS84 Albers Equal-Area Conic (EPSG:5070) in kilometers.
    Standard parallels 29.5N, 45.5N; central meridian -96.0W; origin 23.0N.
    """
    a = 6378.137  # km
    f = 1.0 / 298.257222101
    e2 = 2.0 * f - f * f
    e = math.sqrt(e2)

    phi1 = math.radians(29.5)
    phi2 = math.radians(45.5)
    phi0 = math.radians(23.0)
    lam0 = math.radians(-96.0)

    def m_fn(phi):
        s = math.sin(phi)
        return math.cos(phi) / math.sqrt(1.0 - e2 * s * s)

    def q_fn(phi):
        s = math.sin(phi)
        return (1.0 - e2) * (
            s / (1.0 - e2 * s * s)
            - (1.0 / (2.0 * e)) * math.log((1.0 - e * s) / (1.0 + e * s))
        )

    m1, m2 = m_fn(phi1), m_fn(phi2)
    q1, q2, q0 = q_fn(phi1), q_fn(phi2), q_fn(phi0)
    n = (m1 * m1 - m2 * m2) / (q2 - q1)
    C = m1 * m1 + n * q1
    rho0 = a * math.sqrt(max(C - n * q0, 0.0)) / n

    phi = math.radians(lat_deg)
    lam = math.radians(lon_deg)
    q = q_fn(phi)
    rho = a * math.sqrt(max(C - n * q, 0.0)) / n
    theta = n * (lam - lam0)
    x_km = rho * math.sin(theta)
    y_km = rho0 - rho * math.cos(theta)
    return x_km, y_km


# Clean cartographic CONUS outer coastline & international border polyline (lon, lat)
CONUS_COASTLINE = [
    (-124.73, 48.38), (-124.15, 46.25), (-124.55, 42.84), (-124.20, 40.44),
    (-122.50, 37.80), (-120.65, 34.45), (-117.12, 32.53), (-114.72, 32.72),
    (-111.07, 31.33), (-108.21, 31.33), (-106.52, 31.78), (-104.70, 30.65),
    (-103.30, 29.00), (-101.40, 29.75), (-99.50, 27.50), (-97.15, 25.96),
    (-97.20, 27.80), (-95.30, 29.00), (-93.85, 29.70), (-91.40, 29.50),
    (-89.40, 29.15), (-88.80, 30.25), (-87.50, 30.28), (-85.50, 29.70),
    (-84.00, 30.05), (-82.80, 28.00), (-81.80, 26.15), (-81.00, 25.15),
    (-80.12, 25.78), (-80.05, 27.00), (-80.60, 28.50), (-81.35, 30.72),
    (-80.85, 32.05), (-79.00, 33.65), (-77.90, 33.90), (-75.55, 35.22),
    (-75.95, 36.85), (-75.20, 38.45), (-74.90, 38.93), (-74.00, 40.50),
    (-71.85, 41.32), (-70.00, 41.70), (-70.65, 42.85), (-69.90, 43.80),
    (-67.00, 44.80), (-67.80, 47.05), (-69.25, 47.45), (-71.08, 45.01),
    (-74.75, 45.00), (-76.40, 44.15), (-79.05, 43.25), (-82.42, 42.98),
    (-82.55, 45.35), (-84.35, 46.50), (-88.35, 48.10), (-90.00, 48.00),
    (-95.15, 49.00), (-104.05, 49.00), (-111.05, 49.00), (-117.03, 49.00),
    (-122.75, 49.00), (-124.73, 48.38),
]

# Key interior state/region boundaries for clean visual orientation without clutter
STATE_POLYLINES = [
    # WA / OR / CA east borders
    [(-117.03, 49.00), (-117.03, 46.00), (-117.20, 45.55), (-117.03, 42.00)],
    [(-124.20, 42.00), (-117.03, 42.00), (-114.04, 42.00)],
    [(-124.05, 46.25), (-118.95, 46.00), (-117.03, 46.00)],
    # CA / NV / AZ
    [(-120.00, 42.00), (-120.00, 39.00), (-114.63, 35.00), (-114.72, 32.72)],
    [(-114.04, 42.00), (-114.04, 37.00), (-114.63, 35.00)],
    # ID / MT / WY / UT / CO / NM
    [(-116.05, 49.00), (-116.05, 47.95), (-114.40, 46.50), (-113.50, 45.00), (-111.05, 44.48), (-111.05, 41.00)],
    [(-111.05, 41.00), (-109.05, 41.00), (-109.05, 31.33)],
    [(-114.04, 37.00), (-102.05, 37.00)],
    [(-104.05, 49.00), (-104.05, 41.00), (-102.05, 41.00), (-102.05, 37.00), (-103.00, 37.00), (-103.00, 32.00), (-106.52, 32.00)],
    # ND / SD / NE / KS / OK / TX
    [(-104.05, 45.94), (-96.56, 45.94)],
    [(-104.05, 43.00), (-96.45, 43.00)],
    [(-102.05, 40.00), (-95.30, 40.00)],
    [(-100.00, 37.00), (-100.00, 34.56), (-94.43, 33.64)],
    [(-94.62, 37.00), (-94.43, 33.64), (-94.04, 33.02), (-93.85, 29.70)],
    # MN / IA / MO / AR / LA / MS / AL / GA
    [(-97.23, 49.00), (-96.56, 45.94), (-96.45, 43.00), (-95.77, 40.58), (-94.62, 37.00)],
    [(-96.60, 43.50), (-91.22, 43.50)],
    [(-95.77, 40.58), (-91.42, 40.60)],
    [(-94.62, 36.50), (-89.65, 36.50)],
    [(-94.04, 33.02), (-91.16, 33.00)],
    # Mississippi River approx
    [(-92.10, 46.75), (-91.22, 43.50), (-90.15, 41.80), (-91.42, 40.60), (-90.15, 38.60), (-89.15, 37.00), (-90.10, 35.00), (-91.16, 33.00), (-91.60, 31.00), (-89.40, 29.15)],
    # WI / IL / IN / OH / MI / KY / TN / AL / GA / FL / SC / NC / VA / PA / NY
    [(-90.63, 42.50), (-87.80, 42.50)],
    [(-87.53, 41.76), (-87.53, 38.70), (-88.03, 37.80)],
    [(-84.82, 41.76), (-84.82, 39.10)],
    [(-88.20, 35.00), (-81.68, 35.00), (-78.55, 33.85)],
    [(-88.47, 35.00), (-88.47, 30.25)],
    [(-85.60, 35.00), (-85.10, 32.50), (-84.89, 30.71)],
    [(-85.00, 31.00), (-81.35, 30.72)],
    [(-89.15, 36.50), (-81.68, 36.58), (-75.87, 36.55)],
    [(-80.52, 42.00), (-75.15, 42.00), (-73.50, 42.05)],
    [(-80.52, 42.00), (-80.52, 39.72), (-75.79, 39.72)],
    [(-79.76, 42.00), (-79.76, 42.27)],
    [(-73.40, 45.01), (-73.50, 42.05), (-73.73, 41.00)],
]


def conus_unit_square_polylines():
    """Project CONUS coastline and state polylines into normalized [0, 1]^2
    matching the synthetic CONUS domain (or Albers shared-scale normalized space).
    Returns (coast_norm, states_norm) where each polyline is a list of (u, v) in [0, 1]^2.
    """
    proj_coast = [albers_epsg5070_km(lon, lat) for lon, lat in CONUS_COASTLINE]
    xs = [p[0] for p in proj_coast]
    ys = [p[1] for p in proj_coast]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    dx = xmax - xmin
    dy = ymax - ymin

    def norm_lonlat(lon, lat):
        x, y = albers_epsg5070_km(lon, lat)
        return ((x - xmin) / dx, (y - ymin) / dy)

    coast_n = [norm_lonlat(lon, lat) for lon, lat in CONUS_COASTLINE]
    states_n = [[norm_lonlat(lon, lat) for lon, lat in line] for line in STATE_POLYLINES]
    return coast_n, states_n


def conus_albers_polylines():
    """Return CONUS coastline and state polylines in raw Albers EPSG:5070 km."""
    coast_km = [albers_epsg5070_km(lon, lat) for lon, lat in CONUS_COASTLINE]
    states_km = [[albers_epsg5070_km(lon, lat) for lon, lat in line] for line in STATE_POLYLINES]
    return coast_km, states_km
