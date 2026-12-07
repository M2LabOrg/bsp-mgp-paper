#!/usr/bin/env Rscript
# ==============================================================================
# analysis/ghcn_prism/run_ghcn_station_analysis.R
#
# Section 5 Real-Data Hydroclimatic Benchmark for SB-BPP (bspmgp):
#   - Target Data: NOAA GHCN-Daily station observations (2023.csv.gz +
#     ghcnd-stations.txt) aggregated to monthly total precipitation (mm;
#     requiring >= 28 valid daily PRCP records with blank QFLAG per
#     station-month) inside CONUS (lat in [24.5, 49.5], lon in [-125.0, -66.5]).
#   - Covariates: Station elevation (m, GHCN metadata), PRISM 30-year monthly
#     precipitation normals (1991-2020, mm, bilinearly sampled at each
#     station's (lon, lat) -- used strictly as a covariate/baseline mean,
#     never as validation truth), and log coastal distance (km).
#     Target response: y = ghcn_monthly_ppt_mm - prism_30yr_normal_mm (mm).
#   - Pre-Specified Fixed 6-Month Protocol:
#     c("2023-01", "2023-03", "2023-05", "2023-07", "2023-09", "2023-11").
#     January 2023 was chosen for its extreme California Atmospheric River;
#     Mar/May/Jul/Sep/Nov 2023 provide fixed bi-monthly seasonal contrast.
#   - Coordinate System: Analytical Snyder Albers Equal-Area Conic
#     (EPSG:5070, km: lat_1=29.5, lat_2=45.5, lon_0=-96.0, lat_0=23.0, GRS80),
#     normalized by a single shared max-extent scale S_conus into [0, 1]^2.
#   - Validation Design: Per month, 5 random station holdout splits (80%/20%,
#     seeds 202601..202605) AND 5 genuinely contiguous geographic spatial-block
#     CV folds (equal-count Albers easting bands across CONUS), plus an
#     interior buffered subset (>= 100 km from training stations).
#   - Official USGS WBD HUC-2 Hydrologic Basins (01..18): Assigns every
#     station via sf::st_within against official USGS WBD HUC-2 polygons (hard
#     failure if polygons are absent), and evaluates Thiessen equal-area
#     weighted basin means (25 km Albers quadrature grid inside each official
#     HUC-2 polygon) alongside unweighted station averages using joint draws.
#   - 5 Comparators (B = 199, Weibull type-6 rank-adjusted quantiles):
#       1. SB-BPP (bspmgp)
#       2. Hard-Partition Gaussian NNGP (joint sequential Vecchia)
#       3. Cell-Wise Yeo-Johnson NNGP (joint Vecchia + 9-pt GH latent mean)
#       4. GpGp (CRAN Vecchia GP: fit_model + cond_sim joint draws)
#       5. LatticeKrig (CRAN Multiresolution GP: LKrig + LKrig.sim.conditional
#          with estimated observation-noise SD fit$tau.MLE)
# ==============================================================================

options(
  warn = 1L,
  timeout = max(600L, getOption("timeout", 60L))
)

PRE_SPECIFIED_MONTHS <- c("2023-01", "2023-03", "2023-05", "2023-07", "2023-09", "2023-11")
RANDOM_SEEDS <- 202601L:202605L

HUC2_NAMES <- c(
  "01" = "New England",
  "02" = "Mid Atlantic",
  "03" = "South Atlantic-Gulf",
  "04" = "Great Lakes",
  "05" = "Ohio",
  "06" = "Tennessee",
  "07" = "Upper Mississippi",
  "08" = "Lower Mississippi",
  "09" = "Souris-Red-Rainy",
  "10" = "Missouri",
  "11" = "Arkansas-White-Red",
  "12" = "Texas-Gulf",
  "13" = "Rio Grande",
  "14" = "Upper Colorado",
  "15" = "Lower Colorado",
  "16" = "Great Basin",
  "17" = "Pacific Northwest",
  "18" = "California"
)

# 9-point Gauss-Hermite nodes (for Z ~ N(0,1)) and normalized weights
GH9_Z_NODES <- c(
  -4.512745863399783, -3.205429002856470, -2.076847978677830,
  -1.023255663789133,  0.000000000000000,  1.023255663789133,
   2.076847978677830,  3.205429002856470,  4.512745863399783
)
GH9_WEIGHTS <- c(
  2.234584400774652e-05, 2.789141321231766e-03, 4.991640676521788e-02,
  2.440975028949394e-01, 4.063492063492063e-01, 2.440975028949394e-01,
  4.991640676521788e-02, 2.789141321231766e-03, 2.234584400774652e-05
)

# ------------------------------------------------------------------------------
# 1. CLI Argument Parsing & Logging Helpers
# ------------------------------------------------------------------------------
parse_cli_args <- function(args) {
  cfg <- list(
    months         = PRE_SPECIFIED_MONTHS,
    B              = 199L,
    m_nn           = 16L,
    n_knots        = 3L,
    n_blocks_1d    = 6L,
    min_leaf       = 200L,
    max_depth      = 3L,
    h_halo         = 0.06,
    lambda         = 1e-2,
    n_folds        = 5L,
    train_frac     = 0.80,
    buf_km         = 100.0,
    gpgp_m_seq     = c(10L, 30L),
    gpgp_m_sim     = 30L,
    lk_nlevel      = 3L,
    lk_nc          = 16L,
    lk_awght       = 4.5,
    subsample_n    = 0L,
    min_valid_days = 28L,
    data_dir       = "data/ghcn_prism",
    out_dir        = "results",
    huc2_path      = "",
    quad_csv       = "",
    ghcn_csv       = "",
    manifest_path  = "",
    accept_manifest_drift = FALSE,
    prep_only      = FALSE,
    smoke_test     = FALSE,
    save_rds       = FALSE,
    merge_dirs     = "",
    base_seed      = 202601L
  )

  for (arg in args) {
    if (arg == "--smoke-test") {
      cfg$smoke_test <- TRUE
    } else if (arg == "--prep-only") {
      cfg$prep_only <- TRUE
    } else if (arg == "--save-rds") {
      cfg$save_rds <- TRUE
    } else if (arg == "--accept-manifest-drift") {
      cfg$accept_manifest_drift <- TRUE
    } else if (grepl("^--manifest-path=", arg)) {
      cfg$manifest_path <- sub("^--manifest-path=", "", arg)
    } else if (grepl("^--merge-dirs=", arg)) {
      cfg$merge_dirs <- sub("^--merge-dirs=", "", arg)
    } else if (grepl("^--months=", arg)) {
      raw_m <- sub("^--months=", "", arg)
      cfg$months <- trimws(strsplit(raw_m, ",")[[1L]])
    } else if (grepl("^--B=", arg)) {
      cfg$B <- as.integer(sub("^--B=", "", arg))
    } else if (grepl("^--m-nn=", arg)) {
      cfg$m_nn <- as.integer(sub("^--m-nn=", "", arg))
    } else if (grepl("^--n-knots=", arg)) {
      cfg$n_knots <- as.integer(sub("^--n-knots=", "", arg))
    } else if (grepl("^--n-blocks-1d=", arg)) {
      cfg$n_blocks_1d <- as.integer(sub("^--n-blocks-1d=", "", arg))
    } else if (grepl("^--min-leaf=", arg)) {
      cfg$min_leaf <- as.integer(sub("^--min-leaf=", "", arg))
    } else if (grepl("^--max-depth=", arg)) {
      cfg$max_depth <- as.integer(sub("^--max-depth=", "", arg))
    } else if (grepl("^--h-halo=", arg)) {
      cfg$h_halo <- as.numeric(sub("^--h-halo=", "", arg))
    } else if (grepl("^--buf-km=", arg)) {
      cfg$buf_km <- as.numeric(sub("^--buf-km=", "", arg))
    } else if (grepl("^--subsample-n=", arg)) {
      cfg$subsample_n <- as.integer(sub("^--subsample-n=", "", arg))
    } else if (grepl("^--data-dir=", arg)) {
      cfg$data_dir <- sub("^--data-dir=", "", arg)
    } else if (grepl("^--out-dir=", arg)) {
      cfg$out_dir <- sub("^--out-dir=", "", arg)
    } else if (grepl("^--huc2-path=", arg)) {
      cfg$huc2_path <- sub("^--huc2-path=", "", arg)
    } else if (grepl("^--quad-csv=", arg)) {
      cfg$quad_csv <- sub("^--quad-csv=", "", arg)
    } else if (grepl("^--ghcn-csv=", arg)) {
      cfg$ghcn_csv <- sub("^--ghcn-csv=", "", arg)
    } else if (arg %in% c("-h", "--help")) {
      cat(paste0(
        "Usage: Rscript analysis/ghcn_prism/run_ghcn_station_analysis.R [options]\n",
        "  --months=2023-01,...     Comma-separated YYYY-MM months (default: 6 bi-monthly 2023 months)\n",
        "  --B=199                  Number of joint predictive draws per split/method\n",
        "  --m-nn=16                Nearest neighbors for local Vecchia/NNGP\n",
        "  --n-blocks-1d=6          Spatial block grid per axis per leaf (M = 36 blocks)\n",
        "  --min-leaf=200           Minimum observations per Spatial GEB leaf\n",
        "  --max-depth=3            Maximum Spatial GEB tree depth\n",
        "  --h-halo=0.06            Base halo half-bandwidth in shared Albers [0,1]^2 coords\n",
        "  --buf-km=100             Interior buffer distance (km) for contiguous block extrapolation\n",
        "  --subsample-n=0          Optional station cap per month (0 = use all valid CONUS stations)\n",
        "  --data-dir=PATH          Cache directory for GHCN, PRISM normals, and WBD HUC-2\n",
        "  --out-dir=PATH           Output directory (default: results)\n",
        "  --huc2-path=PATH         Path to official USGS WBD HUC-2 GeoPackage/GeoJSON/Shapefile\n",
        "  --quad-csv=PATH          Path to precomputed 25 km WBD HUC-2 Albers quadrature grid CSV\n",
        "  --manifest-path=PATH     Committed SHA-256 manifest to verify downloaded raw inputs against\n",
        "  --accept-manifest-drift  Allow upstream NOAA/PRISM/WBD hash drift with warning instead of error\n",
        "  --prep-only              Download/preprocess station-month datasets and exit\n",
        "  --smoke-test             Quick health check: 2023-01, 1 random + 1 contiguous block split, B=39, n=800\n"
      ))
      quit(save = "no", status = 0L)
    }
  }

  if (isTRUE(cfg$smoke_test)) {
    cfg$months      <- "2023-01"
    cfg$B           <- 39L
    cfg$n_folds     <- 1L
    cfg$subsample_n <- 800L
    cfg$min_leaf    <- 80L
  }
  cfg
}

init_logger <- function(log_path) {
  dir.create(dirname(log_path), recursive = TRUE, showWarnings = FALSE)
  con <- file(log_path, open = "wt")
  function(..., level = "INFO") {
    ts <- format(Sys.time(), "%Y-%m-%d %H:%M:%S %Z")
    msg <- paste0("[", ts, "][", level, "] ", paste0(..., collapse = ""))
    cat(msg, "\n")
    writeLines(msg, con)
    flush(con)
  }
}

# ------------------------------------------------------------------------------
# 2. Load Required & Optional Packages
# ------------------------------------------------------------------------------
load_bspmgp <- function(log_fn) {
  if (requireNamespace("bspmgp", quietly = TRUE)) {
    suppressPackageStartupMessages(library(bspmgp))
    log_fn("Loaded installed bspmgp v", as.character(utils::packageVersion("bspmgp")))
    return(invisible(TRUE))
  }
  r_dir <- "bspmgp/R"
  if (!dir.exists(r_dir)) {
    stop("Package 'bspmgp' is not installed and 'bspmgp/R' was not found. Run: R CMD INSTALL bspmgp")
  }
  log_fn("Package 'bspmgp' not installed; sourcing modules from ", r_dir)
  for (fn in sort(list.files(r_dir, pattern = "\\.R$", full.names = TRUE))) {
    source(fn, local = .GlobalEnv)
  }
  invisible(TRUE)
}

check_pkg_version <- function(pkg) {
  if (requireNamespace(pkg, quietly = TRUE)) as.character(utils::packageVersion(pkg)) else "NOT_INSTALLED"
}

# ------------------------------------------------------------------------------
# 3. Analytical Snyder Albers Equal-Area Conic Projection (EPSG:5070, km)
# ------------------------------------------------------------------------------
# Standard parallels: lat_1 = 29.5 deg, lat_2 = 45.5 deg
# Origin: lon_0 = -96.0 deg, lat_0 = 23.0 deg
# Ellipsoid: GRS80 (a = 6378.137 km, 1/f = 298.257222101)
albers_constants_epsg5070 <- function() {
  a <- 6378.137
  f <- 1.0 / 298.257222101
  e2 <- 2.0 * f - f * f
  e <- sqrt(e2)
  deg2rad <- pi / 180.0
  phi1 <- 29.5 * deg2rad
  phi2 <- 45.5 * deg2rad
  phi0 <- 23.0 * deg2rad
  lam0 <- -96.0 * deg2rad

  q_fn <- function(phi) {
    s <- sin(phi)
    (1.0 - e2) * (s / (1.0 - e2 * s * s) - (0.5 / e) * log((1.0 - e * s) / (1.0 + e * s)))
  }
  m_fn <- function(phi) {
    s <- sin(phi)
    cos(phi) / sqrt(1.0 - e2 * s * s)
  }

  q1 <- q_fn(phi1)
  q2 <- q_fn(phi2)
  q0 <- q_fn(phi0)
  m1 <- m_fn(phi1)
  m2 <- m_fn(phi2)

  n_c <- (m1 * m1 - m2 * m2) / (q2 - q1)
  C_c <- m1 * m1 + n_c * q1
  rho0 <- a * sqrt(C_c - n_c * q0) / n_c

  list(a = a, e2 = e2, e = e, deg2rad = deg2rad,
       lam0 = lam0, n_c = n_c, C_c = C_c, rho0 = rho0, q_fn = q_fn)
}

project_albers_epsg5070_km <- function(lon, lat) {
  pars <- albers_constants_epsg5070()
  phi <- lat * pars$deg2rad
  lam <- lon * pars$deg2rad
  q <- pars$q_fn(phi)
  theta <- pars$n_c * (lam - pars$lam0)
  rho <- pars$a * sqrt(pmax(pars$C_c - pars$n_c * q, 0.0)) / pars$n_c
  x_km <- rho * sin(theta)
  y_km <- pars$rho0 - rho * cos(theta)
  cbind(x_km = x_km, y_km = y_km)
}

inverse_albers_epsg5070_km <- function(x_km, y_km) {
  pars <- albers_constants_epsg5070()
  rho <- sqrt(x_km * x_km + (pars$rho0 - y_km)^2)
  theta <- atan2(x_km, pars$rho0 - y_km)
  q <- (pars$C_c - (rho * pars$n_c / pars$a)^2) / pars$n_c
  phi <- asin(pmin(pmax(q / 2.0, -1.0), 1.0))
  for (it in seq_len(12L)) {
    s <- sin(phi)
    c_phi <- pmax(cos(phi), 1e-10)
    one_es2 <- 1.0 - pars$e2 * s * s
    dq <- (one_es2 * one_es2 / (2.0 * c_phi)) * (
      q / (1.0 - pars$e2) - s / one_es2 +
        (0.5 / pars$e) * log((1.0 - pars$e * s) / (1.0 + pars$e * s))
    )
    phi <- phi + dq
  }
  lam <- pars$lam0 + theta / pars$n_c
  cbind(lon = lam / pars$deg2rad, lat = phi / pars$deg2rad)
}

normalize_albers_shared_scale <- function(xy_km) {
  rx <- range(xy_km[, 1L])
  ry <- range(xy_km[, 2L])
  S_conus <- max(diff(rx), diff(ry), 1e-6)
  x0 <- rx[1L]
  y0 <- ry[1L]
  coords_norm <- cbind(
    s1 = (xy_km[, 1L] - x0) / S_conus,
    s2 = (xy_km[, 2L] - y0) / S_conus
  )
  list(coords_norm = coords_norm, x0 = x0, y0 = y0, S_conus = S_conus,
       x_range = rx, y_range = ry)
}

# ------------------------------------------------------------------------------
# 4. Download Helpers & Data Ingestion (GHCN-Daily 2023 + PRISM 30-yr Normals)
# ------------------------------------------------------------------------------
download_file_robust <- function(urls, dest_path, label, min_bytes = 1000L, log_fn = message) {
  if (file.exists(dest_path)) {
    sz <- file.info(dest_path)$size
    if (!is.na(sz) && sz >= min_bytes) {
      log_fn("Using cached ", label, ": ", dest_path, " (", round(sz / 1048576, 2), " MB)")
      return(dest_path)
    }
  }
  dir.create(dirname(dest_path), recursive = TRUE, showWarnings = FALSE)
  tmp_path <- paste0(dest_path, ".part")
  for (u in urls) {
    if (file.exists(tmp_path)) unlink(tmp_path)
    log_fn("Downloading ", label, " from: ", u)
    ok <- FALSE
    if (nzchar(Sys.which("curl"))) {
      st <- suppressWarnings(system2(
        "curl",
        c("-fsSL", "--retry", "3", "--retry-delay", "2", "--connect-timeout", "30",
          "-o", shQuote(tmp_path), shQuote(u)),
        stdout = FALSE, stderr = FALSE
      ))
      sz <- if (file.exists(tmp_path)) file.info(tmp_path)$size else NA_real_
      ok <- identical(st, 0L) && !is.na(sz) && sz >= min_bytes
    }
    if (!ok) {
      ok <- tryCatch({
        st <- utils::download.file(u, destfile = tmp_path, mode = "wb", quiet = TRUE)
        sz <- if (file.exists(tmp_path)) file.info(tmp_path)$size else NA_real_
        identical(st, 0L) && !is.na(sz) && sz >= min_bytes
      }, error = function(e) FALSE, warning = function(w) FALSE)
    }
    if (ok) {
      file.rename(tmp_path, dest_path)
      sz <- file.info(dest_path)$size
      log_fn("Saved ", label, " (", round(sz / 1048576, 2), " MB)")
      return(dest_path)
    }
  }
  if (file.exists(tmp_path)) unlink(tmp_path)
  stop("Failed to download ", label, " from all candidate URLs:\n  - ", paste(urls, collapse = "\n  - "))
}

is_valid_zip <- function(path) {
  if (!file.exists(path)) return(FALSE)
  sz <- file.info(path)$size
  if (is.na(sz) || sz < 10000) return(FALSE)
  entries <- tryCatch(utils::unzip(path, list = TRUE)$Name, error = function(e) character(0L))
  length(entries) > 0L
}

download_prism_normal_zip <- function(mm_str, data_dir, log_fn) {
  dest_zip <- file.path(data_dir, "prism_normals", sprintf("PRISM_ppt_30yr_normal_4km_%s.zip", mm_str))
  if (is_valid_zip(dest_zip)) {
    log_fn("Using cached PRISM 30-yr normal zip for month ", mm_str)
    return(dest_zip)
  }
  urls <- c(
    sprintf("https://data.prism.oregonstate.edu/normals/us/4km/ppt/monthly/prism_ppt_us_25m_2020%s_avg_30y.zip", mm_str),
    sprintf("https://ftp.prism.oregonstate.edu/normals_4km/ppt/PRISM_ppt_30yr_normal_4kmM4_%s_bil.zip", mm_str),
    sprintf("https://data.prism.oregonstate.edu/normals_4km/ppt/PRISM_ppt_30yr_normal_4kmM4_%s_bil.zip", mm_str),
    sprintf("https://ftp.prism.oregonstate.edu/normals_4km/ppt/PRISM_ppt_30yr_normal_4kmM3_%s_bil.zip", mm_str),
    sprintf("https://services.nacse.org/prism/data/get/us/4km/ppt/normal/%s?format=bil", mm_str)
  )
  dir.create(dirname(dest_zip), recursive = TRUE, showWarnings = FALSE)
  tmp_zip <- paste0(dest_zip, ".part")
  for (u in urls) {
    if (file.exists(tmp_zip)) unlink(tmp_zip)
    log_fn("Downloading PRISM 30-yr normal (", mm_str, ") from: ", u)
    ok <- FALSE
    if (nzchar(Sys.which("curl"))) {
      st <- suppressWarnings(system2(
        "curl", c("-fsSL", "--retry", "3", "--connect-timeout", "30", "-o", shQuote(tmp_zip), shQuote(u)),
        stdout = FALSE, stderr = FALSE
      ))
      ok <- identical(st, 0L) && is_valid_zip(tmp_zip)
    }
    if (!ok) {
      ok <- tryCatch({
        st <- utils::download.file(u, destfile = tmp_zip, mode = "wb", quiet = TRUE)
        identical(st, 0L) && is_valid_zip(tmp_zip)
      }, error = function(e) FALSE, warning = function(w) FALSE)
    }
    if (ok) {
      file.rename(tmp_zip, dest_zip)
      return(dest_zip)
    }
  }
  if (file.exists(tmp_zip)) unlink(tmp_zip)
  stop("Failed to download PRISM 30-yr normal for month ", mm_str)
}

extract_prism_raster <- function(zip_path, exdir) {
  dir.create(exdir, recursive = TRUE, showWarnings = FALSE)
  existing <- list.files(exdir, pattern = "\\.(bil|tif|tiff)$", ignore.case = TRUE,
                         recursive = TRUE, full.names = TRUE)
  existing <- existing[!grepl("\\.aux\\.xml$", existing, ignore.case = TRUE)]
  if (length(existing) == 0L) {
    utils::unzip(zip_path, exdir = exdir)
    existing <- list.files(exdir, pattern = "\\.(bil|tif|tiff)$", ignore.case = TRUE,
                           recursive = TRUE, full.names = TRUE)
    existing <- existing[!grepl("\\.aux\\.xml$", existing, ignore.case = TRUE)]
  }
  if (length(existing) == 0L) stop("No .bil or .tif found in ", zip_path)
  bil_hits <- existing[grepl("\\.bil$", existing, ignore.case = TRUE)]
  if (length(bil_hits) > 0L) bil_hits[1L] else existing[1L]
}

read_hdr_metadata <- function(hdr_path) {
  lines <- readLines(hdr_path, warn = FALSE)
  meta <- list()
  for (ln in lines) {
    ln <- trimws(ln)
    if (!nzchar(ln)) next
    parts <- strsplit(ln, "\\s+")[[1L]]
    if (length(parts) >= 2L) meta[[toupper(parts[1L])]] <- parts[2L]
  }
  meta
}

read_bil_base_r <- function(bil_path) {
  hdr_path <- sub("\\.bil$", ".hdr", bil_path, ignore.case = TRUE)
  if (!file.exists(hdr_path)) stop("Missing .hdr sidecar for ", bil_path)
  meta <- read_hdr_metadata(hdr_path)
  nrows <- as.integer(meta$NROWS)
  ncols <- as.integer(meta$NCOLS)
  nbands <- if (!is.null(meta$NBANDS)) as.integer(meta$NBANDS) else 1L
  nbits <- if (!is.null(meta$NBITS)) as.integer(meta$NBITS) else 32L
  pixtype <- if (!is.null(meta$PIXELTYPE)) toupper(meta$PIXELTYPE) else "FLOAT"
  byteorder <- if (!is.null(meta$BYTEORDER)) toupper(meta$BYTEORDER) else "I"
  endian <- if (byteorder %in% c("M", "MOTOROLA", "BIG")) "big" else "little"
  ulx <- as.numeric(meta$ULXMAP)
  uly <- as.numeric(meta$ULYMAP)
  xdim <- as.numeric(meta$XDIM)
  ydim <- as.numeric(meta$YDIM)
  nodata <- if (!is.null(meta$NODATA)) as.numeric(meta$NODATA) else -9999.0

  n_tot <- nrows * ncols * nbands
  con <- file(bil_path, "rb")
  on.exit(close(con), add = TRUE)
  if (pixtype == "FLOAT" && nbits == 32L) {
    vals <- readBin(con, what = "numeric", n = n_tot, size = 4L, endian = endian)
  } else if (pixtype == "FLOAT" && nbits == 64L) {
    vals <- readBin(con, what = "numeric", n = n_tot, size = 8L, endian = endian)
  } else {
    signed <- pixtype %in% c("SIGNEDINT", "INT")
    vals <- as.numeric(readBin(con, what = "integer", n = n_tot,
                               size = as.integer(nbits / 8L),
                               signed = signed, endian = endian))
  }
  if (nbands > 1L) vals <- vals[seq_len(nrows * ncols)]
  vals[!is.finite(vals) | abs(vals - nodata) <= 1e-3] <- NA_real_

  list(nrows = nrows, ncols = ncols, ulx = ulx, uly = uly,
       xdim = xdim, ydim = ydim, values = vals)
}

bilinear_sample_grid <- function(grid_src, q_lon, q_lat) {
  nx <- grid_src$ncols
  ny <- grid_src$nrows
  fx <- (q_lon - grid_src$ulx) / grid_src$xdim + 1.0
  fy <- (grid_src$uly - q_lat) / grid_src$ydim + 1.0
  ix0 <- pmin(pmax(as.integer(floor(fx)), 1L), nx - 1L)
  iy0 <- pmin(pmax(as.integer(floor(fy)), 1L), ny - 1L)
  wx <- pmin(pmax(fx - ix0, 0.0), 1.0)
  wy <- pmin(pmax(fy - iy0, 0.0), 1.0)
  v <- grid_src$values
  v00 <- v[(iy0 - 1L) * nx + ix0]
  v10 <- v[(iy0 - 1L) * nx + (ix0 + 1L)]
  v01 <- v[iy0 * nx + ix0]
  v11 <- v[iy0 * nx + (ix0 + 1L)]
  out <- (1.0 - wx) * (1.0 - wy) * v00 +
    wx * (1.0 - wy) * v10 +
    (1.0 - wx) * wy * v01 +
    wx * wy * v11
  na_mask <- is.na(out)
  if (any(na_mask)) {
    ixn <- pmin(pmax(as.integer(round(fx[na_mask])), 1L), nx)
    iyn <- pmin(pmax(as.integer(round(fy[na_mask])), 1L), ny)
    out[na_mask] <- v[(iyn - 1L) * nx + ixn]
  }
  out
}

sample_prism_normal_at_stations <- function(mm_str, lon, lat, data_dir, log_fn) {
  z_norm <- download_prism_normal_zip(mm_str, data_dir, log_fn)
  f_norm <- extract_prism_raster(z_norm, file.path(data_dir, "prism_normals", paste0("raw_", mm_str)))
  if (requireNamespace("terra", quietly = TRUE)) {
    r <- terra::rast(f_norm)
    pts <- terra::vect(cbind(lon, lat), crs = terra::crs(r))
    vals <- terra::extract(r, pts, method = "bilinear")[, 2L]
    na_idx <- which(!is.finite(vals))
    if (length(na_idx) > 0L) {
      vals[na_idx] <- terra::extract(r, pts[na_idx], method = "near")[, 2L]
    }
    return(as.numeric(vals))
  }
  if (!grepl("\\.bil$", f_norm, ignore.case = TRUE) && nzchar(Sys.which("gdal_translate"))) {
    out_bil <- sub("\\.(tif|tiff)$", ".bil", f_norm, ignore.case = TRUE)
    if (!file.exists(out_bil)) {
      system2("gdal_translate", c("-of", "EHdr", shQuote(f_norm), shQuote(out_bil)),
              stdout = FALSE, stderr = FALSE)
    }
    if (file.exists(out_bil)) f_norm <- out_bil
  }
  if (!grepl("\\.bil$", f_norm, ignore.case = TRUE)) {
    stop("PRISM raster ", f_norm, " is not .bil and 'terra' / 'gdal_translate' are unavailable.")
  }
  g <- read_bil_base_r(f_norm)
  bilinear_sample_grid(g, lon, lat)
}

read_ghcn_stations_conus <- function(stations_path, log_fn) {
  # Fixed-width format per NOAA ghcnd-stations.txt specification:
  # ID (1-11), LAT (13-20), LON (22-30), ELEV (32-37), STATE (39-40), NAME (42-71)
  lines <- readLines(stations_path, warn = FALSE)
  id    <- trimws(substr(lines, 1L, 11L))
  lat   <- suppressWarnings(as.numeric(trimws(substr(lines, 13L, 20L))))
  lon   <- suppressWarnings(as.numeric(trimws(substr(lines, 22L, 30L))))
  elev  <- suppressWarnings(as.numeric(trimws(substr(lines, 32L, 37L))))
  state <- trimws(substr(lines, 39L, 40L))

  # CONUS bounding box & valid elevation (GHCN uses -999.9 for missing elevation)
  keep <- grepl("^US", id) &
    is.finite(lat) & is.finite(lon) &
    lat >= 24.5 & lat <= 49.5 &
    lon >= -125.0 & lon <= -66.5 &
    is.finite(elev) & elev > -150.0 & elev < 4500.0
  df <- data.frame(
    station_id = id[keep],
    lat = lat[keep],
    lon = lon[keep],
    elev_m = elev[keep],
    state = state[keep],
    stringsAsFactors = FALSE
  )
  log_fn("Loaded ", nrow(df), " CONUS GHCN stations with valid metadata & elevation.")
  df
}

ingest_ghcn_2023_monthly <- function(cfg, log_fn) {
  if (nzchar(cfg$ghcn_csv) && file.exists(cfg$ghcn_csv)) {
    log_fn("Loading pre-aggregated GHCN monthly CSV: ", cfg$ghcn_csv)
    return(utils::read.csv(cfg$ghcn_csv, stringsAsFactors = FALSE))
  }

  cache_rds <- file.path(cfg$data_dir, "ghcn_2023_conus_monthly_prcp.rds")
  if (file.exists(cache_rds)) {
    log_fn("Loading cached GHCN 2023 monthly CONUS dataset: ", cache_rds)
    return(readRDS(cache_rds))
  }

  stations_path <- download_file_robust(
    c(
      "https://www.ncei.noaa.gov/pub/data/ghcn/daily/ghcnd-stations.txt",
      "https://noaa-ghcn-pds.s3.amazonaws.com/ghcnd-stations.txt"
    ),
    file.path(cfg$data_dir, "ghcnd-stations.txt"),
    "GHCN-Daily stations metadata",
    min_bytes = 500000L, log_fn = log_fn
  )
  st_df <- read_ghcn_stations_conus(stations_path, log_fn)

  daily_gz <- download_file_robust(
    c(
      "https://www.ncei.noaa.gov/pub/data/ghcn/daily/by_year/2023.csv.gz",
      "https://noaa-ghcn-pds.s3.amazonaws.com/csv.gz/by_year/2023.csv.gz"
    ),
    file.path(cfg$data_dir, "2023.csv.gz"),
    "NOAA GHCN-Daily 2023 observations",
    min_bytes = 50000000L, log_fn = log_fn
  )

  # Aggregate 2023.csv.gz -> CONUS PRCP monthly totals (tenths of mm -> mm)
  # Columns in by_year/2023.csv.gz: ID, DATE(YYYYMMDD), ELEMENT, VALUE, MFLAG, QFLAG, SFLAG, OBSTIME
  if (requireNamespace("data.table", quietly = TRUE)) {
    log_fn("Streaming & aggregating GHCN-Daily 2023 PRCP with data.table...")
    # Filter to US stations and PRCP with blank QFLAG via gzip/awk if available for low RAM
    if (nzchar(Sys.which("gzip")) && nzchar(Sys.which("awk"))) {
      filt_csv <- file.path(cfg$data_dir, "ghcn_2023_conus_prcp_daily.csv")
      if (!file.exists(filt_csv)) {
        cmd <- sprintf(
          "gzip -dc %s | awk -F',' '$1 ~ /^US/ && $3 == \"PRCP\" && $6 == \"\" && $4 != \"\" && $4 >= 0 {print $1\",\"substr($2,1,6)\",\"$4}' > %s",
          shQuote(daily_gz), shQuote(filt_csv)
        )
        st <- system(cmd)
        if (!identical(st, 0L)) stop("Failed filtering 2023.csv.gz via awk.")
      }
      dt <- data.table::fread(
        filt_csv, header = FALSE,
        col.names = c("station_id", "ym", "prcp_tenths_mm"),
        colClasses = list(character = c("V1", "V2"), numeric = "V3"),
        showProgress = FALSE
      )
    } else {
      dt <- data.table::fread(
        daily_gz, header = FALSE, select = c(1L, 2L, 3L, 4L, 6L),
        col.names = c("station_id", "date", "element", "value", "qflag"),
        showProgress = FALSE
      )
      dt <- dt[grepl("^US", station_id) & element == "PRCP" & trimws(qflag) == "" &
                 is.finite(value) & value >= 0]
      dt[, ym := substr(as.character(date), 1L, 6L)]
      dt[, prcp_tenths_mm := as.numeric(value)]
    }
    dt <- dt[station_id %in% st_df$station_id]
    agg <- dt[, .(
      n_valid_days = .N,
      ghcn_monthly_ppt_mm = sum(prcp_tenths_mm) * 0.1
    ), by = .(station_id, ym)]
    agg <- agg[n_valid_days >= cfg$min_valid_days]
    agg_df <- as.data.frame(agg)
  } else {
    log_fn("data.table unavailable; filtering 2023.csv.gz via awk/base R...")
    filt_csv <- file.path(cfg$data_dir, "ghcn_2023_conus_prcp_daily.csv")
    if (!file.exists(filt_csv)) {
      cmd <- sprintf(
        "gzip -dc %s | awk -F',' '$1 ~ /^US/ && $3 == \"PRCP\" && $6 == \"\" && $4 != \"\" && $4 >= 0 {sum[$1\",\"substr($2,1,6)]+=$4; cnt[$1\",\"substr($2,1,6)]++} END {for (k in cnt) if (cnt[k] >= %d) print k\",\"cnt[k]\",\"sum[k]*0.1}' > %s",
        shQuote(daily_gz), cfg$min_valid_days, shQuote(filt_csv)
      )
      st <- system(cmd)
      if (!identical(st, 0L)) stop("Failed aggregating 2023.csv.gz.")
      agg_df <- utils::read.csv(
        filt_csv, header = FALSE,
        col.names = c("station_id", "ym", "n_valid_days", "ghcn_monthly_ppt_mm"),
        stringsAsFactors = FALSE
      )
    } else {
      raw_df <- utils::read.csv(
        filt_csv, header = FALSE,
        col.names = c("station_id", "ym", "prcp_tenths_mm"),
        stringsAsFactors = FALSE
      )
      key <- paste(raw_df$station_id, raw_df$ym, sep = "|")
      s_sum <- tapply(raw_df$prcp_tenths_mm * 0.1, key, sum)
      s_cnt <- tapply(raw_df$prcp_tenths_mm, key, length)
      keep_k <- names(s_cnt)[s_cnt >= cfg$min_valid_days]
      parts <- strsplit(keep_k, "\\|")
      agg_df <- data.frame(
        station_id = vapply(parts, `[`, character(1L), 1L),
        ym = vapply(parts, `[`, character(1L), 2L),
        n_valid_days = as.integer(s_cnt[keep_k]),
        ghcn_monthly_ppt_mm = as.numeric(s_sum[keep_k]),
        stringsAsFactors = FALSE
      )
    }
  }

  agg_df$ym <- as.character(agg_df$ym)
  agg_df$month <- paste0(substr(agg_df$ym, 1L, 4L), "-", substr(agg_df$ym, 5L, 6L))
  merged <- merge(agg_df, st_df, by = "station_id", all = FALSE)
  merged <- merged[order(merged$month, merged$station_id), , drop = FALSE]
  rownames(merged) <- NULL
  saveRDS(merged, cache_rds)
  log_fn("Cached ", nrow(merged), " valid CONUS station-month records (>= ", cfg$min_valid_days, " days) to ", cache_rds)
  merged
}

# ------------------------------------------------------------------------------
# 5. Coastal Distance & USGS HUC-2 Hydrologic Region Assignment (Regions 01-18)
# ------------------------------------------------------------------------------
compute_coast_dist_km <- function(lon, lat) {
  seg_list <- list(
    rbind(
      c(-124.73, 48.38), c(-124.40, 47.00), c(-124.05, 45.50), c(-124.40, 43.40),
      c(-124.20, 41.75), c(-124.15, 40.44), c(-123.70, 39.00), c(-122.51, 37.78),
      c(-121.90, 36.60), c(-120.63, 35.15), c(-120.47, 34.45), c(-118.50, 34.00),
      c(-117.13, 32.53)
    ),
    rbind(
      c(-97.15, 25.95), c(-97.38, 27.80), c(-96.40, 28.45), c(-94.80, 29.30),
      c(-93.35, 29.75), c(-91.40, 29.50), c(-89.40, 29.15), c(-88.80, 30.25),
      c(-87.50, 30.28), c(-85.66, 30.15), c(-84.20, 30.05), c(-82.80, 29.10),
      c(-82.80, 27.90), c(-82.45, 26.80), c(-81.80, 26.10), c(-81.10, 25.15),
      c(-80.35, 25.30)
    ),
    rbind(
      c(-80.13, 25.77), c(-80.03, 26.75), c(-80.55, 28.45), c(-81.30, 29.90),
      c(-81.40, 30.70), c(-80.85, 32.00), c(-79.90, 32.75), c(-78.88, 33.68),
      c(-77.80, 34.15), c(-76.50, 34.70), c(-75.53, 35.25), c(-75.97, 36.85),
      c(-75.10, 38.75), c(-74.00, 40.45), c(-73.95, 40.58), c(-72.00, 41.05),
      c(-71.30, 41.48), c(-70.00, 41.70), c(-70.65, 42.35), c(-70.75, 43.05),
      c(-70.20, 43.65), c(-69.00, 44.05), c(-68.20, 44.35), c(-66.98, 44.90)
    )
  )
  coast_pts <- do.call(rbind, lapply(seg_list, function(mat) {
    out <- list()
    for (k in seq_len(nrow(mat) - 1L)) {
      t_seq <- seq(0.0, 1.0, length.out = 7L)
      if (k > 1L) t_seq <- t_seq[-1L]
      out[[k]] <- cbind(
        mat[k, 1L] + t_seq * (mat[k + 1L, 1L] - mat[k, 1L]),
        mat[k, 2L] + t_seq * (mat[k + 1L, 2L] - mat[k, 2L])
      )
    }
    do.call(rbind, out)
  }))
  rad <- pi / 180.0
  c_lon <- coast_pts[, 1L] * rad
  c_lat <- coast_pts[, 2L] * rad
  cos_clat <- cos(c_lat)
  n <- length(lon)
  out_km <- numeric(n)
  chunk <- 5000L
  R_earth <- 6371.0
  for (s in seq(1L, n, by = chunk)) {
    e <- min(s + chunk - 1L, n)
    idx <- s:e
    qlon <- lon[idx] * rad
    qlat <- lat[idx] * rad
    dlon <- outer(qlon, c_lon, "-")
    dlat <- outer(qlat, c_lat, "-")
    a <- sin(0.5 * dlat)^2 + outer(cos(qlat), cos_clat, "*") * (sin(0.5 * dlon)^2)
    a <- pmin(pmax(a, 0.0), 1.0)
    d_km <- 2.0 * R_earth * asin(sqrt(a))
    out_km[idx] <- apply(d_km, 1L, min)
  }
  out_km
}

# Official USGS WBD HUC-2 polygon loader (hard failure if polygons are absent)
load_official_wbd_huc2 <- function(huc2_path = "", data_dir = "data/ghcn_prism", log_fn = message) {
  if (!requireNamespace("sf", quietly = TRUE)) {
    stop("Package 'sf' is required for official USGS WBD HUC-2 polygon assignment.")
  }
  candidates <- character(0L)
  if (nzchar(huc2_path)) candidates <- c(candidates, huc2_path)
  candidates <- c(
    candidates,
    list.files(file.path(data_dir, "wbd_huc2"), pattern = "\\.(gpkg|geojson|json|shp)$",
               recursive = TRUE, full.names = TRUE)
  )
  candidates <- candidates[file.exists(candidates)]
  if (length(candidates) == 0L) {
    stop("Official USGS WBD HUC-2 polygon file not found in --huc2-path or ",
         file.path(data_dir, "wbd_huc2"),
         ". Refusing to fall back to approximate centroids.")
  }
  f_wbd <- candidates[1L]
  log_fn("Loading official USGS WBD HUC-2 polygons via sf from: ", f_wbd)
  sf::sf_use_s2(FALSE)
  wbd <- sf::st_read(f_wbd, quiet = TRUE)
  hcol <- intersect(c("huc2", "HUC2", "HUC_2", "huc_2"), names(wbd))
  if (length(hcol) == 0L) stop("No huc2 column found in WBD layer: ", f_wbd)
  wbd <- wbd[, hcol[1L]]
  names(wbd)[1L] <- "huc2"
  wbd$huc2 <- sprintf("%02d", suppressWarnings(as.integer(as.character(wbd$huc2))))
  wbd <- wbd[wbd$huc2 %in% names(HUC2_NAMES), ]
  wbd <- sf::st_make_valid(wbd)
  # Dissolve multi-feature regions into one geometry per HUC-2 code (01..18)
  u_codes <- sort(unique(wbd$huc2))
  if (length(u_codes) < 18L) {
    stop("Expected all 18 CONUS USGS WBD HUC-2 polygons (01..18); found only ",
         length(u_codes), ": ", paste(u_codes, collapse = ","))
  }
  wbd <- sf::st_transform(wbd, 4326L)
  geom_list <- lapply(u_codes, function(hc) {
    sf::st_union(sf::st_geometry(wbd[wbd$huc2 == hc, ]))
  })
  wbd_out <- sf::st_sf(
    huc2 = u_codes,
    huc2_name = unname(HUC2_NAMES[u_codes]),
    geometry = do.call(c, geom_list),
    crs = 4326L
  )
  wbd_out <- sf::st_make_valid(wbd_out)
  log_fn("Verified official USGS WBD HUC-2 polygons: ", nrow(wbd_out), "/18 CONUS regions loaded.")
  wbd_out
}

assign_huc2_stations <- function(df, wbd_sf, log_fn = message) {
  sf::sf_use_s2(FALSE)
  pts <- sf::st_as_sf(df[, c("lon", "lat")], coords = c("lon", "lat"), crs = 4326L)
  pts$.pt_id <- seq_len(nrow(df))
  joined <- sf::st_join(pts, wbd_sf[, "huc2"], join = sf::st_within, left = TRUE)
  joined <- joined[!duplicated(joined$.pt_id), , drop = FALSE]
  joined <- joined[order(joined$.pt_id), , drop = FALSE]
  res <- as.character(joined$huc2)
  miss <- which(is.na(res) | !(res %in% names(HUC2_NAMES)))
  n_within <- nrow(df) - length(miss)
  if (length(miss) > 0L) {
    near_idx <- sf::st_nearest_feature(pts[miss, ], wbd_sf)
    res[miss] <- as.character(wbd_sf$huc2[near_idx])
  }
  log_fn("Official USGS WBD HUC-2 assignment: ", n_within, " exact st_within + ",
         length(miss), " coastal-edge nearest-polygon snap (total=", nrow(df), ").")
  stopifnot(length(res) == nrow(df), all(res %in% names(HUC2_NAMES)))
  res
}

# Build 25 km Albers equal-area quadrature grid inside official WBD HUC-2 polygons
# (for exact Thiessen area-weighted basin means) and export simplified boundaries for Fig. S1.
export_wbd_huc2_quadrature_and_boundaries <- function(wbd_sf, data_dir, out_dir,
                                                      grid_km = 25.0, log_fn = message) {
  sf::sf_use_s2(FALSE)
  wbd_albers <- sf::st_transform(wbd_sf, 5070L)
  bb <- sf::st_bbox(wbd_albers)
  xs <- seq(as.numeric(bb["xmin"]) + 0.5 * grid_km * 1000.0,
            as.numeric(bb["xmax"]), by = grid_km * 1000.0)
  ys <- seq(as.numeric(bb["ymin"]) + 0.5 * grid_km * 1000.0,
            as.numeric(bb["ymax"]), by = grid_km * 1000.0)
  gmat <- expand.grid(x_m = xs, y_m = ys)
  g_sf <- sf::st_as_sf(gmat, coords = c("x_m", "y_m"), crs = 5070L)
  g_sf$.gid <- seq_len(nrow(gmat))
  gj <- sf::st_join(g_sf, wbd_albers[, "huc2"], join = sf::st_within, left = FALSE)
  gj <- gj[!duplicated(gj$.gid), , drop = FALSE]
  coords_m <- sf::st_coordinates(gj)
  # Convert EPSG:5070 coordinates to Snyder km via lon/lat to guarantee 100% alignment
  g_ll <- sf::st_coordinates(sf::st_transform(gj, 4326L))
  xy_km <- project_albers_epsg5070_km(g_ll[, 1L], g_ll[, 2L])
  quad_df <- data.frame(
    huc2 = as.character(gj$huc2),
    x_km = xy_km[, "x_km"],
    y_km = xy_km[, "y_km"],
    lon  = g_ll[, 1L],
    lat  = g_ll[, 2L],
    stringsAsFactors = FALSE
  )
  quad_df <- quad_df[order(quad_df$huc2, quad_df$x_km, quad_df$y_km), , drop = FALSE]
  quad_path <- file.path(data_dir, "wbd_huc2_quadrature_25km.csv")
  utils::write.csv(quad_df, quad_path, row.names = FALSE)
  log_fn("Exported 25 km official WBD HUC-2 quadrature grid (", nrow(quad_df),
         " equal-area cells across ", length(unique(quad_df$huc2)), "/18 basins) to ", quad_path)

  # Export simplified polygon rings (~5 km tolerance in Albers) for Supplement Figure S1
  wbd_simp <- sf::st_simplify(wbd_albers, dTolerance = 5000.0, preserveTopology = TRUE)
  wbd_simp_ll <- sf::st_transform(wbd_simp, 4326L)
  b_rows <- list()
  ring_counter <- 0L
  for (i in seq_len(nrow(wbd_simp_ll))) {
    h2 <- wbd_simp_ll$huc2[i]
    h2n <- wbd_simp_ll$huc2_name[i]
    geom_raw <- sf::st_geometry(wbd_simp_ll[i, ])
    geom_poly <- tryCatch(sf::st_collection_extract(geom_raw, "POLYGON"), error = function(e) geom_raw)
    geom_i <- sf::st_cast(geom_poly, "POLYGON", warn = FALSE)
    for (p_idx in seq_along(geom_i)) {
      mat_ll <- sf::st_coordinates(geom_i[[p_idx]])
      # Keep exterior ring (L1 == 1) with at least 4 vertices
      ext <- mat_ll[mat_ll[, "L1"] == 1L, c("X", "Y"), drop = FALSE]
      if (nrow(ext) < 4L) next
      # Clip tiny offshore islets far outside CONUS box
      if (mean(ext[, 1L]) < -126.0 || mean(ext[, 1L]) > -65.0 ||
          mean(ext[, 2L]) < 23.5 || mean(ext[, 2L]) > 50.5) next
      ring_counter <- ring_counter + 1L
      xy_b <- project_albers_epsg5070_km(ext[, 1L], ext[, 2L])
      b_rows[[length(b_rows) + 1L]] <- data.frame(
        huc2 = h2,
        huc2_name = h2n,
        ring_id = ring_counter,
        vert_idx = seq_len(nrow(ext)),
        lon = round(ext[, 1L], 4L),
        lat = round(ext[, 2L], 4L),
        x_km = round(xy_b[, "x_km"], 2L),
        y_km = round(xy_b[, "y_km"], 2L),
        stringsAsFactors = FALSE
      )
    }
  }
  b_df <- do.call(rbind, b_rows)
  b_path <- file.path(out_dir, "wbd_huc2_conus_boundaries.csv")
  utils::write.csv(b_df, b_path, row.names = FALSE)
  log_fn("Exported official WBD HUC-2 simplified boundaries (", nrow(b_df),
         " vertices, ", ring_counter, " rings) to ", b_path)
  list(quad_df = quad_df, quad_path = quad_path, boundary_path = b_path)
}

compute_thiessen_area_weights <- function(st_x_km, st_y_km, q_x_km, q_y_km) {
  n_st <- length(st_x_km)
  if (n_st == 1L) return(1.0)
  n_q <- length(q_x_km)
  if (n_q == 0L) return(rep(1.0 / n_st, n_st))
  # Assign each equal-area quadrature cell inside the HUC-2 polygon to nearest held-out station
  counts <- integer(n_st)
  chunk <- 2000L
  for (s in seq(1L, n_q, by = chunk)) {
    e <- min(s + chunk - 1L, n_q)
    dx <- outer(q_x_km[s:e], st_x_km, "-")
    dy <- outer(q_y_km[s:e], st_y_km, "-")
    best <- max.col(-(dx * dx + dy * dy), ties.method = "first")
    tab <- tabulate(best, nbins = n_st)
    counts <- counts + tab
  }
  tot <- sum(counts)
  if (tot <= 0L) rep(1.0 / n_st, n_st) else as.numeric(counts) / as.numeric(tot)
}

# ------------------------------------------------------------------------------
# 6. Joint Spatial Predictive Engines (Zero Independent-Draw Artifacts!)
# ------------------------------------------------------------------------------
# Helper: Draw exact hybrid sequential Vecchia joint trajectories from a
# precomputed bspmgp::build_hybrid_seq_vecchia_cache() object (used by
# Hard-Partition Gaussian NNGP and Cell-Wise Yeo-Johnson NNGP).
sample_hybrid_vecchia_gaussian <- function(cache, coarse_hat, sigma2, eta, B) {
  nr <- length(coarse_hat)
  if (nr == 0L) {
    return(list(f_draws = matrix(0.0, B, 0L), y_draws = matrix(0.0, B, 0L)))
  }
  seq_ord <- cache$seq_order
  f_hat <- coarse_hat + cache$rhat
  Xi <- matrix(stats::rnorm(B * nr), nrow = B, ncol = nr)
  Zeta <- matrix(stats::rnorm(B * nr), nrow = B, ncol = nr)

  w_tilde_seq <- matrix(0.0, nrow = B, ncol = nr)
  sqrt_sig <- sqrt(max(sigma2, 1e-8))
  for (j in seq_len(nr)) {
    orig_j <- seq_ord[j]
    prev_idx <- cache$idx_te[[j]]
    pred_part <- if (length(prev_idx) > 0L) {
      as.numeric(w_tilde_seq[, prev_idx, drop = FALSE] %*% cache$c_te[[j]])
    } else {
      numeric(B)
    }
    w_tilde_seq[, j] <- pred_part + sqrt_sig * sqrt(cache$d_seq[j]) * Xi[, orig_j]
  }
  w_tilde <- matrix(0.0, nrow = B, ncol = nr)
  w_tilde[, seq_ord] <- w_tilde_seq

  f_draws <- sweep(w_tilde, 2L, f_hat, "+")
  eps_mat <- sqrt_sig * sqrt(max(eta, 0.0)) * Zeta
  y_draws <- f_draws + eps_mat
  list(f_draws = f_draws, y_draws = y_draws)
}

# Method 1: SB-BPP (bspmgp) with T_mgp = 0, n_blocks_1d = 6, joint sequential Vecchia + v0 + Gaussian-copula empirical LOO
fit_predict_sbbpp <- function(coords_tr, y_tr, X_tr, coords_te, X_te, cfg, seed) {
  set.seed(seed)
  t0 <- proc.time()[["elapsed"]]
  fit <- bspmgp::fit_bsp_mgp(
    coords_tr, y_tr, X_cov = X_tr,
    partition = TRUE, B = cfg$B, T_mgp = 0L,
    n_knots_1d = cfg$n_knots, lambda = cfg$lambda,
    bagging = "spatial_block", n_blocks_1d = cfg$n_blocks_1d,
    min_leaf = cfg$min_leaf, max_depth = cfg$max_depth,
    use_nngp = TRUE, m_nn = cfg$m_nn,
    h_halo = cfg$h_halo, enable_halo = TRUE
  )
  t1 <- proc.time()[["elapsed"]]
  pred <- bspmgp::predict_bsp_mgp(
    fit, coords_te, new_X_cov = X_te,
    enable_halo = TRUE, gaussian_y = FALSE, m_te = cfg$m_nn
  )
  t2 <- proc.time()[["elapsed"]]

  list(
    tree = fit$tree,
    f_draws = pred$f_draws,
    y_draws = pred$y_draws,
    fit_sec = t1 - t0,
    pred_sec = t2 - t1
  )
}

# Method 2: Hard-Partition Gaussian NNGP (same Stage 1 GEB tree, h_eff = 0,
# plug-in Matern-3/2 NNGP with T_mgp = 0, no bagging, exact hybrid sequential Vecchia joint draws)
fit_predict_hard_gaussian_nngp <- function(coords_tr, y_tr, X_tr, coords_te, X_te, geb_tree, cfg, seed) {
  set.seed(seed)
  t0 <- proc.time()[["elapsed"]]
  n_leaves <- geb_tree$n_leaves
  cell_fits <- vector("list", n_leaves)
  for (r in seq_len(n_leaves)) {
    lf <- geb_tree$leaves[[r]]
    idx <- lf$idx # strict hard partition (h_eff = 0)
    cell_fits[[r]] <- bspmgp::fit_rls_mgp_cell(
      coords = coords_tr[idx, , drop = FALSE], y = y_tr[idx],
      bbox = lf$bbox,
      X_cov = if (is.null(X_tr)) NULL else X_tr[idx, , drop = FALSE],
      B = 1L, T_mgp = 0L, n_knots_1d = cfg$n_knots, lambda = cfg$lambda,
      bagging = "none", n_blocks_1d = cfg$n_blocks_1d,
      use_nngp = TRUE, m_nn = cfg$m_nn
    )
  }
  t1 <- proc.time()[["elapsed"]]

  m_te <- nrow(coords_te)
  B <- cfg$B
  cell_id <- bspmgp::assign_geb_cells(geb_tree, coords_te)
  f_draws <- matrix(0.0, nrow = B, ncol = m_te)
  y_draws <- matrix(0.0, nrow = B, ncol = m_te)

  for (r in seq_len(n_leaves)) {
    rows <- which(cell_id == r)
    nr <- length(rows)
    if (nr == 0L) next
    cf <- cell_fits[[r]]
    Phi_new <- bspmgp::build_wendland_design(
      coords_te[rows, , drop = FALSE], cf$bbox,
      n_knots_1d = cf$n_knots_1d,
      X_cov = if (is.null(X_te)) NULL else X_te[rows, , drop = FALSE]
    )
    coarse_hat <- as.numeric(Phi_new %*% cf$beta_hat)
    cache <- bspmgp::build_hybrid_seq_vecchia_cache(
      train_coords = cf$coords,
      train_resid = cf$coarse_res,
      train_Phi = cf$Phi,
      test_coords = coords_te[rows, , drop = FALSE],
      test_Phi = Phi_new,
      ell = cf$vp$ell,
      eta = cf$vp$eta,
      m_tr = cf$m_nn,
      m_te = cfg$m_nn
    )
    jv <- sample_hybrid_vecchia_gaussian(cache, coarse_hat, cf$vp$sigma2, cf$vp$eta, B)
    f_draws[, rows] <- jv$f_draws
    y_draws[, rows] <- jv$y_draws
  }
  t2 <- proc.time()[["elapsed"]]

  list(f_draws = f_draws, y_draws = y_draws, fit_sec = t1 - t0, pred_sec = t2 - t1)
}

# Method 3: Cell-Wise Yeo-Johnson NNGP (same Stage 1 GEB hard partition,
# cell-wise profile-MLE Yeo-Johnson transform, hybrid sequential Vecchia joint draws)
yj_transform <- function(x, lambda) {
  out <- numeric(length(x))
  pos <- x >= 0.0
  if (any(pos)) {
    xp <- x[pos]
    out[pos] <- if (abs(lambda) < 1e-6) log1p(xp) else ((xp + 1.0)^lambda - 1.0) / lambda
  }
  if (any(!pos)) {
    xn <- -x[!pos]
    l2 <- 2.0 - lambda
    out[!pos] <- if (abs(l2) < 1e-6) -log1p(xn) else -((xn + 1.0)^l2 - 1.0) / l2
  }
  out
}

yj_log_jac <- function(x, lambda) {
  s <- 0.0
  pos <- x >= 0.0
  if (any(pos)) s <- s + (lambda - 1.0) * sum(log1p(x[pos]))
  if (any(!pos)) s <- s + (1.0 - lambda) * sum(log1p(-x[!pos]))
  s
}

yj_inv <- function(z, lambda) {
  out <- numeric(length(z))
  pos <- z >= 0.0
  if (any(pos)) {
    zp <- z[pos]
    if (abs(lambda) < 1e-6) {
      out[pos] <- expm1(pmin(zp, 12.0))
    } else {
      base <- pmax(1.0 + lambda * zp, 1e-6)
      out[pos] <- exp(pmin(log(base) / lambda, 12.0)) - 1.0
    }
  }
  if (any(!pos)) {
    zn <- z[!pos]
    l2 <- 2.0 - lambda
    if (abs(l2) < 1e-6) {
      out[!pos] <- -expm1(pmin(-zn, 12.0))
    } else {
      base <- pmax(1.0 - l2 * zn, 1e-6)
      out[!pos] <- -(exp(pmin(log(base) / l2, 12.0)) - 1.0)
    }
  }
  out
}

fit_predict_cellwise_yj_nngp <- function(coords_tr, y_tr, X_tr, coords_te, X_te, geb_tree, cfg, seed) {
  set.seed(seed)
  t0 <- proc.time()[["elapsed"]]
  n_leaves <- geb_tree$n_leaves
  cell_fits <- vector("list", n_leaves)
  warps <- vector("list", n_leaves)

  for (r in seq_len(n_leaves)) {
    lf <- geb_tree$leaves[[r]]
    idx <- lf$idx
    c_r <- coords_tr[idx, , drop = FALSE]
    y_r <- y_tr[idx]
    X_r <- if (is.null(X_tr)) NULL else X_tr[idx, , drop = FALSE]

    loc_r <- stats::median(y_r)
    sc_r  <- max(stats::mad(y_r, constant = 1.4826), 0.25 * stats::sd(y_r), 1.0)
    y_std <- (y_r - loc_r) / sc_r

    Phi_r <- bspmgp::build_wendland_design(c_r, lf$bbox, n_knots_1d = cfg$n_knots, X_cov = X_r)
    d_cov_r <- if (is.null(X_r)) 0L else ncol(X_r)
    p_r <- ncol(Phi_r)
    pen_diag <- rep(cfg$lambda, p_r)
    pen_diag[1L] <- 1e-6
    if (d_cov_r > 0L) pen_diag[(p_r - d_cov_r + 1L):p_r] <- 1e-4
    D_pen <- diag(pen_diag, p_r)
    P0 <- solve(crossprod(Phi_r) + D_pen)

    prof_ll <- function(lam) {
      z <- yj_transform(y_std, lam)
      res <- z - as.numeric(Phi_r %*% (P0 %*% crossprod(Phi_r, z)))
      rss <- max(sum(res * res) / length(z), 1e-10)
      -0.5 * length(z) * log(rss) + yj_log_jac(y_std, lam)
    }
    opt <- stats::optimize(prof_ll, interval = c(0.05, 1.95), maximum = TRUE)
    lam_r <- opt$maximum
    z_r <- yj_transform(y_std, lam_r)
    warps[[r]] <- list(loc = loc_r, scale = sc_r, lambda = lam_r)

    cell_fits[[r]] <- bspmgp::fit_rls_mgp_cell(
      coords = c_r, y = z_r, bbox = lf$bbox, X_cov = X_r,
      B = 1L, T_mgp = 0L, n_knots_1d = cfg$n_knots, lambda = cfg$lambda,
      bagging = "none", n_blocks_1d = cfg$n_blocks_1d,
      use_nngp = TRUE, m_nn = cfg$m_nn
    )
  }
  t1 <- proc.time()[["elapsed"]]

  m_te <- nrow(coords_te)
  B <- cfg$B
  cell_id <- bspmgp::assign_geb_cells(geb_tree, coords_te)
  f_draws <- matrix(0.0, nrow = B, ncol = m_te)
  y_draws <- matrix(0.0, nrow = B, ncol = m_te)

  for (r in seq_len(n_leaves)) {
    rows <- which(cell_id == r)
    nr <- length(rows)
    if (nr == 0L) next
    cf <- cell_fits[[r]]
    wp <- warps[[r]]
    Phi_new <- bspmgp::build_wendland_design(
      coords_te[rows, , drop = FALSE], cf$bbox,
      n_knots_1d = cf$n_knots_1d,
      X_cov = if (is.null(X_te)) NULL else X_te[rows, , drop = FALSE]
    )
    coarse_hat <- as.numeric(Phi_new %*% cf$beta_hat)
    cache <- bspmgp::build_hybrid_seq_vecchia_cache(
      train_coords = cf$coords,
      train_resid = cf$coarse_res,
      train_Phi = cf$Phi,
      test_coords = coords_te[rows, , drop = FALSE],
      test_Phi = Phi_new,
      ell = cf$vp$ell,
      eta = cf$vp$eta,
      m_tr = cf$m_nn,
      m_te = cfg$m_nn
    )
    jv <- sample_hybrid_vecchia_gaussian(cache, coarse_hat, cf$vp$sigma2, cf$vp$eta, B)
    # Integrate Gaussian observation noise in transformed space via 9-point Gauss-Hermite
    # quadrature so f_draws targets the conditional mean E[Y | z_f] rather than the median.
    sig_eps_z <- sqrt(max(cf$vp$sigma2 * cf$vp$eta, 0.0))
    zf_vec <- as.numeric(jv$f_draws)
    ef_std <- numeric(length(zf_vec))
    for (q in seq_along(GH9_Z_NODES)) {
      ef_std <- ef_std + GH9_WEIGHTS[q] * yj_inv(zf_vec + sig_eps_z * GH9_Z_NODES[q], wp$lambda)
    }
    f_draws[, rows] <- wp$loc + wp$scale * matrix(ef_std, nrow = B, ncol = nr)
    y_draws[, rows] <- wp$loc + wp$scale * matrix(yj_inv(as.numeric(jv$y_draws), wp$lambda), nrow = B, ncol = nr)
  }
  t2 <- proc.time()[["elapsed"]]

  list(f_draws = f_draws, y_draws = y_draws, fit_sec = t1 - t0, pred_sec = t2 - t1)
}

# Method 4: GpGp (CRAN Vecchia GP: GpGp::fit_model + GpGp::cond_sim joint draws)
fit_predict_gpgp <- function(coords_tr, y_tr, X_tr, coords_te, X_te, cfg, seed, log_fn) {
  if (!requireNamespace("GpGp", quietly = TRUE)) {
    stop("CRAN package 'GpGp' is required for Section 5 baselines. Install via install.packages('GpGp').")
  }
  set.seed(seed)
  # Add tiny coordinate jitter if duplicate station coords exist (rare, guards Cholesky)
  dup_tr <- duplicated(coords_tr)
  if (any(dup_tr)) {
    coords_tr[dup_tr, ] <- coords_tr[dup_tr, , drop = FALSE] +
      matrix(stats::rnorm(2L * sum(dup_tr), sd = 1e-7), ncol = 2L)
  }
  dup_te <- duplicated(rbind(coords_tr, coords_te))[(nrow(coords_tr) + 1L):(nrow(coords_tr) + nrow(coords_te))]
  if (any(dup_te)) {
    coords_te[dup_te, ] <- coords_te[dup_te, , drop = FALSE] +
      matrix(stats::rnorm(2L * sum(dup_te), sd = 1e-7), ncol = 2L)
  }
  X_design_tr <- cbind(intercept = 1.0, X_tr)
  X_design_te <- cbind(intercept = 1.0, X_te)

  t0 <- proc.time()[["elapsed"]]
  fit <- GpGp::fit_model(
    y = y_tr,
    locs = coords_tr,
    X = X_design_tr,
    covfun_name = "matern_isotropic",
    m_seq = cfg$gpgp_m_seq,
    silent = TRUE
  )
  t1 <- proc.time()[["elapsed"]]

  # cond_sim returns n_test x nsims matrix of joint conditional draws of noisy Y(s_0)
  sims <- GpGp::cond_sim(
    fit = fit,
    locs_pred = coords_te,
    X_pred = X_design_te,
    m = cfg$gpgp_m_sim,
    nsims = cfg$B
  )
  t2 <- proc.time()[["elapsed"]]
  y_draws <- t(as.matrix(sims)) # B x m_te

  list(
    f_draws = y_draws,
    y_draws = y_draws,
    fit_sec = t1 - t0,
    pred_sec = t2 - t1,
    covparms = fit$covparms,
    pkg_version = as.character(utils::packageVersion("GpGp"))
  )
}

# Method 5: LatticeKrig (CRAN Multiresolution GP: LKrig + LKrig.sim.conditional)
fit_predict_latticekrig <- function(coords_tr, y_tr, X_tr, coords_te, X_te, cfg, seed, log_fn) {
  if (!requireNamespace("LatticeKrig", quietly = TRUE)) {
    stop("CRAN package 'LatticeKrig' is required for Section 5 baselines. Install via install.packages('LatticeKrig').")
  }
  set.seed(seed)
  t0 <- proc.time()[["elapsed"]]
  fit <- tryCatch({
    LatticeKrig::LatticeKrig(
      x = coords_tr,
      y = y_tr,
      Z = X_tr,
      nlevel = cfg$lk_nlevel,
      NC = cfg$lk_nc,
      a.wght = cfg$lk_awght
    )
  }, error = function(e) {
    log_fn("LatticeKrig default call note: ", conditionMessage(e), "; retrying with explicit LKinfo.", level = "WARN")
    lk_info <- LatticeKrig::LKrigSetup(
      x = coords_tr, nlevel = cfg$lk_nlevel, NC = cfg$lk_nc, a.wght = cfg$lk_awght,
      LKGeometry = "LKRectangle", normalize = TRUE
    )
    LatticeKrig::LatticeKrig(x = coords_tr, y = y_tr, Z = X_tr, LKinfo = lk_info)
  })
  t1 <- proc.time()[["elapsed"]]

  # Pass split-specific seed to LKrig.sim.conditional (default is fixed 42)
  # and re-seed immediately afterward so nugget draws and randomized PIT stay on
  # an independent per-split RNG stream.
  lk_sim_seed <- as.integer((abs(as.numeric(seed)) %% 100000000L) + 1000L)
  sim_obj <- LatticeKrig::LKrig.sim.conditional(
    fit,
    x.grid = coords_te,
    Z.grid = X_te,
    M = cfg$B,
    seed = lk_sim_seed
  )
  set.seed(as.integer(seed) + 100000L)
  t2 <- proc.time()[["elapsed"]]

  # g.draw is n_test x M latent conditional draws; add iid observation noise
  # with estimated nugget SD fit$tau.MLE (LatticeKrig 9.x stores nugget SD in tau.MLE).
  f_mat <- if (!is.null(sim_obj$g.draw)) t(as.matrix(sim_obj$g.draw)) else {
    pred_mu <- as.numeric(stats::predict(fit, xnew = coords_te, Znew = X_te))
    matrix(pred_mu, nrow = cfg$B, ncol = nrow(coords_te), byrow = TRUE)
  }
  tau_mle <- if (!is.null(fit$tau.MLE) && is.finite(fit$tau.MLE) && fit$tau.MLE > 0.0) {
    as.numeric(fit$tau.MLE)
  } else {
    stop("LatticeKrig fit$tau.MLE is missing or non-positive; refusing to sample zero observation noise.")
  }
  lambda_mle <- if (!is.null(fit$MLE) && !is.null(fit$MLE$lambda.MLE)) {
    as.numeric(fit$MLE$lambda.MLE)
  } else if (!is.null(fit$lambda.MLE)) {
    as.numeric(fit$lambda.MLE)
  } else if (!is.null(fit$lambda)) {
    as.numeric(fit$lambda)
  } else {
    NA_real_
  }
  y_draws <- f_mat + matrix(stats::rnorm(cfg$B * nrow(coords_te), sd = tau_mle),
                            nrow = cfg$B, ncol = nrow(coords_te))
  log_fn(sprintf("  [LatticeKrig] tau.MLE=%.3f mm | lambda.MLE=%s | lk_seed=%d",
                 tau_mle,
                 if (is.finite(lambda_mle)) sprintf("%.4g", lambda_mle) else "NA",
                 lk_sim_seed))

  list(
    f_draws = f_mat,
    y_draws = y_draws,
    fit_sec = t1 - t0,
    pred_sec = t2 - t1,
    tau_mle = tau_mle,
    lambda_mle = lambda_mle,
    pkg_version = as.character(utils::packageVersion("LatticeKrig"))
  )
}

# ------------------------------------------------------------------------------
# 7. Exact Evaluation Metrics, Winkler95, W/cal, PIT & HUC-2 Areal Scoring
# ------------------------------------------------------------------------------
compute_crps_vec <- function(y_draws, y_obs) {
  B <- nrow(y_draws)
  m <- ncol(y_draws)
  wt <- 2.0 * seq_len(B) - B - 1.0
  inv_b2 <- 1.0 / (as.numeric(B) * as.numeric(B))
  out <- numeric(m)
  for (i in seq_len(m)) {
    v <- sort(y_draws[, i])
    out[i] <- mean(abs(v - y_obs[i])) - sum(wt * v) * inv_b2
  }
  out
}

pinball_loss <- function(y_obs, q_pred, tau) {
  e <- y_obs - q_pred
  mean(ifelse(e >= 0.0, tau * e, (tau - 1.0) * e))
}

winkler_score_95 <- function(y_obs, lo, hi) {
  alpha <- 0.05
  width <- hi - lo
  pen_lo <- ifelse(y_obs < lo, (2.0 / alpha) * (lo - y_obs), 0.0)
  pen_hi <- ifelse(y_obs > hi, (2.0 / alpha) * (y_obs - hi), 0.0)
  mean(width + pen_lo + pen_hi)
}

evaluate_split_predictions <- function(test_df, res, month_str, split_type, split_id, seed,
                                       method_name, n_train, huc2_quad_by_code = NULL,
                                       huc2_total_counts = NULL, fold_x_range = NULL,
                                       compute_huc = TRUE, collect_pit_rel = TRUE) {
  y_obs <- test_df$y_anom_mm
  yd <- res$y_draws
  B <- nrow(yd)
  m <- ncol(yd)

  pred_mean <- colMeans(yd)
  pred_sd   <- apply(yd, 2L, stats::sd)
  # Weibull rank-adjusted type-6 quantiles (exact 95.00% coverage & 1.00% 99th-pct exceedance at B=199)
  y_lo95    <- apply(yd, 2L, stats::quantile, probs = 0.025, type = 6L, names = FALSE)
  y_hi95    <- apply(yd, 2L, stats::quantile, probs = 0.975, type = 6L, names = FALSE)
  yq95      <- apply(yd, 2L, stats::quantile, probs = 0.95,  type = 6L, names = FALSE)
  yq98      <- apply(yd, 2L, stats::quantile, probs = 0.98,  type = 6L, names = FALSE)
  yq99      <- apply(yd, 2L, stats::quantile, probs = 0.99,  type = 6L, names = FALSE)

  pt_rmse    <- sqrt(mean((y_obs - pred_mean)^2))
  crps_vec   <- compute_crps_vec(yd, y_obs)
  crps_mean  <- mean(crps_vec)
  y_cov95    <- mean(y_obs >= y_lo95 & y_obs <= y_hi95)
  y_width95  <- mean(y_hi95 - y_lo95)
  y_winkler95 <- winkler_score_95(y_obs, y_lo95, y_hi95)
  miss_lo25  <- mean(y_obs < y_lo95)
  miss_hi25  <- mean(y_obs > y_hi95)
  tail_asym  <- abs(miss_hi25 - miss_lo25)

  q95 <- as.numeric(stats::quantile(y_obs, probs = 0.95, names = FALSE))
  q98 <- as.numeric(stats::quantile(y_obs, probs = 0.98, names = FALSE))
  q99 <- as.numeric(stats::quantile(y_obs, probs = 0.99, names = FALSE))

  ind95 <- as.numeric(y_obs > q95)
  ind98 <- as.numeric(y_obs > q98)
  ind99 <- as.numeric(y_obs > q99)

  p95 <- colMeans(yd > q95)
  p98 <- colMeans(yd > q98)
  p99 <- colMeans(yd > q99)

  metrics_row <- data.frame(
    month       = month_str,
    split_type  = split_type,
    split_id    = split_id,
    seed        = seed,
    method      = method_name,
    n_train     = n_train,
    n_test      = m,
    pt_rmse     = pt_rmse,
    crps        = crps_mean,
    y_cov95     = y_cov95,
    y_width95   = y_width95,
    y_winkler95 = y_winkler95,
    miss_lo25   = miss_lo25,
    miss_hi25   = miss_hi25,
    tail_asym   = tail_asym,
    exc95_pred  = mean(p95),
    exc95_emp   = mean(ind95),
    brier95     = mean((p95 - ind95)^2),
    pinb95      = pinball_loss(y_obs, yq95, 0.95),
    exc98_pred  = mean(p98),
    exc98_emp   = mean(ind98),
    brier98     = mean((p98 - ind98)^2),
    pinb98      = pinball_loss(y_obs, yq98, 0.98),
    exc99_pred  = mean(p99),
    exc99_emp   = mean(ind99),
    brier99     = mean((p99 - ind99)^2),
    pinb99      = pinball_loss(y_obs, yq99, 0.99),
    runtime_sec = res$fit_sec + res$pred_sec,
    stringsAsFactors = FALSE
  )

  # Finite-B exact-uniform randomized PIT in [0, 1]
  pit_vals <- if (isTRUE(collect_pit_rel)) {
    vapply(seq_len(m), function(i) {
      d <- yd[, i]
      n_lt <- sum(d < y_obs[i])
      n_eq <- sum(d == y_obs[i])
      (n_lt + stats::runif(1L) * (n_eq + 1.0)) / (B + 1.0)
    }, numeric(1L))
  } else {
    numeric(0L)
  }

  # Upper-tail exceedance binary records for reliability aggregation
  q90 <- as.numeric(stats::quantile(y_obs, probs = 0.90, names = FALSE))
  p90 <- colMeans(yd > q90)
  ind90 <- as.numeric(y_obs > q90)

  # Official USGS WBD HUC-2 basin areal evaluations:
  # Primary estimand: Thiessen equal-area weighted basin mean over 25 km Albers
  # quadrature grid clipped to the official USGS WBD HUC-2 polygon (and under
  # contiguous spatial-block CV, clipped to the intersection with the held-out
  # easting band). Unweighted held-out station average is logged alongside.
  huc_df <- NULL
  if (isTRUE(compute_huc)) {
    huc_rows <- list()
    for (h2 in sort(unique(test_df$huc2))) {
      idx_h <- which(test_df$huc2 == h2)
      nh <- length(idx_h)
      if (nh == 0L) next
      # For contiguous spatial-block CV, only score basins substantially inside the held-out fold
      # (>= 5 held-out stations and >= 15% of the month's stations in that basin) so tiny border
      # slivers of 1-3 gauges do not distort basin-wide areal coverage.
      if (split_type == "spatial_block_cv" && !is.null(huc2_total_counts)) {
        tot_h <- as.integer(huc2_total_counts[h2])
        if (!is.na(tot_h) && tot_h >= 10L && (nh < 5L || (nh / tot_h) < 0.15)) next
      }

      q_sub <- if (!is.null(huc2_quad_by_code) && !is.null(huc2_quad_by_code[[h2]])) {
        huc2_quad_by_code[[h2]]
      } else {
        NULL
      }
      # Under block CV, clip basin quadrature cells to the held-out easting band
      # so held-out band-edge stations never absorb area weight outside the held-out fold.
      if (split_type == "spatial_block_cv" && !is.null(q_sub) && !is.null(fold_x_range)) {
        q_sub <- q_sub[q_sub$x_km >= fold_x_range[1L] & q_sub$x_km <= fold_x_range[2L], , drop = FALSE]
      }
      w_area <- if (!is.null(q_sub) && nrow(q_sub) > 0L) {
        compute_thiessen_area_weights(test_df$x_km[idx_h], test_df$y_km[idx_h],
                                      q_sub$x_km, q_sub$y_km)
      } else {
        rep(1.0 / nh, nh)
      }

      # Area-weighted basin estimand (primary)
      true_mean_h <- sum(w_area * y_obs[idx_h])
      areal_draws_h <- as.numeric(yd[, idx_h, drop = FALSE] %*% w_area)
      qs <- stats::quantile(areal_draws_h, probs = c(0.025, 0.975), type = 6L, names = FALSE)
      ar_cov <- as.numeric(true_mean_h >= qs[1L] && true_mean_h <= qs[2L])
      ar_w   <- qs[2L] - qs[1L]
      ar_err <- mean(areal_draws_h) - true_mean_h
      ar_wink <- winkler_score_95(true_mean_h, qs[1L], qs[2L])

      # Unweighted held-out station average (diagnostic companion)
      true_mean_u <- mean(y_obs[idx_h])
      areal_draws_u <- rowMeans(yd[, idx_h, drop = FALSE])
      qs_u <- stats::quantile(areal_draws_u, probs = c(0.025, 0.975), type = 6L, names = FALSE)
      ar_cov_u <- as.numeric(true_mean_u >= qs_u[1L] && true_mean_u <= qs_u[2L])
      ar_w_u   <- qs_u[2L] - qs_u[1L]
      ar_err_u <- mean(areal_draws_u) - true_mean_u
      ar_wink_u <- winkler_score_95(true_mean_u, qs_u[1L], qs_u[2L])

      huc_rows[[length(huc_rows) + 1L]] <- data.frame(
        month = month_str, split_type = split_type, split_id = split_id,
        huc2 = h2, huc2_name = unname(HUC2_NAMES[h2]), method = method_name,
        n_stations = nh,
        true_mean = true_mean_h, pred_mean = mean(areal_draws_h),
        ar_cov95 = ar_cov, ar_width95 = ar_w, ar_err = ar_err, ar_winkler95 = ar_wink,
        ar_cov95_unw = ar_cov_u, ar_width95_unw = ar_w_u,
        ar_err_unw = ar_err_u, ar_winkler95_unw = ar_wink_u,
        stringsAsFactors = FALSE
      )
    }
    if (length(huc_rows) > 0L) huc_df <- do.call(rbind, huc_rows)
  }

  # Pointwise predictions frame (used for Jan 2023 map dumps)
  pred_df <- data.frame(
    station_id = test_df$station_id,
    lon = test_df$lon, lat = test_df$lat,
    x_km = test_df$x_km, y_km = test_df$y_km,
    huc2 = test_df$huc2, elev_m = test_df$elev_m,
    normal_mm = test_df$prism_30yr_normal_mm,
    y_obs_mm = y_obs,
    method = method_name,
    pred_mean = pred_mean, pred_sd = pred_sd,
    y_lo95 = y_lo95, y_hi95 = y_hi95,
    y_q95 = yq95, y_q99 = yq99,
    p_exc95 = p95, p_exc99 = p99,
    crps = crps_vec,
    in_ca_zoom = (test_df$lon >= -124.5 & test_df$lon <= -114.0 &
                    test_df$lat >= 32.0 & test_df$lat <= 43.0),
    stringsAsFactors = FALSE
  )

  list(
    metrics = metrics_row,
    huc = huc_df,
    pit = pit_vals,
    rel = if (isTRUE(collect_pit_rel)) {
      list(
        tau90 = list(p = p90, ind = ind90),
        tau95 = list(p = p95, ind = ind95),
        tau98 = list(p = p98, ind = ind98),
        tau99 = list(p = p99, ind = ind99)
      )
    } else {
      NULL
    },
    predictions = pred_df
  )
}

# Helper: Compute Euclidean Albers distance (km) from each test station to nearest training station
compute_min_train_dist_km <- function(tr_x, tr_y, te_x, te_y) {
  n_te <- length(te_x)
  out <- numeric(n_te)
  chunk <- 500L
  for (s in seq(1L, n_te, by = chunk)) {
    e <- min(s + chunk - 1L, n_te)
    dx <- outer(te_x[s:e], tr_x, "-")
    dy <- outer(te_y[s:e], tr_y, "-")
    d2 <- dx * dx + dy * dy
    out[s:e] <- sqrt(apply(d2, 1L, min))
  }
  out
}

# ------------------------------------------------------------------------------
# 8. Split Builders (5 Random Splits + 5 Contiguous Geographic Macro-Region Bands)
# ------------------------------------------------------------------------------
build_month_splits <- function(df_m, cfg, month_str) {
  n <- nrow(df_m)
  # 5 Random 80/20 station holdout splits (seeds 202601..202605)
  rand_splits <- lapply(seq_len(cfg$n_folds), function(k) {
    sd <- RANDOM_SEEDS[k]
    set.seed(sd)
    n_tr <- as.integer(floor(cfg$train_frac * n))
    tr_idx <- sort(sample.int(n, size = n_tr, replace = FALSE))
    te_idx <- setdiff(seq_len(n), tr_idx)
    list(split_id = k, seed = sd, tr_idx = tr_idx, te_idx = te_idx,
         buf_mask = NULL, fold_x_range = NULL)
  })

  # 5 Genuinely Contiguous Geographic Macro-Region Bands across CONUS in Albers
  # EPSG:5070 easting (x_km): quintile bands from West Coast (Fold 1) to East Coast (Fold 5).
  # Each fold holds out one contiguous ~700-1400 km wide macro-region (zero checkerboard mixing).
  # Also computes Euclidean Albers distance to nearest training station to identify the
  # interior buffered extrapolation subset (>= cfg$buf_km from training boundary).
  q_breaks <- as.numeric(stats::quantile(df_m$x_km, probs = seq(0.0, 1.0, length.out = 6L), names = FALSE))
  q_breaks[1L] <- -Inf
  q_breaks[6L] <- Inf
  obs_fold <- as.integer(cut(df_m$x_km, breaks = q_breaks, include.lowest = TRUE, labels = FALSE))

  fold_meta_rows <- list()
  block_splits <- lapply(seq_len(cfg$n_folds), function(k) {
    te_idx <- which(obs_fold == k)
    tr_idx <- which(obs_fold != k)
    min_d <- compute_min_train_dist_km(df_m$x_km[tr_idx], df_m$y_km[tr_idx],
                                       df_m$x_km[te_idx], df_m$y_km[te_idx])
    buf_mask <- (min_d >= cfg$buf_km)
    fold_meta_rows[[k]] <<- data.frame(
      month = month_str,
      fold_id = k,
      x_min_km = min(df_m$x_km[te_idx]),
      x_max_km = max(df_m$x_km[te_idx]),
      lon_min = min(df_m$lon[te_idx]),
      lon_max = max(df_m$lon[te_idx]),
      n_train = length(tr_idx),
      n_test = length(te_idx),
      n_test_buf100 = sum(buf_mask),
      median_dist_to_train_km = stats::median(min_d),
      max_dist_to_train_km = max(min_d),
      stringsAsFactors = FALSE
    )
    list(split_id = k, seed = RANDOM_SEEDS[k] + 1000L,
         tr_idx = tr_idx, te_idx = te_idx,
         min_train_dist_km = min_d, buf_mask = buf_mask,
         fold_x_range = c(q_breaks[k], q_breaks[k + 1L]))
  })
  fold_meta_df <- do.call(rbind, fold_meta_rows)

  list(random_holdout = rand_splits, spatial_block_cv = block_splits,
       fold_meta = fold_meta_df)
}

# ------------------------------------------------------------------------------
# 9. Summary & Diagnostic Tables (Mean + Exact MCSEs, HUC-2, PIT/Reliability)
# ------------------------------------------------------------------------------
summarize_metrics_table <- function(df_by_split) {
  metric_cols <- c(
    "pt_rmse", "crps", "y_cov95", "y_width95", "y_winkler95",
    "miss_lo25", "miss_hi25", "tail_asym",
    "exc95_pred", "exc95_emp", "brier95", "pinb95",
    "exc98_pred", "exc98_emp", "brier98", "pinb98",
    "exc99_pred", "exc99_emp", "brier99", "pinb99",
    "runtime_sec"
  )

  agg_group <- function(sub_df, scope_label, month_label) {
    k_rep <- nrow(sub_df)
    row <- data.frame(
      scope = scope_label,
      month = month_label,
      split_type = sub_df$split_type[1L],
      method = sub_df$method[1L],
      n_splits = k_rep,
      stringsAsFactors = FALSE
    )
    for (col in metric_cols) {
      vals <- sub_df[[col]]
      row[[paste0(col, "_mean")]] <- mean(vals, na.rm = TRUE)
      row[[paste0(col, "_mcse")]] <- if (k_rep > 1L) stats::sd(vals, na.rm = TRUE) / sqrt(k_rep) else NA_real_
    }
    row
  }

  out_rows <- list()
  # Per-month summary
  combos_m <- unique(df_by_split[, c("month", "split_type", "method")])
  for (r in seq_len(nrow(combos_m))) {
    sub <- df_by_split[df_by_split$month == combos_m$month[r] &
                         df_by_split$split_type == combos_m$split_type[r] &
                         df_by_split$method == combos_m$method[r], , drop = FALSE]
    out_rows[[length(out_rows) + 1L]] <- agg_group(sub, "per_month", combos_m$month[r])
  }
  # Pooled across all months (and also record month-level MCSE via scope='pooled_month_mcse')
  combos_p <- unique(df_by_split[, c("split_type", "method")])
  for (r in seq_len(nrow(combos_p))) {
    sub <- df_by_split[df_by_split$split_type == combos_p$split_type[r] &
                         df_by_split$method == combos_p$method[r], , drop = FALSE]
    out_rows[[length(out_rows) + 1L]] <- agg_group(sub, "pooled_all_months", "ALL")
  }
  do.call(rbind, out_rows)
}

summarize_huc2_areal <- function(huc_raw_df) {
  combos <- unique(huc_raw_df[, c("huc2", "huc2_name", "split_type", "method")])
  rows <- vector("list", nrow(combos))
  for (r in seq_len(nrow(combos))) {
    sub <- huc_raw_df[huc_raw_df$huc2 == combos$huc2[r] &
                        huc_raw_df$split_type == combos$split_type[r] &
                        huc_raw_df$method == combos$method[r], , drop = FALSE]
    k <- nrow(sub)
    ar_rmse <- sqrt(mean(sub$ar_err^2))
    ar_w <- mean(sub$ar_width95)
    ar_cov <- mean(sub$ar_cov95)
    ar_cov_mcse <- if (k > 1L) stats::sd(sub$ar_cov95) / sqrt(k) else NA_real_
    ar_w_mcse <- if (k > 1L) stats::sd(sub$ar_width95) / sqrt(k) else NA_real_
    ar_wink_mcse <- if (k > 1L) stats::sd(sub$ar_winkler95) / sqrt(k) else NA_real_
    ar_wcal <- if (ar_rmse > 1e-9) ar_w / (3.919928 * ar_rmse) else NA_real_

    # Month-level clustered MCSE (safer when folds within a month share stations)
    m_cov <- tapply(sub$ar_cov95, sub$month, mean)
    m_wink <- tapply(sub$ar_winkler95, sub$month, mean)
    n_m <- length(m_cov)
    ar_cov_month_mcse <- if (n_m > 1L) stats::sd(as.numeric(m_cov)) / sqrt(n_m) else NA_real_
    ar_wink_month_mcse <- if (n_m > 1L) stats::sd(as.numeric(m_wink)) / sqrt(n_m) else NA_real_

    ar_rmse_u <- sqrt(mean(sub$ar_err_unw^2))
    ar_w_u <- mean(sub$ar_width95_unw)
    ar_wcal_u <- if (ar_rmse_u > 1e-9) ar_w_u / (3.919928 * ar_rmse_u) else NA_real_

    rows[[r]] <- data.frame(
      huc2 = combos$huc2[r],
      huc2_name = combos$huc2_name[r],
      split_type = combos$split_type[r],
      method = combos$method[r],
      n_splits = k,
      n_months = n_m,
      ar_cov95 = ar_cov,
      ar_cov95_mcse = ar_cov_mcse,
      ar_cov95_month_mcse = ar_cov_month_mcse,
      ar_width95 = ar_w,
      ar_width95_mcse = ar_w_mcse,
      ar_rmse = ar_rmse,
      ar_wcal = ar_wcal,
      ar_winkler95 = mean(sub$ar_winkler95),
      ar_winkler95_mcse = ar_wink_mcse,
      ar_winkler95_month_mcse = ar_wink_month_mcse,
      ar_cov95_unw = mean(sub$ar_cov95_unw),
      ar_width95_unw = ar_w_u,
      ar_rmse_unw = ar_rmse_u,
      ar_wcal_unw = ar_wcal_u,
      ar_winkler95_unw = mean(sub$ar_winkler95_unw),
      mean_n_stations = mean(sub$n_stations),
      stringsAsFactors = FALSE
    )
  }
  out <- do.call(rbind, rows)
  out[order(out$split_type, out$huc2, out$method), , drop = FALSE]
}

summarize_pit_and_reliability <- function(pit_records, rel_records) {
  # PIT 10 decile bins + upper-tail reliability at tau in {0.90, 0.95, 0.98, 0.99}
  out_rows <- list()
  combos <- unique(pit_records[, c("split_type", "method")])
  breaks <- seq(0.0, 1.0, by = 0.1)

  for (r in seq_len(nrow(combos))) {
    st <- combos$split_type[r]
    md <- combos$method[r]
    sub_p <- pit_records$pit[pit_records$split_type == st & pit_records$method == md]
    h <- graphics::hist(pmin(pmax(sub_p, 0.0), 1.0), breaks = breaks, plot = FALSE)
    n_tot <- length(sub_p)
    for (b in seq_len(10L)) {
      p_emp <- h$counts[b] / max(n_tot, 1L)
      se_p <- sqrt(max(p_emp * (1.0 - p_emp) / max(n_tot, 1L), 0.0))
      out_rows[[length(out_rows) + 1L]] <- data.frame(
        diag_type = "pit_decile",
        split_type = st,
        method = md,
        bin_or_tau = sprintf("[%.1f,%.1f]", breaks[b], breaks[b + 1L]),
        bin_mid = 0.5 * (breaks[b] + breaks[b + 1L]),
        count = h$counts[b],
        n_total = n_tot,
        pred_rate = 0.10,
        emp_rate = p_emp,
        ci_lo95 = max(0.0, p_emp - 1.96 * se_p),
        ci_hi95 = min(1.0, p_emp + 1.96 * se_p),
        stringsAsFactors = FALSE
      )
    }
  }

  rel_combos <- unique(rel_records[, c("split_type", "method", "tau")])
  prob_breaks <- c(0.0, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 0.70, 1.01)
  for (r in seq_len(nrow(rel_combos))) {
    st <- rel_combos$split_type[r]
    md <- rel_combos$method[r]
    tv <- rel_combos$tau[r]
    sub_r <- rel_records[rel_records$split_type == st &
                           rel_records$method == md &
                           rel_records$tau == tv, , drop = FALSE]
    grp <- cut(sub_r$p_pred, breaks = prob_breaks, include.lowest = TRUE, right = FALSE)
    for (lv in levels(grp)) {
      idx_g <- which(grp == lv)
      ng <- length(idx_g)
      if (ng == 0L) next
      p_hat <- mean(sub_r$p_pred[idx_g])
      y_hat <- mean(sub_r$ind[idx_g])
      se_b <- sqrt(max(y_hat * (1.0 - y_hat) / ng, 0.0))
      out_rows[[length(out_rows) + 1L]] <- data.frame(
        diag_type = "tail_reliability",
        split_type = st,
        method = md,
        bin_or_tau = sprintf("tau=%.2f|%s", tv, lv),
        bin_mid = p_hat,
        count = sum(sub_r$ind[idx_g]),
        n_total = ng,
        pred_rate = p_hat,
        emp_rate = y_hat,
        ci_lo95 = max(0.0, y_hat - 1.96 * se_b),
        ci_hi95 = min(1.0, y_hat + 1.96 * se_b),
        stringsAsFactors = FALSE
      )
    }
  }
  do.call(rbind, out_rows)
}

extract_jan2023_splits_table <- function(tree, norm_info, split_type_label, split_id) {
  if (length(tree$splits) == 0L) return(NULL)
  rows <- lapply(seq_along(tree$splits), function(i) {
    sp <- tree$splits[[i]]
    val_km <- if (sp$dim == 1L) {
      norm_info$x0 + sp$cut * norm_info$S_conus
    } else {
      norm_info$y0 + sp$cut * norm_info$S_conus
    }
    mid_other <- if (sp$dim == 1L) {
      norm_info$y0 + 0.5 * (sp$bbox[3L] + sp$bbox[4L]) * norm_info$S_conus
    } else {
      norm_info$x0 + 0.5 * (sp$bbox[1L] + sp$bbox[2L]) * norm_info$S_conus
    }
    geo_pt <- if (sp$dim == 1L) {
      inverse_albers_epsg5070_km(val_km, mid_other)
    } else {
      inverse_albers_epsg5070_km(mid_other, val_km)
    }
    p_cl <- if (!is.null(sp$p_cliff_bch)) sp$p_cliff_bch else sp$p_cliff
    s_cl <- if (!is.null(sp$s_cliff)) sp$s_cliff else p_cl
    data.frame(
      split_type = split_type_label,
      split_id = split_id,
      split_idx = i,
      split_dim = sp$dim,
      split_val_norm = sp$cut,
      split_val_km = val_km,
      bbox_xmin_km = norm_info$x0 + sp$bbox[1L] * norm_info$S_conus,
      bbox_xmax_km = norm_info$x0 + sp$bbox[2L] * norm_info$S_conus,
      bbox_ymin_km = norm_info$y0 + sp$bbox[3L] * norm_info$S_conus,
      bbox_ymax_km = norm_info$y0 + sp$bbox[4L] * norm_info$S_conus,
      lon_approx = geo_pt[1L, "lon"],
      lat_approx = geo_pt[1L, "lat"],
      gain = sp$gain,
      s_cliff = s_cl,
      p_cliff_bch = p_cl,
      h_eff = sp$halo_eff,
      stringsAsFactors = FALSE
    )
  })
  do.call(rbind, rows)
}

# Helper: Compare downloaded input SHA-256 hashes against committed manifest
verify_input_manifest <- function(manifest_path, accept_drift = FALSE, log_fn = message) {
  if (!nzchar(manifest_path) || !file.exists(manifest_path)) return(invisible(TRUE))
  sha_bin <- Sys.which("sha256sum")
  use_shasum <- FALSE
  if (!nzchar(sha_bin)) {
    sha_bin <- Sys.which("shasum")
    use_shasum <- nzchar(sha_bin)
  }
  if (!nzchar(sha_bin)) {
    log_fn("Manifest check skipped: neither sha256sum nor shasum found on PATH.", level = "WARN")
    return(invisible(FALSE))
  }
  lines <- readLines(manifest_path, warn = FALSE)
  mismatches <- character(0L)
  checked <- 0L
  for (ln in lines) {
    parts <- strsplit(trimws(ln), "\\s+")[[1L]]
    if (length(parts) < 2L || nchar(parts[1L]) != 64L) next
    exp_hash <- tolower(parts[1L])
    fpath <- parts[2L]
    if (!file.exists(fpath)) next
    out <- if (use_shasum) {
      system2(sha_bin, c("-a", "256", shQuote(fpath)), stdout = TRUE, stderr = FALSE)
    } else {
      system2(sha_bin, shQuote(fpath), stdout = TRUE, stderr = FALSE)
    }
    got_hash <- tolower(strsplit(trimws(out[1L]), "\\s+")[[1L]][1L])
    checked <- checked + 1L
    if (!identical(got_hash, exp_hash)) {
      mismatches <- c(mismatches, sprintf("%s (expected %s..., got %s...)",
                                          fpath, substr(exp_hash, 1L, 16L), substr(got_hash, 1L, 16L)))
    }
  }
  if (length(mismatches) > 0L) {
    msg <- paste0("Input SHA-256 manifest drift detected against ", manifest_path, ":\n  - ",
                  paste(mismatches, collapse = "\n  - "))
    if (isTRUE(accept_drift)) {
      log_fn(msg, " (accepted via --accept-manifest-drift)", level = "WARN")
    } else {
      stop(msg, "\nPass --accept-manifest-drift to intentionally accept reprocessed upstream files.")
    }
  } else if (checked == 0L) {
    log_fn("No local input file listed in ", manifest_path, " was found; nothing was verified.", level = "WARN")
  } else {
    log_fn("Verified ", checked, " local input file SHA-256 hash(es) match ", manifest_path, ".")
  }
  invisible(TRUE)
}

# Helper: Unified deterministic CSV output writer (used by both direct and --merge-dirs paths)
write_ghcn_outputs <- function(out_dir, all_metrics, all_huc, pit_list, rel_list,
                               all_folds, jan_preds, jan_splits, log_fn = message) {
  df_by_split <- do.call(rbind, all_metrics)
  df_by_split <- df_by_split[order(df_by_split$month, df_by_split$split_type,
                                   df_by_split$split_id, df_by_split$method), , drop = FALSE]
  df_summary  <- summarize_metrics_table(df_by_split)
  df_huc_raw  <- do.call(rbind, all_huc)
  df_huc_sum  <- summarize_huc2_areal(df_huc_raw)
  df_pit_rel  <- summarize_pit_and_reliability(do.call(rbind, pit_list), do.call(rbind, rel_list))

  utils::write.csv(df_by_split, file.path(out_dir, "ghcn_metrics_by_split.csv"), row.names = FALSE)
  utils::write.csv(df_summary,  file.path(out_dir, "ghcn_metrics_summary.csv"),  row.names = FALSE)
  utils::write.csv(df_huc_sum,  file.path(out_dir, "ghcn_huc2_areal.csv"),       row.names = FALSE)
  utils::write.csv(df_pit_rel,  file.path(out_dir, "ghcn_pit_reliability.csv"),  row.names = FALSE)
  if (length(all_folds) > 0L) {
    df_folds <- do.call(rbind, all_folds)
    df_folds <- df_folds[order(df_folds$month, df_folds$fold_id), , drop = FALSE]
    utils::write.csv(df_folds, file.path(out_dir, "ghcn_block_folds.csv"), row.names = FALSE)
  }
  if (length(jan_preds) > 0L) {
    utils::write.csv(do.call(rbind, jan_preds),
                     file.path(out_dir, "ghcn_jan2023_predictions.csv"), row.names = FALSE)
  }
  if (length(jan_splits) > 0L) {
    utils::write.csv(do.call(rbind, jan_splits),
                     file.path(out_dir, "ghcn_jan2023_splits.csv"), row.names = FALSE)
  }
  log_fn("ALL OUTPUTS WRITTEN SUCCESSFULLY to ", out_dir,
         " (metrics_by_split=", nrow(df_by_split), " rows, huc2=", nrow(df_huc_sum),
         " rows, pit_rel=", nrow(df_pit_rel), " rows)")
}

# ------------------------------------------------------------------------------
# 10. Main Execution Pipeline
# ------------------------------------------------------------------------------
main <- function() {
  cfg <- parse_cli_args(commandArgs(trailingOnly = TRUE))
  dir.create(cfg$data_dir, recursive = TRUE, showWarnings = FALSE)
  dir.create(cfg$out_dir, recursive = TRUE, showWarnings = FALSE)

  log_fn <- init_logger(file.path(cfg$out_dir, "ghcn_run.log"))
  log_fn("=== Section 5 GHCN-Daily + PRISM 30-yr Normals Real-Data Benchmark ===")
  log_fn("Pre-specified 6-month 2023 schedule: Jan 2023 chosen for extreme CA Atmospheric River; Mar/May/Jul/Sep/Nov 2023 for fixed bi-monthly seasonal contrast.")
  log_fn("Active months: ", paste(cfg$months, collapse = ", "),
         " | smoke_test=", cfg$smoke_test, " | B=", cfg$B,
         " | n_folds=", cfg$n_folds, " | n_blocks_1d=", cfg$n_blocks_1d,
         " | m_nn=", cfg$m_nn, " | min_leaf=", cfg$min_leaf,
         " | max_depth=", cfg$max_depth, " | buf_km=", cfg$buf_km)
  log_fn("Package versions: bspmgp=", check_pkg_version("bspmgp"),
         " | GpGp=", check_pkg_version("GpGp"),
         " | LatticeKrig=", check_pkg_version("LatticeKrig"),
         " | sf=", check_pkg_version("sf"),
         " | data.table=", check_pkg_version("data.table"))
  log_fn("GpGp settings: covfun_name='matern_isotropic', m_seq=c(",
         paste(cfg$gpgp_m_seq, collapse = ","), "), m_sim=", cfg$gpgp_m_sim)
  log_fn("LatticeKrig settings: nlevel=", cfg$lk_nlevel, ", NC=", cfg$lk_nc,
         ", a.wght=", cfg$lk_awght, ", LKrig.sim.conditional M=", cfg$B,
         ", observation-noise SD = fit$tau.MLE, per-split seed + RNG reset")
  log_fn("Data URLs: GHCN 2023 = https://www.ncei.noaa.gov/pub/data/ghcn/daily/by_year/2023.csv.gz | Stations = https://www.ncei.noaa.gov/pub/data/ghcn/daily/ghcnd-stations.txt | PRISM normals = Oregon State PRISM 1991-2020 30-yr monthly ppt normals | USGS WBD HUC-2 = The National Map WBD MapServer/1 & Staged Products")

  load_bspmgp(log_fn)

  # Save full sessionInfo() + system hardware diagnostics
  si_path <- file.path(cfg$out_dir, "ghcn_session_info.txt")
  si_lines <- c(
    paste("Timestamp:", format(Sys.time(), "%Y-%m-%d %H:%M:%S %Z")),
    paste("R version:", R.version.string),
    paste("Platform:", R.version$platform),
    paste("CPU cores:", parallel::detectCores()),
    "=== Installed Package Versions ===",
    paste("bspmgp:", check_pkg_version("bspmgp")),
    paste("GpGp:", check_pkg_version("GpGp")),
    paste("LatticeKrig:", check_pkg_version("LatticeKrig")),
    paste("sf:", check_pkg_version("sf")),
    paste("maps:", check_pkg_version("maps")),
    paste("data.table:", check_pkg_version("data.table")),
    "=== sessionInfo() ===",
    utils::capture.output(utils::sessionInfo())
  )
  writeLines(si_lines, si_path)
  log_fn("Wrote session info to ", si_path)

  # Fast merge mode for combining parallel per-month runs into pooled outputs
  if (nzchar(cfg$merge_dirs)) {
    part_dirs <- trimws(strsplit(cfg$merge_dirs, ",")[[1L]])
    part_dirs <- part_dirs[nzchar(part_dirs)]
    log_fn("=== Merging ", length(part_dirs), " monthly result directories into ", cfg$out_dir, " ===")
    all_metrics <- list(); all_huc <- list(); pit_list <- list(); rel_list <- list()
    jan_preds <- list(); jan_splits <- list(); all_folds <- list(); combined_logs <- character(0L)
    si_copied <- FALSE
    for (pd in part_dirs) {
      rds_p <- file.path(pd, "ghcn_raw_part.rds")
      if (!file.exists(rds_p)) stop("Missing raw part RDS in ", pd)
      obj <- readRDS(rds_p)
      all_metrics <- c(all_metrics, obj$all_metrics)
      all_huc     <- c(all_huc,     obj$all_huc)
      pit_list    <- c(pit_list,    obj$pit_list)
      rel_list    <- c(rel_list,    obj$rel_list)
      if (!is.null(obj$all_folds) && length(obj$all_folds) > 0L) all_folds <- c(all_folds, obj$all_folds)
      if (length(obj$jan_preds) > 0L)  jan_preds  <- c(jan_preds,  obj$jan_preds)
      if (length(obj$jan_splits) > 0L) jan_splits <- c(jan_splits, obj$jan_splits)
      lg_p <- file.path(pd, "ghcn_run.log")
      if (file.exists(lg_p)) {
        combined_logs <- c(combined_logs, paste0("\n--- PART LOG: ", basename(pd), " ---"), readLines(lg_p, warn = FALSE))
      }
      si_p <- file.path(pd, "ghcn_session_info.txt")
      if (!si_copied && file.exists(si_p)) {
        file.copy(si_p, file.path(cfg$out_dir, "ghcn_session_info.txt"), overwrite = TRUE)
        si_copied <- TRUE
      }
      log_fn("Loaded part from ", pd, " (metric rows=", length(obj$all_metrics), ")")
    }
    write_ghcn_outputs(cfg$out_dir, all_metrics, all_huc, pit_list, rel_list,
                       all_folds, jan_preds, jan_splits, log_fn = log_fn)
    if (length(combined_logs) > 0L) {
      cat(paste(combined_logs, collapse = "\n"), "\n",
          file = file.path(cfg$out_dir, "ghcn_run.log"), append = TRUE)
    }
    return(invisible(NULL))
  }

  # 1. Ingest GHCN-Daily 2023 monthly precipitation totals
  ghcn_all <- ingest_ghcn_2023_monthly(cfg, log_fn)
  ghcn_all <- ghcn_all[ghcn_all$month %in% cfg$months, , drop = FALSE]
  if (nrow(ghcn_all) == 0L) stop("No valid CONUS GHCN station-month rows found for months: ", paste(cfg$months, collapse = ", "))

  quad_df <- NULL
  already_prepared <- all(c("x_km", "y_km", "coast_dist_km", "huc2",
                            "prism_30yr_normal_mm", "y_anom_mm") %in% names(ghcn_all))
  if (already_prepared) {
    ghcn_all$huc2 <- sprintf("%02d", suppressWarnings(as.integer(as.character(ghcn_all$huc2))))
    stopifnot(all(ghcn_all$huc2 %in% names(HUC2_NAMES)))
    log_fn("Loaded pre-processed station-month CSV (", nrow(ghcn_all), " rows; official WBD HUC-2 regions=",
           length(unique(ghcn_all$huc2)), "/18)")
    q_cand <- if (nzchar(cfg$quad_csv)) cfg$quad_csv else file.path(cfg$data_dir, "wbd_huc2_quadrature_25km.csv")
    if (!file.exists(q_cand)) {
      stop("Official WBD HUC-2 quadrature grid CSV not found at: ", q_cand)
    }
    quad_df <- utils::read.csv(q_cand, stringsAsFactors = FALSE)
    quad_df$huc2 <- sprintf("%02d", suppressWarnings(as.integer(as.character(quad_df$huc2))))
    log_fn("Loaded 25 km official WBD HUC-2 quadrature grid: ", nrow(quad_df), " cells across ",
           length(unique(quad_df$huc2)), "/18 basins.")
  } else {
    # Require official USGS WBD HUC-2 polygons (zero fallback!)
    wbd_sf <- load_official_wbd_huc2(huc2_path = cfg$huc2_path, data_dir = cfg$data_dir, log_fn = log_fn)
    q_exp <- export_wbd_huc2_quadrature_and_boundaries(wbd_sf, cfg$data_dir, cfg$out_dir, grid_km = 25.0, log_fn = log_fn)
    quad_df <- q_exp$quad_df

    # Assign station-level static covariates once across unique stations
    uniq_st <- ghcn_all[!duplicated(ghcn_all$station_id), c("station_id", "lon", "lat", "elev_m", "state"), drop = FALSE]
    xy_km <- project_albers_epsg5070_km(uniq_st$lon, uniq_st$lat)
    uniq_st$x_km <- xy_km[, "x_km"]
    uniq_st$y_km <- xy_km[, "y_km"]
    uniq_st$coast_dist_km <- compute_coast_dist_km(uniq_st$lon, uniq_st$lat)
    uniq_st$huc2 <- assign_huc2_stations(uniq_st, wbd_sf = wbd_sf, log_fn = log_fn)

    stopifnot(all(uniq_st$huc2 %in% names(HUC2_NAMES)))
    log_fn("Unique CONUS stations: ", nrow(uniq_st),
           " | Official USGS WBD HUC-2 regions populated: ", length(unique(uniq_st$huc2)), "/18")

    ghcn_all <- merge(
      ghcn_all[, c("station_id", "month", "n_valid_days", "ghcn_monthly_ppt_mm")],
      uniq_st, by = "station_id", all.x = TRUE
    )

    # Sample PRISM 30-year monthly normal (1991-2020) as a covariate ONLY
    ghcn_all$prism_30yr_normal_mm <- NA_real_
    for (m_str in cfg$months) {
      mm_str <- substr(m_str, 6L, 7L)
      rows_m <- which(ghcn_all$month == m_str)
      if (length(rows_m) == 0L) next
      norms_m <- sample_prism_normal_at_stations(
        mm_str, ghcn_all$lon[rows_m], ghcn_all$lat[rows_m], cfg$data_dir, log_fn
      )
      ghcn_all$prism_30yr_normal_mm[rows_m] <- norms_m
    }

    ok_rows <- is.finite(ghcn_all$ghcn_monthly_ppt_mm) &
      is.finite(ghcn_all$prism_30yr_normal_mm) &
      ghcn_all$prism_30yr_normal_mm >= 0.0
    ghcn_all <- ghcn_all[ok_rows, , drop = FALSE]
    ghcn_all$y_anom_mm <- ghcn_all$ghcn_monthly_ppt_mm - ghcn_all$prism_30yr_normal_mm

    prep_csv <- file.path(cfg$data_dir, "ghcn_2023_station_months_prepared.csv")
    utils::write.csv(ghcn_all, prep_csv, row.names = FALSE)
    log_fn("Wrote prepared station-month dataset: ", prep_csv, " (", nrow(ghcn_all), " rows)")

    # Verify downloaded input hashes against committed manifest (if provided)
    verify_input_manifest(cfg$manifest_path, accept_drift = cfg$accept_manifest_drift, log_fn = log_fn)
  }

  if (isTRUE(cfg$prep_only)) {
    log_fn("--prep-only complete. Exiting cleanly.")
    return(invisible(NULL))
  }

  huc2_quad_by_code <- split(quad_df[, c("x_km", "y_km"), drop = FALSE], quad_df$huc2)

  has_gpgp <- requireNamespace("GpGp", quietly = TRUE)
  has_lk   <- requireNamespace("LatticeKrig", quietly = TRUE)
  if (!has_gpgp || !has_lk) {
    log_fn("Missing CRAN baseline(s): GpGp=", has_gpgp, ", LatticeKrig=", has_lk,
           ". Install them to run all 5 comparators.", level = "WARN")
  }

  all_metrics <- list()
  all_huc     <- list()
  pit_list    <- list()
  rel_list    <- list()
  jan_preds   <- list()
  jan_splits  <- list()
  all_folds   <- list()

  for (m_str in cfg$months) {
    df_m <- ghcn_all[ghcn_all$month == m_str, , drop = FALSE]
    if (cfg$subsample_n > 0L && nrow(df_m) > cfg$subsample_n) {
      set.seed(202600L + as.integer(substr(m_str, 6L, 7L)))
      keep_sub <- sort(sample.int(nrow(df_m), size = cfg$subsample_n, replace = FALSE))
      df_m <- df_m[keep_sub, , drop = FALSE]
    }
    rownames(df_m) <- NULL

    norm_info <- normalize_albers_shared_scale(cbind(df_m$x_km, df_m$y_km))
    df_m$s1 <- norm_info$coords_norm[, "s1"]
    df_m$s2 <- norm_info$coords_norm[, "s2"]
    huc2_tot_m <- table(df_m$huc2)

    log_fn("\n=== Month ", m_str, ": n=", nrow(df_m),
           " stations | S_conus=", round(norm_info$S_conus, 1), " km",
           " | Official WBD HUC-2 regions=", length(unique(df_m$huc2)), "/18",
           " | y_anom range=[", round(min(df_m$y_anom_mm), 1), ", ",
           round(max(df_m$y_anom_mm), 1), "] mm ===")

    splits <- build_month_splits(df_m, cfg, m_str)
    all_folds[[length(all_folds) + 1L]] <- splits$fold_meta

    for (split_type in c("random_holdout", "spatial_block_cv")) {
      for (sp in splits[[split_type]]) {
        tr <- df_m[sp$tr_idx, , drop = FALSE]
        te <- df_m[sp$te_idx, , drop = FALSE]
        coords_tr <- cbind(tr$s1, tr$s2)
        coords_te <- cbind(te$s1, te$s2)
        y_tr <- tr$y_anom_mm

        elev_mu <- mean(tr$elev_m); elev_sd <- max(stats::sd(tr$elev_m), 1e-6)
        norm_mu <- mean(tr$prism_30yr_normal_mm); norm_sd <- max(stats::sd(tr$prism_30yr_normal_mm), 1e-6)
        cd_tr <- log1p(tr$coast_dist_km); cd_te <- log1p(te$coast_dist_km)
        cd_mu <- mean(cd_tr); cd_sd <- max(stats::sd(cd_tr), 1e-6)

        X_tr <- cbind(
          elev_z   = (tr$elev_m - elev_mu) / elev_sd,
          normal_z = (tr$prism_30yr_normal_mm - norm_mu) / norm_sd,
          coast_z  = (cd_tr - cd_mu) / cd_sd
        )
        X_te <- cbind(
          elev_z   = (te$elev_m - elev_mu) / elev_sd,
          normal_z = (te$prism_30yr_normal_mm - norm_mu) / norm_sd,
          coast_z  = (cd_te - cd_mu) / cd_sd
        )

        buf_n <- if (!is.null(sp$buf_mask)) sum(sp$buf_mask) else 0L
        log_fn("Month ", m_str, " | ", split_type, " fold ", sp$split_id,
               " (seed=", sp$seed, ", n_train=", nrow(tr), ", n_test=", nrow(te),
               if (split_type == "spatial_block_cv") paste0(", n_buf100=", buf_n) else "", ")")

        # --- 1. SB-BPP (bspmgp) ---
        res_sbbpp <- fit_predict_sbbpp(coords_tr, y_tr, X_tr, coords_te, X_te, cfg, sp$seed + 11L)
        # --- 2. Hard-Partition Gaussian NNGP ---
        res_hard <- fit_predict_hard_gaussian_nngp(coords_tr, y_tr, X_tr, coords_te, X_te,
                                                   res_sbbpp$tree, cfg, sp$seed + 22L)
        # --- 3. Cell-Wise Yeo-Johnson NNGP ---
        res_yj <- fit_predict_cellwise_yj_nngp(coords_tr, y_tr, X_tr, coords_te, X_te,
                                               res_sbbpp$tree, cfg, sp$seed + 33L)

        method_results <- list(
          list(name = "SB-BPP (bspmgp)", res = res_sbbpp),
          list(name = "Hard-Partition Gaussian NNGP", res = res_hard),
          list(name = "Cell-Wise Yeo-Johnson NNGP", res = res_yj)
        )
        if (has_gpgp) {
          res_gp <- fit_predict_gpgp(coords_tr, y_tr, X_tr, coords_te, X_te, cfg, sp$seed + 44L, log_fn)
          method_results[[length(method_results) + 1L]] <- list(name = "GpGp (CRAN Vecchia GP)", res = res_gp)
        }
        if (has_lk) {
          res_lk <- fit_predict_latticekrig(coords_tr, y_tr, X_tr, coords_te, X_te, cfg, sp$seed + 55L, log_fn)
          method_results[[length(method_results) + 1L]] <- list(name = "LatticeKrig (CRAN Multiresolution GP)", res = res_lk)
        }

        for (mr in method_results) {
          ev <- evaluate_split_predictions(
            te, mr$res, m_str, split_type, sp$split_id, sp$seed,
            mr$name, nrow(tr),
            huc2_quad_by_code = huc2_quad_by_code,
            huc2_total_counts = huc2_tot_m,
            fold_x_range = sp$fold_x_range,
            compute_huc = TRUE,
            collect_pit_rel = TRUE
          )
          all_metrics[[length(all_metrics) + 1L]] <- ev$metrics
          if (!is.null(ev$huc)) all_huc[[length(all_huc) + 1L]] <- ev$huc
          pit_list[[length(pit_list) + 1L]] <- data.frame(
            split_type = split_type, method = ev$metrics$method, pit = ev$pit,
            stringsAsFactors = FALSE
          )
          for (tk in names(ev$rel)) {
            tau_val <- as.numeric(sub("^tau", "", tk)) / 100.0
            rel_list[[length(rel_list) + 1L]] <- data.frame(
              split_type = split_type, method = ev$metrics$method, tau = tau_val,
              p_pred = ev$rel[[tk]]$p, ind = ev$rel[[tk]]$ind,
              stringsAsFactors = FALSE
            )
          }
          log_fn(sprintf("  %-37s | RMSE=%.2f CRPS=%.2f Cov95=%.3f W95=%.1f Wink=%.1f B99=%.4f Time=%.1fs",
                         ev$metrics$method, ev$metrics$pt_rmse, ev$metrics$crps,
                         ev$metrics$y_cov95, ev$metrics$y_width95,
                         ev$metrics$y_winkler95, ev$metrics$brier99, ev$metrics$runtime_sec))

          if (m_str == "2023-01" && sp$split_id == 1L && split_type == "random_holdout") {
            jan_preds[[length(jan_preds) + 1L]] <- ev$predictions
          }

          # Also score interior >= 100 km buffered extrapolation subset on contiguous block CV
          if (split_type == "spatial_block_cv" && !is.null(sp$buf_mask) && sum(sp$buf_mask) >= 20L) {
            bi <- which(sp$buf_mask)
            res_buf <- list(
              f_draws = mr$res$f_draws[, bi, drop = FALSE],
              y_draws = mr$res$y_draws[, bi, drop = FALSE],
              fit_sec = mr$res$fit_sec,
              pred_sec = mr$res$pred_sec
            )
            ev_buf <- evaluate_split_predictions(
              te[bi, , drop = FALSE], res_buf, m_str, "spatial_block_cv_buf100",
              sp$split_id, sp$seed, mr$name, nrow(tr),
              compute_huc = FALSE, collect_pit_rel = FALSE
            )
            all_metrics[[length(all_metrics) + 1L]] <- ev_buf$metrics
          }
        }

        if (m_str == "2023-01" && sp$split_id == 1L) {
          sp_tbl <- extract_jan2023_splits_table(res_sbbpp$tree, norm_info, split_type, sp$split_id)
          if (!is.null(sp_tbl)) jan_splits[[length(jan_splits) + 1L]] <- sp_tbl
        }
      }
    }
  }

  if (isTRUE(cfg$save_rds)) {
    saveRDS(list(
      all_metrics = all_metrics,
      all_huc     = all_huc,
      pit_list    = pit_list,
      rel_list    = rel_list,
      jan_preds   = jan_preds,
      jan_splits  = jan_splits,
      all_folds   = all_folds
    ), file.path(cfg$out_dir, "ghcn_raw_part.rds"))
    log_fn("Saved raw part RDS to ", file.path(cfg$out_dir, "ghcn_raw_part.rds"))
  }

  # Write all required output CSVs via unified sorted writer
  write_ghcn_outputs(cfg$out_dir, all_metrics, all_huc, pit_list, rel_list,
                     all_folds, jan_preds, jan_splits, log_fn = log_fn)
}

if (sys.nframe() == 0L) {
  main()
}
