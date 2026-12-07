# Section 5 Real-Data & CRAN Baseline Pipeline (`analysis/ghcn_prism/`)

Reproducibility pipeline for **Section 5** and the **CRAN baseline comparisons** of *Spatial-Block Bagged Predictive Posteriors for Non-Gaussian Environmental Fields* (`M2LabOrg/bsp-mgp-paper`).

All real-data and CRAN baseline scripts in this directory contain **zero provisional or fabricated numbers**: every reported metric, MCSE, HUC-2 basin summary, PIT/reliability bin, block-fold table, and run log is produced directly when executed in Google Colab or a standard R environment.

---

## 1. Experimental Protocol & Provenance

- **Validation Data Target:** Official **NOAA GHCN-Daily** station precipitation observations for 2023 (`2023.csv.gz` + `ghcnd-stations.txt`), aggregated to monthly precipitation totals (mm) requiring $\ge 28$ valid daily `PRCP` records with blank `QFLAG` per station-month inside CONUS ($\text{lat} \in [24.5, 49.5]$, $\text{lon} \in [-125.0, -66.5]$).
- **Covariates & Target Anomaly:**
  - Station elevation (m, from GHCN station inventory)
  - **PRISM 30-year monthly precipitation normals (1991–2020)** (mm, 4 km rasters bilinearly sampled at each station's $(\text{lon}, \text{lat})$ (used **strictly as a covariate/baseline normal**, never as validation truth))
  - Log Haversine distance to the CONUS coastline (km)
  - Target response: $y(s) = \text{ghcn\_monthly\_ppt\_mm}(s) - \text{prism\_30yr\_normal\_mm}(s)$
- **Pre-Specified 6-Month 2023 Schedule:**
  - Fixed bi-monthly schedule: `2023-01`, `2023-03`, `2023-05`, `2023-07`, `2023-09`, `2023-11`.
  - **January 2023** captures an extreme California Atmospheric River event; **March, May, July, September, and November 2023** provide fixed bi-monthly seasonal contrast across CONUS without post-hoc selection.
  - Protocol specification: contiguous easting-band spatial-block CV (plus the $\ge 100\,\text{km}$ interior buffered subset), hard-required official USGS WBD HUC-2 polygons, clipped Thiessen quadrature, $B = 199$ joint draws with Weibull type-6 quantiles, and optional SHA-256 manifest verification via `--manifest-path`.
- **Isotropic Coordinate System (EPSG:5070):**
  - Exact analytical Snyder Albers Equal-Area Conic projection (`lat_1 = 29.5`, `lat_2 = 45.5`, `lon_0 = -96.0`, `lat_0 = 23.0`, GRS80 ellipsoid in km), normalized by a **single shared max-extent scale** $S_{\text{conus}} = \max(\Delta x_{\text{km}}, \Delta y_{\text{km}})$ into $[0, 1]^2$ to preserve 1:1 isotropic km geometry.
- **Validation Splits, Interior Buffer, & MCSEs:**
  - **5 random station holdout splits** per month (`80% train / 20% test`, seeds `202601..202605`).
  - **5 contiguous spatial-block CV folds** per month constructed as **5 contiguous monthly Albers easting ($x_{\text{km}}$) quintile bands** across CONUS (from West Coast Fold 1 to East Coast Fold 5, recomputed monthly from that month's active station locations; zero checkerboard mixing).
  - **Buffered interior extrapolation subset (`spatial_block_cv_buf100`):** held-out stations in each block fold whose exact Euclidean Albers distance to the nearest training station is $\ge 100\,\text{km}$ (`--buf-km=100`).
  - Exact replicate-level **MCSEs** reported per month and pooled across all 6 months.
- **All 18 CONUS USGS WBD HUC-2 Hydrologic Basins & Clipped Thiessen Quadrature:**
  - **Hard-required official USGS WBD HUC-2 polygons:** `load_official_wbd_huc2()` requires official USGS Watershed Boundary Dataset (WBD) polygons for all 18 CONUS HUC-2 basins (`01`–`18`) via `sf` (`wbd_huc2_conus.geojson`, fetched from the USGS National Map WBD REST endpoint with `maxAllowableOffset=0.01`, ~1 km generalized, `geometryPrecision=4`, falling back to official USGS S3 staged `WBD_{h}_HU2_Shape.zip` WBDHU2 shapefiles merged via `sf` into `wbd_huc2_conus.geojson`). The R script **hard-stops** if official WBD polygons are missing or incomplete.
  - Every station is assigned to its HUC-2 basin via `sf::st_within` (with coastal-edge `sf::st_nearest_feature` snap for boundary stations).
  - **25 km Albers Thiessen equal-area quadrature:** `export_wbd_huc2_quadrature_and_boundaries()` builds a 25 km Albers equal-area grid inside each official HUC-2 polygon (`wbd_huc2_quadrature_25km.csv`). Under **spatial-block CV**, quadrature cells are **clipped to the held-out easting band** so boundary stations cannot absorb weight outside the held-out fold, and basins with $\ge 10$ total monthly stations are scored only when substantially inside the fold (**inclusion rule:** $\ge 5$ held-out stations **and** $\ge 15\%$ of the month's stations in that basin).
  - **Joint predictive draws ($B = 199$):** all five comparators generate $B = 199$ joint predictive draws (`--B=199`; smoke test uses `B = 39`) evaluated with Weibull type-6 rank-adjusted quantiles.
- **SHA-256 Input Manifest Verification:**
  - Passing `--manifest-path=results/ghcn_data_manifest.txt` verifies downloaded NOAA GHCN-Daily, PRISM 30-year normals, and USGS WBD inputs against the committed SHA-256 manifest before model fitting (failing on mismatch unless `--accept-manifest-drift` is explicitly supplied).

---

## 2. Five Comparators (All Using Joint Predictive Draws, $B = 199$)

1. **`SB-BPP (bspmgp)`**: `bspmgp::fit_bsp_mgp(..., T_mgp = 0L, n_blocks_1d = 6L, h_halo = 0.06, ...)` with sequential Vecchia joint draws, $v_0$ variance scaling, and Gaussian-copula empirical LOO innovations.
2. **`Hard-Partition Gaussian NNGP`**: Same Stage 1 GEB partition with $h_{\text{eff}} = 0$, $T_{\text{mgp}} = 0$, no bagging, and hybrid sequential Vecchia joint Gaussian draws.
3. **`Cell-Wise Yeo-Johnson NNGP`**: Same Stage 1 GEB hard partition, cell-wise profile-MLE Yeo–Johnson transform, hybrid sequential Vecchia joint draws back-transformed to observation space, and 9-point Gauss–Hermite quadrature for latent $f$ moments.
4. **`GpGp (CRAN Vecchia GP)`**: `GpGp::fit_model(..., covfun_name = "matern_isotropic", m_seq = c(10, 30))` + `GpGp::cond_sim(..., m = 30, nsims = B)`.
5. **`LatticeKrig (CRAN Multiresolution GP)`**: `LatticeKrig::LatticeKrig(..., nlevel = 3, NC = 16, a.wght = 4.5)` + `LatticeKrig::LKrig.sim.conditional(..., M = B, seed = lk_sim_seed)` using a split-specific simulation seed followed by an RNG reset, adding i.i.d. observation noise with estimated nugget SD **`fit$tau.MLE`**.

---

## 3. Companion CRAN Synthetic CONUS Benchmark (`run_cran_synth_baselines.R`)

- Benchmarks CRAN `GpGp` and `LatticeKrig` (`fit$tau.MLE` + per-replicate `LKrig.sim.conditional` seed) on the **exact same** synthetic CONUS $n_{\text{train}} = 10{,}000$, $n_{\text{test}} = 2{,}000$ replicate datasets generated by `sim_cpp/sbbpp_engine.cpp` (`--export-conus-dir`, `matern32_seq_draw m = 24`, seeds `20261299 + mode * 5000 + (rep - 1)`) when `--dataset-dir` is supplied, using $B = 199$ joint draws and Weibull type-6 quantiles.

---

## 4. Step-by-Step Instructions for Google Colab & Local Execution

1. Open [`GHCN_PRISM_Colab.ipynb`](GHCN_PRISM_Colab.ipynb) in Google Colab (standard **Python 3 CPU runtime**, 2+ vCPUs; High-RAM optional but helpful for `LatticeKrig` / `GpGp`).
2. Run **Cell 1** to clone `M2LabOrg/bsp-mgp-paper` and install R + geospatial system libraries + `testthat`, `GpGp`, `LatticeKrig`, `sf`, `maps`, `data.table`, and `ggplot2` (~3–5 min).
3. Run **Cell 2** to execute `R CMD build`, `R CMD check --no-manual bspmgp`, `R CMD INSTALL`, and `testthat` unit/parity tests (~1 min).
4. Run **Cell 3** to download NOAA GHCN-Daily 2023, station metadata, PRISM 30-year normals (Jan/Mar/May/Jul/Sep/Nov), and official USGS WBD HUC-2 polygons (National Map WBD REST `maxAllowableOffset=0.01`, `geometryPrecision=4` with USGS S3 `WBD_{h}_HU2_Shape.zip` fallback merged via `sf` into `data/ghcn_prism/wbd_huc2/wbd_huc2_conus.geojson`), run `--prep-only` with `--huc2-path` and `--manifest-path=results/ghcn_data_manifest.txt`, and log SHA-256 checksums (~2–3 min).
5. Run **Cell 4** (`--smoke-test`: Jan 2023, 1 random + 1 contiguous block split, `B = 39`, `n = 800`) to confirm end-to-end pipeline health before committing to the full run (~1–2 min).
6. Run **Cell 5** for the full **6-month × 10-split** real-data benchmark (plus `spatial_block_cv_buf100`) across all 5 comparators with `--huc2-path` and `--manifest-path` (~7.2 hours serial wall-clock on 2 CPU cores, or ~1.0–1.4 hours per month if run in parallel across months; see `results/ghcn_run.log`).
7. Run **Cell 6** to export the exact C++17 synthetic CONUS datasets (`--export-conus-dir`) and execute `run_cran_synth_baselines.R --dataset-dir=... --reps=20 --n=10000 --n-test=2000 --B=199` (~5.0 hours serial wall-clock on 2 CPU cores across both modes, or ~25–35 min per 4-replicate chunk if parallelized; see `results/sim_conus_cran.log`).
8. Run **Cell 7** to generate diagnostic preview plots and package `results/ghcn_artifacts_bundle.zip` for committing back to `results/`.

### Command-Line Usage (Local R / Workstation)

```bash
# 1. Smoke test (B = 39, n = 800, 1 random + 1 contiguous block split)
Rscript analysis/ghcn_prism/run_ghcn_station_analysis.R --smoke-test \
  --huc2-path=data/ghcn_prism/wbd_huc2/wbd_huc2_conus.geojson

# 2. Full 6-month x 10-split station analysis (B = 199 + manifest verification)
Rscript analysis/ghcn_prism/run_ghcn_station_analysis.R \
  --huc2-path=data/ghcn_prism/wbd_huc2/wbd_huc2_conus.geojson \
  --manifest-path=results/ghcn_data_manifest.txt

# 3. Export exact C++17 CONUS datasets & run CRAN GpGp + LatticeKrig benchmark (R = 20, B = 199)
g++ -O3 -std=c++17 -fopenmp sim_cpp/sbbpp_engine.cpp -o /tmp/sbbpp_engine
/tmp/sbbpp_engine --export-conus-dir data/conus_cpp_export --reps-test 20
Rscript analysis/ghcn_prism/run_cran_synth_baselines.R \
  --dataset-dir=data/conus_cpp_export --reps=20 --n=10000 --n-test=2000 --B=199
```

---

## 5. Output Artifacts (`results/`)

| File | Contents |
| :--- | :--- |
| `results/ghcn_metrics_by_split.csv` | Per-(month, split_type, split_id, seed, method) metrics across `random_holdout`, `spatial_block_cv`, and `spatial_block_cv_buf100`: `pt_rmse`, `crps`, `y_cov95`, `y_width95`, `y_winkler95`, `miss_lo25`, `miss_hi25`, `tail_asym`, `exc95/98/99_{pred,emp}`, `brier95/98/99`, `pinb95/98/99`, `runtime_sec`. |
| `results/ghcn_metrics_summary.csv` | Mean + exact replicate-level MCSE per `(split_type, method)`, both per-month and pooled across all 6 months (`random_holdout`, `spatial_block_cv`, `spatial_block_cv_buf100`). |
| `results/ghcn_huc2_areal.csv` | All 18 CONUS HUC-2 basins (`01`–`18`, official WBD polygons + 25 km Thiessen quadrature, clipped to held-out band under block CV): `ar_cov95`, `ar_cov95_mcse`, `ar_width95`, `ar_rmse`, `ar_wcal`, `ar_winkler95`, `mean_n_stations`, plus unweighted companion columns. |
| `results/ghcn_pit_reliability.csv` | 10-bin PIT decile counts + upper-tail reliability curves ($\tau \in \{0.90, 0.95, 0.98, 0.99\}$) with binomial 95% bands. |
| `results/ghcn_block_folds.csv` | Per-month contiguous Albers easting-quintile fold boundaries (`x_min_km`, `x_max_km`, `lon_min`, `lon_max`), train/test counts, `n_test_buf100`, and median/max distance to nearest training station. |
| `results/wbd_huc2_conus_boundaries.csv` | Simplified official USGS WBD HUC-2 CONUS polygon boundary rings (~5 km Albers tolerance) for Supplement Figure S1. |
| `results/ghcn_jan2023_predictions.csv` | Jan 2023 held-out station coordinates (`lon, lat, x_km, y_km, huc2`), observations, predictions, intervals, CRPS, and `in_ca_zoom` flag. |
| `results/ghcn_jan2023_splits.csv` | Discovered Stage 1 splits in normalized, km, and approximate geographic coordinates (`gain`, `s_cliff`, `p_cliff_bch`, `h_eff`). |
| `results/ghcn_run.log` & `results/ghcn_session_info.txt` | Full `sessionInfo()`, CPU/RAM metadata, exact package versions, hyperparameters, seeds, URLs, and timestamps. |
| `results/ghcn_data_manifest.txt` | Committed SHA-256 checksums and file sizes for NOAA GHCN-Daily, PRISM 30-year normals, USGS WBD polygons, and 25 km quadrature inputs. |
| `results/sim_conus_cran.csv` & `results/sim_conus_cran.log` | CRAN `GpGp` & `LatticeKrig` metrics, MCSEs, `W/cal`, Winkler95, `tau.MLE`/`lambda.MLE`, versions, and settings on the exact C++17 exported synthetic CONUS $n = 10{,}000$ datasets ($R = 20$, $B = 199$). |
