# Spatial-Block Bagged Predictive Posteriors for Non-Gaussian Environmental Fields

<p>
  <a href="https://arxiv.org/abs/2612.11689"><img alt="arXiv 2612.11689" src="https://img.shields.io/badge/arXiv-2612.11689-b31b1b.svg"></a>
  <a href="https://doi.org/10.5281/zenodo.24948044"><img alt="DOI 10.5281/zenodo.24948044" src="https://zenodo.org/badge/DOI/10.5281/zenodo.24948044.svg"></a>
  <a href="LICENSE"><img alt="Licence: MIT" src="https://img.shields.io/badge/licence-MIT-blue.svg"></a>
</p>

Paper, code and results for

> Mesquita, M. d. S. (2026). *Spatial-Block Bagged Predictive Posteriors for Non-Gaussian
> Environmental Fields.* arXiv preprint arXiv:2612.11689 [stat.ME].
> https://doi.org/10.48550/arXiv.2612.11689

The method is called **SB-BPP**. Its R package is called **`bspmgp`**, from the method's
earlier working name (Bagged Spatial-Partition Martingale Posteriors). The package is
maintained at [M2LabOrg/bspmgp](https://github.com/M2LabOrg/bspmgp); this repository holds a
snapshot of version 0.4.0, the version used in the paper.

## Contents

| Path | What it holds |
|---|---|
| `paper/` | LaTeX sources of the main paper and the Supplementary Material, references, figures |
| `bspmgp/` | Snapshot of the base-R package `bspmgp` v0.4.0 (imports `stats` only) |
| `sim_cpp/sbbpp_engine.cpp` | OpenMP C++17 simulation engine for the simulation study |
| `analysis/ghcn_prism/` | Section 5 real-data pipeline (NOAA GHCN-Daily, PRISM normals, USGS WBD) and CRAN baselines |
| `figures/` | Scripts that draw the figures from the result files |
| `results/` | Result files behind every table and figure (`sim_*.csv`, `ghcn_*.csv`), run logs and input manifests |
| `scripts/verify_integrity_gate.py` | Checks of references, text residue and result files |

## Quick example

```r
install.packages("bspmgp", repos = NULL, type = "source")   # from this folder
library(bspmgp)
set.seed(42); n <- 240L; coords <- cbind(runif(n), runif(n))
y <- ifelse(coords[, 1] <= 0.5, 1.5, -1.2) + rnorm(n, sd = 0.4)
fit <- fit_bsp_mgp(coords, y, B = 20L, n_knots_1d = 2L, n_blocks_1d = 4L, min_leaf = 60L, max_depth = 2L, m_nn = 8L)
predict_bsp_mgp(fit, cbind(c(0.25, 0.75), c(0.5, 0.5)), m_te = 4L)$mean
```

## Reproducing the paper

**Package checks and R-to-C++ parity**

```bash
g++ -O3 -fopenmp -std=c++17 -Wall -Wextra sim_cpp/sbbpp_engine.cpp -o sbbpp_engine
./sbbpp_engine --dump-parity bspmgp/inst/extdata
R CMD build bspmgp && R CMD check --no-manual bspmgp_*.tar.gz
```

**Simulation study** (writes `results/sim_*.csv`)

```bash
./sbbpp_engine --only all        # or: goal1, goal2, goal3, tmgp, conus, scaling
python3 figures/generate_sim_figures.py
```

**Section 5 real-data benchmark** (writes `results/ghcn_*.csv`)

```bash
Rscript analysis/ghcn_prism/run_ghcn_station_analysis.R --smoke-test   # quick check
Rscript analysis/ghcn_prism/run_ghcn_station_analysis.R                # full run
python3 figures/generate_sec5_figures.py
```

See `analysis/ghcn_prism/README.md` for the data sources and the Colab notebook.

**Paper**

```bash
cd paper && make all
```

The committed result files were produced with the seeds fixed in the code. Results reproduce
across machines to about 0.00002.

The run logs in `results/` (`sim_run.log`, `ghcn_run.log`) are kept as written at run time.
Their headers carry internal run labels ("Round-2", "Round 3") from before the result files
were given their present names; the runs are the ones reported in the paper.

## Data

The Section 5 inputs are public data, downloaded by the scripts and not stored here.
`results/ghcn_data_manifest.txt` lists them with SHA-256 checksums.

- NOAA GHCN-Daily station observations: NOAA National Centers for Environmental Information.
- PRISM 30-year precipitation normals (1991 to 2020, 4 km): PRISM Group, Oregon State
  University, https://prism.oregonstate.edu, accessed 5 Dec 2026.
- Watershed Boundary Dataset (HUC-2): U.S. Geological Survey, The National Map.

Some result files hold values derived from these inputs: `results/ghcn_jan2023_predictions.csv`
gives, for each station, its coordinates and elevation (GHCN-Daily metadata), the PRISM normal
sampled at the station and the observed anomaly. The providers' terms and the credits above
apply to those values.

## Citation

See `CITATION.cff`. Please cite the paper ([arXiv:2612.11689](https://arxiv.org/abs/2612.11689)); the R package has its own record in
[M2LabOrg/bspmgp](https://github.com/M2LabOrg/bspmgp) ([doi:10.5281/zenodo.24948044](https://doi.org/10.5281/zenodo.24948044)).

## Licence

The code (R, C++, Python, workflow and build files) is under the MIT licence. See `LICENSE`.

The paper's text and figures (`paper/`, `figures/*.png`, `figures/*.svg`, `figures/*.pdf`) are
not under MIT. Please cite the paper, and contact the author (michel@m2lab.org) before reusing
its text or figures.
