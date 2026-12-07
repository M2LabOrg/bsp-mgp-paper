#' Compactly Supported Wendland C2 Radial Basis Function
#'
#' Evaluates \eqn{\psi_2(r) = (1 - r)_+^4 (4r + 1)} for scaled distances \eqn{r \ge 0}.
#'
#' @param r Numeric vector or matrix of non-negative scaled distances.
#' @return Numeric vector or matrix of Wendland C2 evaluations.
#' @export
wendland_c2 <- function(r) {
  pos <- pmax(1.0 - r, 0.0)
  (pos^4) * (4.0 * r + 1.0)
}

#' Build Local Wendland C2 Spatial Basis Design Matrix
#'
#' Constructs a local design matrix consisting of an intercept, standardized
#' linear coordinates, a \code{n_knots_1d x n_knots_1d} compactly supported
#' Wendland C2 radial basis, and optional covariates.
#'
#' @param coords Numeric \eqn{n \times 2} coordinate matrix.
#' @param bbox Numeric vector \code{c(x_min, x_max, y_min, y_max)} for the cell.
#' @param n_knots_1d Number of Wendland knots per spatial axis (default \code{3L}).
#' @param radius_scale Support radius multiplier relative to knot spacing.
#' @param X_cov Optional numeric matrix of additional covariates.
#' @return Numeric design matrix \eqn{\Phi}.
#' @export
build_wendland_design <- function(coords, bbox, n_knots_1d = 3L,
                                  radius_scale = 1.6, X_cov = NULL) {
  if (is.null(dim(coords))) {
    coords <- matrix(coords, ncol = 2L)
  } else {
    coords <- as.matrix(coords)
  }
  n <- nrow(coords)
  dx <- max(bbox[2L] - bbox[1L], 1e-8)
  dy <- max(bbox[4L] - bbox[3L], 1e-8)

  u1 <- (coords[, 1L] - bbox[1L]) / dx
  u2 <- (coords[, 2L] - bbox[3L]) / dy

  knot_grid <- if (n_knots_1d == 1L) 0.5 else seq(0.15, 0.85, length.out = n_knots_1d)
  spacing <- if (n_knots_1d > 1L) (knot_grid[2L] - knot_grid[1L]) else 0.7
  rad <- radius_scale * spacing

  n_knots <- n_knots_1d * n_knots_1d
  B_mat <- matrix(0.0, nrow = n, ncol = n_knots)
  col_idx <- 0L
  for (kx in knot_grid) {
    for (ky in knot_grid) {
      col_idx <- col_idx + 1L
      dist_k <- sqrt((u1 - kx)^2 + (u2 - ky)^2) / rad
      B_mat[, col_idx] <- wendland_c2(dist_k)
    }
  }

  Phi <- cbind(1.0, u1 - 0.5, u2 - 0.5, B_mat)
  if (!is.null(X_cov)) {
    Phi <- cbind(Phi, as.matrix(X_cov))
  }
  Phi
}

#' Assign Spatial Sub-Blocks Within a Partition Cell
#'
#' Divides a cell bounding box into an \code{n_blocks_1d x n_blocks_1d} spatial
#' block grid for Spatial Block Bagging.
#'
#' @param coords Numeric \eqn{n \times 2} matrix of coordinates inside the cell.
#' @param bbox Cell bounding box \code{c(x_min, x_max, y_min, y_max)}.
#' @param n_blocks_1d Number of spatial sub-blocks along each axis (default \code{6L}).
#' @return Integer vector of block indices in \code{1:(n_blocks_1d^2)}.
#' @export
make_spatial_blocks <- function(coords, bbox, n_blocks_1d = 6L) {
  dx <- max(bbox[2L] - bbox[1L], 1e-8)
  dy <- max(bbox[4L] - bbox[3L], 1e-8)
  u1 <- pmin(pmax((coords[, 1L] - bbox[1L]) / dx, 0.0), 1.0 - 1e-12)
  u2 <- pmin(pmax((coords[, 2L] - bbox[3L]) / dy, 0.0), 1.0 - 1e-12)
  bx <- as.integer(floor(u1 * n_blocks_1d))
  by <- as.integer(floor(u2 * n_blocks_1d))
  bx * n_blocks_1d + by + 1L
}

#' Fit Local Spatial-Block Bagged Two-Scale Predictive Posterior Within One Cell
#'
#' Implements order-invariant penalized least squares estimation for the coarse
#' Wendland C2 + covariates basis (ridge penalties \code{1e-6} on intercept,
#' \code{lambda = 1e-2} on spatial linear and Wendland columns, and \code{1e-4}
#' on covariates), finite-block degrees-of-freedom scaling \code{df_scale} via
#' \code{p_eff = tr(P0 \%*\% XtX)}, optional forward Sherman-Morrison RLS
#' ablation (\code{T_mgp = 0L} default), and (when \code{use_nngp = TRUE}) a
#' local Matern-3/2 Vecchia/NNGP residual layer with block-bagged variance
#' scales and non-Gaussian standardized empirical LOO predictive innovations.
#'
#' @param coords Numeric \eqn{n_r \times 2} coordinates in the cell.
#' @param y Numeric response vector of length \eqn{n_r}.
#' @param bbox Numeric cell bounding box \code{c(x_min, x_max, y_min, y_max)}.
#' @param X_cov Optional covariate matrix.
#' @param B Number of posterior draws.
#' @param T_mgp Optional number of forward Sherman-Morrison RLS predictive
#'   completion steps for ablation (default \code{0L}).
#' @param n_knots_1d Wendland knots per axis.
#' @param lambda Ridge penalty for spatial linear and Wendland coefficients
#'   (intercept uses \code{1e-6}; covariates use \code{1e-4}).
#' @param bagging One of \code{"spatial_block"}, \code{"iid"}, or \code{"none"}.
#' @param n_blocks_1d Number of spatial blocks per axis when
#'   \code{bagging = "spatial_block"} (default \code{6L}).
#' @param use_nngp Logical; if \code{TRUE} (default), fits the local Vecchia/NNGP
#'   Matern-3/2 residual layer on coarse residuals.
#' @param m_nn Integer number of nearest neighbors for NNGP kriging and LOO
#'   innovation extraction.
#' @return Fitted cell object containing coarse basis draws \code{beta_draws},
#'   effective DOF \code{p_eff}, \code{df_scale}, training \code{Phi},
#'   coarse residuals \code{coarse_res}, and (if \code{use_nngp = TRUE})
#'   Vecchia hyperparameters \code{vp}, block-bagged \code{sigma2_draws},
#'   standardized LOO innovations \code{u_loo}, and block-normalized LOO weights.
#' @export
fit_rls_mgp_cell <- function(coords, y, bbox, X_cov = NULL,
                             B = 120L, T_mgp = 0L, n_knots_1d = 3L,
                             lambda = 1e-2,
                             bagging = c("spatial_block", "iid", "none"),
                             n_blocks_1d = 6L,
                             use_nngp = TRUE, m_nn = 16L) {
  bagging <- match.arg(bagging)
  coords <- as.matrix(coords)
  y <- as.numeric(y)
  T_mgp <- as.integer(T_mgp)
  Phi <- build_wendland_design(coords, bbox, n_knots_1d = n_knots_1d, X_cov = X_cov)
  n <- nrow(Phi)
  p <- ncol(Phi)
  d_cov <- if (is.null(X_cov)) 0L else ncol(as.matrix(X_cov))
  cov_start <- p - d_cov + 1L
  m_nn <- as.integer(m_nn)

  # Exact penalty alignment: 1e-6 intercept, lambda (1e-2) spatial, 1e-4 covariates
  pen_vec <- rep(lambda, p)
  pen_vec[1L] <- 1e-6
  if (d_cov > 0L && cov_start <= p) {
    pen_vec[cov_start:p] <- 1e-4
  }
  D_pen <- diag(pen_vec, nrow = p, ncol = p)

  # 1. Order-invariant penalized least squares point estimate + coarse LOO residuals
  XtX <- crossprod(Phi)
  A0 <- XtX + D_pen
  P0 <- solve(A0)
  beta_hat <- as.numeric(P0 %*% crossprod(Phi, y))
  fitted <- as.numeric(Phi %*% beta_hat)
  coarse_res <- y - fitted

  p_eff <- sum(P0 * XtX)

  h_diag <- rowSums((Phi %*% P0) * Phi)
  h_safe <- pmin(h_diag, 0.95)
  e_loo <- coarse_res / (1.0 - h_safe)
  e_loo <- e_loo - mean(e_loo)

  # 2. Local Vecchia / NNGP residual kriging layer + full m-NN LOO innovations
  vp <- NULL
  sigma2_loo <- 1.0
  loo_idx <- integer(0L)
  q_loo <- numeric(0L)
  u_loo <- numeric(0L)
  u_sorted <- numeric(0L)
  u_ord <- integer(0L)

  if (isTRUE(use_nngp)) {
    vp <- estimate_vecchia_params(
      coords, coarse_res, bbox,
      m_est = min(12L, m_nn), n_est_max = 400L
    )

    n_loo <- min(n, 1200L)
    if (n <= 1200L) {
      loo_idx <- seq_len(n)
    } else {
      loo_idx <- as.integer(floor((seq(0L, n_loo - 1L) * n) / n_loo)) + 1L
    }

    e_nngp <- numeric(n_loo)
    d_obs_v <- numeric(n_loo)
    for (k in seq_len(n_loo)) {
      i <- loo_idx[k]
      nbrs <- find_knn_2d(coords, coords[i, ], m_nn, exclude_idx = i)
      kp <- nngp_krige_point(coords[i, ], nbrs, coords, coarse_res, vp$ell, vp$eta)
      e_nngp[k] <- coarse_res[i] - kp$mean_res
      d_obs_v[k] <- kp$d_obs
    }
    q_loo <- (e_nngp * e_nngp) / d_obs_v
    sigma2_loo <- max(mean(q_loo), 1e-8)
    u_loo <- e_nngp / sqrt(sigma2_loo * d_obs_v)

    u_ord <- order(u_loo)
    u_sorted <- u_loo[u_ord]
  }

  raw_blocks <- if (bagging == "spatial_block") {
    make_spatial_blocks(coords, bbox, n_blocks_1d = n_blocks_1d)
  } else {
    seq_len(n)
  }
  # Compress to active non-empty block IDs 1..M_act
  act_u <- sort(unique(raw_blocks))
  blk_id <- match(raw_blocks, act_u)
  M_act <- length(act_u)

  df_scale <- if (bagging == "none") {
    1.0
  } else {
    sqrt(M_act / max(as.numeric(M_act) - p_eff, 0.25 * M_act))
  }

  loo_blk <- if (isTRUE(use_nngp)) blk_id[loo_idx] else integer(0L)

  beta_draws <- matrix(0.0, nrow = B, ncol = p)
  sigma2_draws <- if (isTRUE(use_nngp)) numeric(B) else numeric(0L)
  loo_weights <- if (isTRUE(use_nngp)) vector("list", B) else list()
  emp_u_cdfs <- if (isTRUE(use_nngp)) vector("list", B) else list()

  # 3. Spatial-Block Bagged Ridge (+ optional T_mgp > 0 RLS ablation) & Block-Bagged LOO
  for (b in seq_len(B)) {
    if (bagging == "spatial_block") {
      w_blk <- stats::rexp(M_act, rate = 1.0)
      w_raw <- w_blk[blk_id]
      w <- w_raw * (n / sum(w_raw))
    } else if (bagging == "iid") {
      w_raw <- stats::rexp(n, rate = 1.0)
      w <- w_raw * (n / sum(w_raw))
    } else {
      w_blk <- rep(1.0, M_act)
      w_raw <- rep(1.0, n)
      w <- w_raw
    }

    # Weighted order-invariant ridge fit
    Phi_w <- Phi * w
    Ab <- crossprod(Phi_w, Phi) + D_pen
    Pb <- solve(Ab)
    beta_tilde <- as.numeric(Pb %*% crossprod(Phi_w, y))

    if (T_mgp > 0L) {
      # Optional Sherman-Morrison RLS ablation starting from beta_tilde
      prob_w <- w / sum(w)
      e_loo_b <- e_loo - sum(prob_w * e_loo)
      idx_loc <- sample.int(n, size = T_mgp, replace = TRUE, prob = prob_w)
      idx_err <- sample.int(n, size = T_mgp, replace = TRUE, prob = prob_w)
      for (t in seq_len(T_mgp)) {
        phi_t <- Phi[idx_loc[t], ]
        e_t <- e_loo_b[idx_err[t]]
        P_phi <- as.numeric(Pb %*% phi_t)
        denom <- 1.0 + sum(phi_t * P_phi)
        k_t <- P_phi / denom
        beta_tilde <- beta_tilde + k_t * e_t
        Pb <- Pb - tcrossprod(k_t, P_phi)
      }
    }

    beta_draws[b, ] <- beta_hat + df_scale * (beta_tilde - beta_hat)

    if (isTRUE(use_nngp)) {
      w_loo <- if (bagging == "spatial_block") {
        w_blk[loo_blk]
      } else if (bagging == "iid") {
        w[loo_idx]
      } else {
        rep(1.0, length(loo_idx))
      }
      w_loo <- pmax(w_loo, 0.0)
      den_s2 <- sum(w_loo)
      inv_den <- 1.0 / max(den_s2, 1e-12)
      sigma2_draws[b] <- max(sum(w_loo * q_loo) * inv_den, 1e-8)
      loo_weights[[b]] <- w_loo * inv_den
      wk_ord <- w_loo[u_ord]
      emp_u_cdfs[[b]] <- cumsum(wk_ord) * inv_den
    }
  }

  list(
    bbox = bbox,
    n = n,
    p = p,
    d_cov = d_cov,
    n_knots_1d = n_knots_1d,
    m_nn = m_nn,
    use_nngp = isTRUE(use_nngp),
    coords = coords,
    Phi = Phi,
    coarse_res = coarse_res,
    beta_hat = beta_hat,
    beta_draws = beta_draws,
    p_eff = p_eff,
    df_scale = df_scale,
    M_act = M_act,
    T_mgp = T_mgp,
    e_loo = e_loo,
    bagging = bagging,
    vp = vp,
    sigma2_loo = sigma2_loo,
    sigma2_draws = sigma2_draws,
    u_loo = u_loo,
    u_sorted = u_sorted,
    loo_weights = loo_weights,
    emp_u_cdfs = emp_u_cdfs
  )
}

#' Fit Spatial-Block Bagged Predictive Posteriors (SB-BPP)
#'
#' Full 3-stage MCMC-free Spatial-Block Bagged Predictive Posteriors (SB-BPP)
#' model (implemented in the \code{bspmgp} package): Stage 1 Spatial GEB
#' partitioning with Smooth-Controlled Sidak BCH boundary discontinuity
#' scoring, followed by Stage 2 local Vecchia/NNGP Matern-3/2 residual
#' modeling and Stage 3 spatial-block bagged coarse trend and empirical LOO
#' residual scale posteriors (with optional \code{T_mgp > 0} forward RLS
#' ablation).
#'
#' @param coords Numeric \eqn{n \times 2} matrix of spatial locations.
#'   Coordinates must be scaled to the unit square by the caller; \code{h_halo}
#'   is in coordinate units.
#' @param y Numeric response vector of length \eqn{n}.
#' @param X_cov Optional covariate matrix.
#' @param partition Logical; if \code{TRUE} (default), runs Stage 1 Spatial GEB.
#'   If \code{FALSE}, fits a single global cell model.
#' @param B Number of posterior draws.
#' @param T_mgp Optional forward RLS martingale ablation steps per draw
#'   (default \code{0L}).
#' @param n_knots_1d Wendland C2 knots per axis in each cell.
#' @param lambda Ridge penalty for spatial linear and Wendland basis columns
#'   (intercept uses \code{1e-6}; covariates use \code{1e-4}).
#' @param bagging Weighting scheme: \code{"spatial_block"}, \code{"iid"}, or
#'   \code{"none"}.
#' @param n_blocks_1d Spatial blocks per axis for block bagging (default \code{6L}).
#' @param min_leaf Minimum observations per GEB leaf.
#' @param min_leaf_frac Minimum fraction of parent-cell observations per child
#'   leaf (default \code{0.05}).
#' @param max_depth Maximum GEB tree depth (default \code{3L}).
#' @param use_nngp Logical; if \code{TRUE} (default), fits the local Vecchia/NNGP
#'   Matern-3/2 residual layer inside each leaf.
#' @param m_nn Integer number of nearest neighbors for NNGP kriging.
#' @param h_halo Base halo blending half-bandwidth passed to
#'   \code{\link{fit_spatial_geb}} (default \code{0.08}), in coordinate units
#'   (coordinates must be scaled to the unit square by the caller).
#' @param enable_halo Logical; if \code{TRUE} (default), trains smooth-boundary
#'   cells on their halo-augmented index sets \code{idx_halo}.
#' @return Fitted \code{bsp_mgp} model object.
#' @examples
#' set.seed(42)
#' n <- 240L
#' coords <- cbind(runif(n), runif(n))
#' reg <- ifelse(coords[, 1] <= 0.5, 1L, 2L)
#' y <- ifelse(reg == 1L, 1.5 + 0.5 * coords[, 2], -1.2 - 0.5 * coords[, 1]) +
#'   rnorm(n, sd = 0.4)
#' fit <- fit_bsp_mgp(
#'   coords, y, B = 20L, T_mgp = 0L, n_knots_1d = 2L,
#'   n_blocks_1d = 4L, min_leaf = 60L, max_depth = 2L, m_nn = 8L
#' )
#' new_pts <- cbind(c(0.25, 0.75), c(0.5, 0.5))
#' pred <- predict_bsp_mgp(fit, new_pts, m_te = 4L)
#' pred$mean
#' @export
fit_bsp_mgp <- function(coords, y, X_cov = NULL, partition = TRUE,
                        B = 120L, T_mgp = 0L, n_knots_1d = 3L,
                        lambda = 1e-2,
                        bagging = c("spatial_block", "iid", "none"),
                        n_blocks_1d = 6L, min_leaf = 100L,
                        min_leaf_frac = 0.05, max_depth = 3L,
                        use_nngp = TRUE, m_nn = 16L,
                        h_halo = 0.08,
                        enable_halo = TRUE) {
  bagging <- match.arg(bagging)
  coords <- as.matrix(coords)
  n <- nrow(coords)

  if (partition) {
    tree <- fit_spatial_geb(
      coords, y, X_cov = X_cov,
      min_leaf = min_leaf, min_leaf_frac = min_leaf_frac,
      max_depth = max_depth, h_halo = h_halo
    )
  } else {
    if (n >= 2L) {
      coord_span <- max(diff(range(coords[, 1L])), diff(range(coords[, 2L])))
      if (is.finite(coord_span) && coord_span > 10.0) {
        warning(
          "Coordinate range exceeds 10; coordinates must be scaled to the unit square by the caller (h_halo is in coordinate units).",
          call. = FALSE
        )
      }
    }
    bbox_all <- c(min(coords[, 1L]), max(coords[, 1L]),
                  min(coords[, 2L]), max(coords[, 2L]))
    all_idx <- seq_len(n)
    tree <- structure(
      list(
        root = list(is_leaf = TRUE, leaf_id = 1L, bbox = bbox_all, n = n),
        leaves = list(list(leaf_id = 1L, idx = all_idx, idx_halo = all_idx,
                           bbox = bbox_all, n = n)),
        splits = list(),
        n_leaves = 1L,
        bbox = bbox_all
      ),
      class = "spatial_geb"
    )
  }

  cell_fits <- vector("list", tree$n_leaves)
  for (r in seq_len(tree$n_leaves)) {
    lf <- tree$leaves[[r]]
    idx <- if (isTRUE(enable_halo) && !is.null(lf$idx_halo) && length(lf$idx_halo) > 0L) {
      lf$idx_halo
    } else {
      lf$idx
    }
    cell_fits[[r]] <- fit_rls_mgp_cell(
      coords = coords[idx, , drop = FALSE],
      y = y[idx],
      bbox = lf$bbox,
      X_cov = if (is.null(X_cov)) NULL else as.matrix(X_cov)[idx, , drop = FALSE],
      B = B, T_mgp = T_mgp, n_knots_1d = n_knots_1d,
      lambda = lambda, bagging = bagging, n_blocks_1d = n_blocks_1d,
      use_nngp = use_nngp, m_nn = m_nn
    )
  }

  structure(
    list(
      tree = tree, cells = cell_fits, B = B, bagging = bagging,
      partition = partition, use_nngp = isTRUE(use_nngp), m_nn = as.integer(m_nn),
      h_halo = h_halo, T_mgp = as.integer(T_mgp),
      n_blocks_1d = as.integer(n_blocks_1d),
      enable_halo = isTRUE(enable_halo)
    ),
    class = "bsp_mgp"
  )
}

#' Compute Predictive Exceedance Probabilities from SB-BPP Predictions
#'
#' Computes \eqn{P(Y(s_0) > \mathrm{thresh} \mid \text{data})} across posterior
#' predictive observation draws \code{pred$y_draws}.
#'
#' @param pred Prediction list returned by \code{\link{predict_bsp_mgp}}.
#' @param thresh Numeric scalar or vector of length \code{ncol(pred$y_draws)}.
#' @return Numeric vector of predictive exceedance probabilities.
#' @export
exceedance_probs <- function(pred, thresh) {
  yd <- pred$y_draws
  if (length(thresh) == 1L) {
    colMeans(yd > thresh)
  } else {
    colMeans(sweep(yd, 2L, as.numeric(thresh), ">"))
  }
}

#' Summarize Joint Areal Mean Predictive Distribution from SB-BPP Predictions
#'
#' Aggregates joint posterior predictive draws across a subset of query sites
#' (e.g. a geographic region or hydrologic basin) to summarize the realized
#' latent regional mean \eqn{\bar{f}(\mathcal{R})} and observation mean
#' \eqn{\bar{Y}(\mathcal{R})}.
#'
#' @param pred Prediction list returned by \code{\link{predict_bsp_mgp}}.
#' @param region_idx Integer or logical index vector selecting columns of
#'   \code{pred$f_draws} and \code{pred$y_draws}. Defaults to all sites.
#' @return A list with \code{f_mean}, \code{f_sd}, \code{f_lower95},
#'   \code{f_upper95}, \code{f_areal_draws}, \code{y_mean}, \code{y_sd},
#'   \code{y_lower95}, \code{y_upper95}, and \code{y_areal_draws}.
#' @export
areal_summary <- function(pred, region_idx = NULL) {
  fd <- if (!is.null(pred$f_draws)) pred$f_draws else pred$draws
  yd <- pred$y_draws
  if (!is.null(region_idx)) {
    fd <- fd[, region_idx, drop = FALSE]
    yd <- yd[, region_idx, drop = FALSE]
  }
  f_ar <- rowMeans(fd)
  y_ar <- rowMeans(yd)
  f_q <- stats::quantile(f_ar, probs = c(0.025, 0.975), type = 6L, names = FALSE)
  y_q <- stats::quantile(y_ar, probs = c(0.025, 0.975), type = 6L, names = FALSE)
  list(
    f_mean = mean(f_ar),
    f_sd = stats::sd(f_ar),
    f_lower95 = f_q[1L],
    f_upper95 = f_q[2L],
    f_areal_draws = f_ar,
    y_mean = mean(y_ar),
    y_sd = stats::sd(y_ar),
    y_lower95 = y_q[1L],
    y_upper95 = y_q[2L],
    y_areal_draws = y_ar
  )
}

#' Predict from a Fitted SB-BPP Model
#'
#' Evaluates joint sequential posterior predictive draws of both the latent
#' spatial surface \eqn{f^{(b)}(s_0)} and new predictive observations
#' \eqn{Y^{(b)}(s_0)} at query locations \code{new_coords}, using exact
#' \eqn{v_0}-consistent coarse basis propagation, hybrid sequential Vecchia
#' conditioning (\code{m_tr = m_nn}, \code{m_te = 16L}), Gaussian-copula
#' empirical LOO innovations, and adaptive \eqn{C^2} quintic halo blending with
#' comonotonic shared \eqn{(\Xi, \mathrm{Zeta})} across smooth seams.
#'
#' @param object Fitted \code{bsp_mgp} object.
#' @param new_coords Numeric \eqn{m \times 2} matrix of query locations.
#' @param new_X_cov Optional covariate matrix at query locations.
#' @param enable_halo Logical; if \code{TRUE} (default), blends across smooth
#'   splits using \code{\link{geb_leaf_weights}}.
#' @param gaussian_y Logical; if \code{FALSE} (default), uses Gaussian-copula
#'   block-weighted empirical LOO standardized innovations for \code{y_draws};
#'   if \code{TRUE}, uses standard Gaussian innovations.
#' @param m_te Integer number of prior test nearest neighbors in hybrid
#'   sequential Vecchia conditioning (default \code{16L}). Set to \code{0L} for
#'   site-independent latent draws.
#' @return A list containing latent predictions (\code{mean}, \code{sd},
#'   \code{f_draws}, \code{draws}, \code{lower95}, \code{upper95}), predictive
#'   observation summaries (\code{y_mean}, \code{y_sd}, \code{y_draws},
#'   \code{y_lower95}, \code{y_upper95}, \code{exceedance_prob}), and hard
#'   \code{cell_id}.
#' @export
predict_bsp_mgp <- function(object, new_coords, new_X_cov = NULL,
                            enable_halo = TRUE, gaussian_y = FALSE,
                            m_te = 16L) {
  new_coords <- as.matrix(new_coords)
  m <- nrow(new_coords)
  B <- object$B
  cell_id <- assign_geb_cells(object$tree, new_coords)
  lw <- geb_leaf_weights(object$tree, new_coords, enable_halo = enable_halo)

  f_draws <- matrix(0.0, nrow = B, ncol = m)
  y_draws <- matrix(0.0, nrow = B, ncol = m)
  mean_pred <- numeric(m)

  # Comonotonic shared standard normals across active leaves
  Xi <- matrix(stats::rnorm(B * m), nrow = B, ncol = m)
  Zeta <- matrix(stats::rnorm(B * m), nrow = B, ncol = m)

  n_leaves <- object$tree$n_leaves
  leaf_rows <- vector("list", n_leaves)
  leaf_wts <- vector("list", n_leaves)
  for (r in seq_len(n_leaves)) {
    leaf_rows[[r]] <- integer(0L)
    leaf_wts[[r]] <- numeric(0L)
  }
  for (i in seq_len(m)) {
    lids <- lw[[i]]$leaf_id
    wts <- lw[[i]]$weight
    for (k in seq_along(lids)) {
      r <- lids[k]
      leaf_rows[[r]] <- c(leaf_rows[[r]], i)
      leaf_wts[[r]] <- c(leaf_wts[[r]], wts[k])
    }
  }

  for (r in seq_len(n_leaves)) {
    rows <- leaf_rows[[r]]
    nr <- length(rows)
    if (nr == 0L) next
    wts <- leaf_wts[[r]]
    cf <- object$cells[[r]]

    Phi_new <- build_wendland_design(
      new_coords[rows, , drop = FALSE],
      cf$bbox,
      n_knots_1d = cf$n_knots_1d,
      X_cov = if (is.null(new_X_cov)) NULL else as.matrix(new_X_cov)[rows, , drop = FALSE]
    )
    coarse_hat <- as.numeric(Phi_new %*% cf$beta_hat)
    delta_beta <- sweep(cf$beta_draws, 2L, cf$beta_hat, "-")

    if (isTRUE(cf$use_nngp)) {
      cache <- build_hybrid_seq_vecchia_cache(
        train_coords = cf$coords,
        train_resid = cf$coarse_res,
        train_Phi = cf$Phi,
        test_coords = new_coords[rows, , drop = FALSE],
        test_Phi = Phi_new,
        ell = cf$vp$ell,
        eta = cf$vp$eta,
        m_tr = cf$m_nn,
        m_te = m_te
      )
      f_hat_lf <- coarse_hat + cache$rhat
      mean_pred[rows] <- mean_pred[rows] + wts * f_hat_lf

      # Exact v0-consistent coarse propagation: B x nr
      v0_shift <- delta_beta %*% t(cache$v0)
      f_base <- sweep(v0_shift, 2L, f_hat_lf, "+")

      seq_ord <- cache$seq_order
      w_tilde_seq <- matrix(0.0, nrow = B, ncol = nr)
      for (j in seq_len(nr)) {
        orig_j <- rows[seq_ord[j]]
        prev_idx <- cache$idx_te[[j]]
        pred_part <- if (length(prev_idx) > 0L) {
          as.numeric(w_tilde_seq[, prev_idx, drop = FALSE] %*% cache$c_te[[j]])
        } else {
          numeric(B)
        }
        w_tilde_seq[, j] <- pred_part +
          sqrt(cf$sigma2_draws * cache$d_seq[j]) * Xi[, orig_j]
      }
      w_tilde <- matrix(0.0, nrow = B, ncol = nr)
      w_tilde[, seq_ord] <- w_tilde_seq

      f_lf <- f_base + w_tilde

      if (isTRUE(gaussian_y)) {
        eps_mat <- sqrt(outer(cf$sigma2_draws, rep(cf$vp$eta, nr))) *
          Zeta[, rows, drop = FALSE]
        y_lf <- f_lf + eps_mat
      } else {
        y_lf <- matrix(0.0, nrow = B, ncol = nr)
        sqrt_sig <- sqrt(cf$sigma2_draws)
        sqrt_eta <- sqrt(cf$vp$eta)
        inv_sqrt_dobs <- 1.0 / sqrt(cache$d_obs)
        sqrt_dobs <- sqrt(cache$d_obs)
        u_loo <- cf$u_loo

        for (b in seq_len(B)) {
          z_obs_b <- (w_tilde[b, ] / sqrt_sig[b] + sqrt_eta * Zeta[b, rows]) *
            inv_sqrt_dobs
          u_prob_b <- stats::pnorm(z_obs_b)
          q_emp_b <- if (length(u_loo) > 0L) {
            weighted_empirical_quantile(u_loo, cf$loo_weights[[b]], u_prob_b)
          } else {
            z_obs_b
          }
          y_lf[b, ] <- f_base[b, ] + sqrt_sig[b] * sqrt_dobs * q_emp_b
        }
      }
    } else {
      f_hat_lf <- coarse_hat
      mean_pred[rows] <- mean_pred[rows] + wts * f_hat_lf
      coarse_draws <- sweep(delta_beta %*% t(Phi_new), 2L, coarse_hat, "+")
      f_lf <- coarse_draws
      y_lf <- coarse_draws
    }

    wt_mat <- matrix(wts, nrow = B, ncol = nr, byrow = TRUE)
    f_draws[, rows] <- f_draws[, rows, drop = FALSE] + wt_mat * f_lf
    y_draws[, rows] <- y_draws[, rows, drop = FALSE] + wt_mat * y_lf
  }

  f_sd <- apply(f_draws, 2L, stats::sd)
  lower95 <- apply(f_draws, 2L, stats::quantile, probs = 0.025, type = 6L, names = FALSE)
  upper95 <- apply(f_draws, 2L, stats::quantile, probs = 0.975, type = 6L, names = FALSE)
  y_mean <- colMeans(y_draws)
  y_sd <- apply(y_draws, 2L, stats::sd)
  y_lower95 <- apply(y_draws, 2L, stats::quantile, probs = 0.025, type = 6L, names = FALSE)
  y_upper95 <- apply(y_draws, 2L, stats::quantile, probs = 0.975, type = 6L, names = FALSE)

  exceedance_prob <- function(thresh) {
    if (length(thresh) == 1L) {
      colMeans(y_draws > thresh)
    } else {
      colMeans(sweep(y_draws, 2L, as.numeric(thresh), ">"))
    }
  }

  list(
    mean = mean_pred,
    sd = f_sd,
    f_draws = f_draws,
    draws = f_draws,
    lower95 = lower95,
    upper95 = upper95,
    y_mean = y_mean,
    y_sd = y_sd,
    y_draws = y_draws,
    y_lower95 = y_lower95,
    y_upper95 = y_upper95,
    exceedance_prob = exceedance_prob,
    cell_id = cell_id
  )
}
