#' Closed-Form Normal-Inverse-Gamma Marginal Log-Likelihood
#'
#' Computes the exact Normal-Inverse-Gamma (NIG) marginal log-likelihood
#' \eqn{\log p(y \mid X)} under the conjugate prior
#' \eqn{\beta \mid \sigma^2 \sim N(0, \sigma^2 \lambda^{-1} I_p)} and
#' \eqn{\sigma^2 \sim \mathrm{IG}(a_0, b_0)}. Used as the split criterion for
#' Spatial Greedy Empirical Bayes (Spatial GEB) partitioning, extending
#' Sha, Yu & Fong (2026) to spatial fields.
#'
#' @param X Numeric design matrix of dimension \eqn{n \times p}.
#' @param y Numeric response vector of length \eqn{n}.
#' @param lambda Positive scalar ridge precision (\eqn{V_0^{-1} = \lambda I_p}).
#' @param a0 Prior Inverse-Gamma shape parameter (> 0).
#' @param b0 Prior Inverse-Gamma scale parameter (> 0).
#' @return Scalar marginal log-likelihood.
#' @export
nig_marginal_loglik <- function(X, y, lambda = 1e-2, a0 = 1.0, b0 = 1.0) {
  n <- nrow(X)
  p <- ncol(X)
  if (n <= p + 2L) return(-Inf)

  XtX <- crossprod(X)
  V_inv <- XtX + diag(lambda, p)
  R <- tryCatch(chol(V_inv), error = function(e) NULL)
  if (is.null(R)) return(-Inf)

  log_det_V_inv <- 2.0 * sum(log(diag(R)))
  log_det_V0_inv <- p * log(lambda)

  Xty <- crossprod(X, y)
  # Solve V_inv %*% beta_hat = Xty via Cholesky factor R (V_inv = R^T R)
  z <- backsolve(R, Xty, transpose = TRUE)
  quad_fit <- sum(z * z)
  yty <- sum(y * y)
  rss_pen <- max(yty - quad_fit, 1e-12)

  an <- a0 + 0.5 * n
  bn <- b0 + 0.5 * rss_pen

  0.5 * (log_det_V0_inv - log_det_V_inv) +
    a0 * log(b0) - an * log(bn) +
    lgamma(an) - lgamma(a0) - 0.5 * n * log(2.0 * pi)
}

#' Build Local Polynomial Design Matrix for GEB Split Evaluation
#'
#' @param coords Numeric \eqn{n \times 2} matrix of spatial coordinates.
#' @param bbox Numeric vector \code{c(x_min, x_max, y_min, y_max)}.
#' @param X_cov Optional numeric matrix of covariates.
#' @return Standardized local design matrix.
#' @keywords internal
.geb_local_design <- function(coords, bbox, X_cov = NULL) {
  dx <- max(bbox[2L] - bbox[1L], 1e-8)
  dy <- max(bbox[4L] - bbox[3L], 1e-8)
  u1 <- (coords[, 1L] - 0.5 * (bbox[1L] + bbox[2L])) / (0.5 * dx)
  u2 <- (coords[, 2L] - 0.5 * (bbox[3L] + bbox[4L])) / (0.5 * dy)
  X <- cbind(1.0, u1, u2, u1 * u2, u1 * u1, u2 * u2)
  if (!is.null(X_cov)) {
    X <- cbind(X, as.matrix(X_cov))
  }
  X
}

#' Smooth-Controlled Sidak BCH Cluster-Robust Boundary Discontinuity Score
#'
#' Fits a smooth-controlled local boundary-strip regression within
#' \eqn{|s_{d} - c| \le h_{\mathrm{halo}}} using Legendre polynomials of degree
#' \eqn{d_{\perp} - 1} along the rescaled perpendicular coordinate
#' \eqn{u_{\perp} \in [-1, 1]}, parallel slope and kink terms
#' \eqn{u_d, u_d^+, u_d u_{\perp}}, \eqn{q_{\mathrm{seg}}} segment jump
#' indicators along \eqn{u_{\perp}}, and optional covariates \code{X_cov}.
#' Computes a Liang-Zeger cluster-robust sandwich covariance over \eqn{G}
#' contiguous perpendicular clusters (floored by classical OLS variance),
#' derives the Sidak-adjusted Bester-Conley-Hansen \eqn{F_{1, G-1}} p-value
#' \code{p_cliff_bch}, and maps it smoothly to the boundary discontinuity score
#' \code{s_cliff} in \eqn{(0, 1)} and effective halo half-width
#' \code{h_eff = h_halo * (1 - s_cliff)}.
#'
#' @param coords_norm Numeric \eqn{n_C \times 2} matrix of parent-cell
#'   coordinates.
#' @param y Numeric response vector of length \eqn{n_C}.
#' @param split_dim Split coordinate axis (\code{1L} or \code{2L}).
#' @param split_val Candidate split threshold along \code{split_dim}.
#' @param h_halo Half-width of the local boundary strip (default \code{0.08}).
#' @param X_cov Optional numeric \eqn{n_C \times d_{\mathrm{cov}}} matrix of covariates.
#' @param d_perp Number of Legendre basis columns along \eqn{u_{\perp}} (default \code{4L}).
#' @param q_seg Number of perpendicular boundary segments (default \code{2L}).
#' @param G_max Maximum number of contiguous clusters along \eqn{s_{\perp}} (default \code{8L}).
#' @param alpha_max Maximum significance calibration cap (default \code{0.02}).
#' @param c_cal Calibration rate constant in \eqn{c_{\mathrm{cal}} / \sqrt{n_s}}
#'   (default \code{0.25}).
#' @param zeta_s Logistic steepness exponent (default \code{1.5}).
#' @return A list with \code{s_cliff} (boundary discontinuity score in \eqn{[0, 1]},
#'   NOT a posterior probability), \code{p_cliff_bch} (Sidak-adjusted BCH p-value),
#'   \code{h_eff} (smoothly shrunk halo half-width), \code{q_seg} (active segments),
#'   \code{G} (clusters used), \code{delta} (estimated segment jumps), and
#'   \code{T2} (segment Wald statistics).
#' @export
compute_boundary_cliff_stats <- function(coords_norm, y, split_dim, split_val,
                                         h_halo = 0.08, X_cov = NULL,
                                         d_perp = 4L, q_seg = 2L, G_max = 8L,
                                         alpha_max = 0.02, c_cal = 0.25,
                                         zeta_s = 1.5) {
  coords_norm <- as.matrix(coords_norm)
  y <- as.numeric(y)
  split_dim <- as.integer(split_dim)
  d_perp <- max(1L, as.integer(d_perp))
  q_seg <- max(1L, as.integer(q_seg))
  G_max <- max(3L, as.integer(G_max))
  if (!is.null(X_cov)) {
    X_cov <- as.matrix(X_cov)
  }

  empty_out <- list(
    s_cliff = 0.0,
    p_cliff_bch = 1.0,
    h_eff = h_halo,
    q_seg = 0L,
    G = 0L,
    delta = numeric(0L),
    T2 = numeric(0L)
  )

  S <- which(abs(coords_norm[, split_dim] - split_val) <= h_halo)
  n_s <- length(S)
  if (n_s == 0L) return(empty_out)

  sd_s <- coords_norm[S, split_dim]
  n_left <- sum(sd_s <= split_val)
  n_right <- n_s - n_left

  perp_dim <- 3L - split_dim
  s_perp <- coords_norm[S, perp_dim]
  a_perp <- min(s_perp)
  b_perp <- max(s_perp)
  u_perp <- 2.0 * (s_perp - a_perp) / max(b_perp - a_perp, 1e-12) - 1.0

  u_d <- (sd_s - split_val) / max(h_halo, 1e-12)
  u_d_pos <- pmax(u_d, 0.0)

  q_use <- q_seg
  seg_id <- rep(1L, n_s)
  if (q_use > 1L) {
    breaks <- seq(-1.0, 1.0, length.out = q_use + 1L)
    for (k in seq_len(q_use)) {
      if (k == 1L) {
        in_k <- (u_perp <= breaks[2L])
      } else if (k == q_use) {
        in_k <- (u_perp > breaks[q_use])
      } else {
        in_k <- (u_perp > breaks[k] & u_perp <= breaks[k + 1L])
      }
      seg_id[in_k] <- k
      n_kl <- sum(in_k & (sd_s <= split_val))
      n_kr <- sum(in_k & (sd_s > split_val))
      if (n_kl < 4L || n_kr < 4L) {
        q_use <- 1L
        seg_id <- rep(1L, n_s)
        break
      }
    }
  }

  # Match C++ small-strip fallback: if q_use > 1 exceeds df budget, fall back to q_use = 1
  d_cov <- if (!is.null(X_cov)) ncol(X_cov) else 0L
  n_seg_main_cand <- if (q_use > 1L) (q_use - 1L) else 0L
  p_s_cand <- d_perp + 3L + n_seg_main_cand + q_use + d_cov
  if (n_s < p_s_cand + 12L && q_use > 1L) {
    q_use <- 1L
    seg_id <- rep(1L, n_s)
  }

  # Legendre perpendicular basis (first d_perp columns)
  P_mat <- matrix(1.0, nrow = n_s, ncol = d_perp)
  if (d_perp >= 2L) P_mat[, 2L] <- u_perp
  if (d_perp >= 3L) P_mat[, 3L] <- 0.5 * (3.0 * u_perp^2 - 1.0)
  if (d_perp >= 4L) P_mat[, 4L] <- 0.5 * (5.0 * u_perp^3 - 3.0 * u_perp)
  if (d_perp >= 5L) {
    for (j in 5L:d_perp) {
      deg <- j - 1L
      P_mat[, j] <- ((2.0 * deg - 1.0) * u_perp * P_mat[, j - 1L] -
                     (deg - 1.0) * P_mat[, j - 2L]) / deg
    }
  }

  S_mat <- if (q_use > 1L) {
    sm <- matrix(0.0, nrow = n_s, ncol = q_use - 1L)
    for (k in 2L:q_use) {
      sm[, k - 1L] <- as.numeric(seg_id == k)
    }
    sm
  } else {
    NULL
  }

  is_right <- as.numeric(sd_s > split_val)
  J_mat <- matrix(0.0, nrow = n_s, ncol = q_use)
  for (k in seq_len(q_use)) {
    J_mat[, k] <- as.numeric(seg_id == k) * is_right
  }

  X_strip <- if (!is.null(S_mat)) {
    cbind(P_mat, S_mat, u_d, u_d_pos, u_d * u_perp, J_mat)
  } else {
    cbind(P_mat, u_d, u_d_pos, u_d * u_perp, J_mat)
  }
  if (!is.null(X_cov)) {
    X_strip <- cbind(X_strip, X_cov[S, , drop = FALSE])
  }
  p_s <- ncol(X_strip)

  if (n_s < p_s + 12L || min(n_left, n_right) < 6L) {
    return(empty_out)
  }

  H_s <- crossprod(X_strip) + diag(1e-6, p_s)
  H_inv <- tryCatch(solve(H_s), error = function(e) NULL)
  if (is.null(H_inv)) return(empty_out)

  y_s <- y[S]
  beta_s <- as.numeric(H_inv %*% crossprod(X_strip, y_s))
  resid_s <- y_s - as.numeric(X_strip %*% beta_s)

  # Contiguous equal-count clusters along s_perp (tie-break by original index)
  G <- min(G_max, max(q_use + 2L, as.integer(floor(n_s / 10.0))))
  ord_s <- order(s_perp, S)
  clust_id <- integer(n_s)
  clust_id[ord_s] <- as.integer(floor(((0:(n_s - 1L)) * G) / n_s)) + 1L

  meat <- matrix(0.0, nrow = p_s, ncol = p_s)
  for (g in seq_len(G)) {
    idx_g <- which(clust_id == g)
    if (length(idx_g) > 0L) {
      s_g <- as.numeric(crossprod(X_strip[idx_g, , drop = FALSE], resid_s[idx_g]))
      meat <- meat + tcrossprod(s_g)
    }
  }
  V_cl <- (G / (G - 1.0)) * (H_inv %*% meat %*% H_inv)
  sigma2_s <- sum(resid_s * resid_s) / max(n_s - p_s, 1L)
  V_ols <- sigma2_s * H_inv

  n_seg_main <- if (q_use > 1L) (q_use - 1L) else 0L
  delta_k <- numeric(q_use)
  T2_k <- numeric(q_use)
  p_k <- numeric(q_use)
  for (k in seq_len(q_use)) {
    idx_k <- d_perp + n_seg_main + 3L + k
    v_k <- max(V_cl[idx_k, idx_k], V_ols[idx_k, idx_k], 1e-12)
    delta_k[k] <- beta_s[idx_k]
    T2_k[k] <- (beta_s[idx_k] * beta_s[idx_k]) / v_k
    p_k[k] <- stats::pf(T2_k[k], df1 = 1.0, df2 = as.numeric(G - 1L), lower.tail = FALSE)
  }

  p_min <- min(p_k)
  p_cliff_bch <- if (p_min >= 1.0) 1.0 else -expm1(q_use * log1p(-p_min))
  alpha_ns <- min(alpha_max, c_cal / sqrt(as.numeric(n_s)))
  s_cliff <- 1.0 / (1.0 + (p_cliff_bch / alpha_ns)^zeta_s)
  h_eff <- h_halo * (1.0 - s_cliff)

  list(
    s_cliff = s_cliff,
    p_cliff_bch = p_cliff_bch,
    h_eff = h_eff,
    q_seg = q_use,
    G = G,
    delta = delta_k,
    T2 = T2_k
  )
}

#' Local Boundary-Strip Jump Discontinuity t-Statistic
#'
#' Backward-compatible wrapper around \code{\link{compute_boundary_cliff_stats}}
#' returning the maximum cluster-robust segment statistic \eqn{\max_k \sqrt{T_k^2}}.
#'
#' @param coords Numeric \eqn{n \times 2} matrix of spatial coordinates.
#' @param y Numeric response vector of length \eqn{n}.
#' @param idx Integer vector of observation indices belonging to the parent cell.
#' @param dim Split coordinate axis (\code{1L} or \code{2L}).
#' @param cut Candidate split threshold along \code{dim}.
#' @param h_strip Half-width of the local boundary strip (default \code{0.08}).
#' @param X_cov Optional numeric matrix of covariates.
#' @return Non-negative scalar \eqn{\max_k \sqrt{T_k^2}}.
#' @export
compute_boundary_jump_tstat <- function(coords, y, idx, dim, cut,
                                        h_strip = 0.08, X_cov = NULL) {
  coords <- as.matrix(coords)
  sub_c <- coords[idx, , drop = FALSE]
  cs <- compute_boundary_cliff_stats(
    coords_norm = sub_c,
    y = y[idx],
    split_dim = dim,
    split_val = cut,
    h_halo = h_strip,
    X_cov = if (is.null(X_cov)) NULL else as.matrix(X_cov)[idx, , drop = FALSE]
  )
  if (length(cs$T2) == 0L) 0.0 else sqrt(max(cs$T2))
}

#' Fit Spatial Greedy Empirical Bayes (Spatial GEB) Partition Tree
#'
#' Recursively splits the 2D spatial domain along axis-aligned coordinates by
#' maximizing the closed-form NIG marginal log-likelihood gain
#' \eqn{\Delta_{\mathrm{NIG}} = \ell(L) + \ell(R) - \ell(C)} using a two-stage
#' coarse-to-fine split search with fractional leaf trimming
#' \code{max(min_leaf, floor(min_leaf_frac * n_C))}. Each accepted split
#' receives a Smooth-Controlled Sidak BCH cluster-robust boundary discontinuity
#' score \code{s_cliff} via \code{\link{compute_boundary_cliff_stats}} and
#' continuous halo shrinkage \eqn{h_{\mathrm{eff}} = h_{\mathrm{halo}}(1 - s_{\mathrm{cliff}})}.
#'
#' @param coords Numeric \eqn{n \times 2} matrix of spatial coordinates.
#'   Coordinates must be scaled to the unit square by the caller; \code{h_halo}
#'   is in coordinate units.
#' @param y Numeric response vector of length \eqn{n}.
#' @param X_cov Optional numeric matrix of spatial covariates.
#' @param min_leaf Minimum number of observations per leaf cell.
#' @param min_leaf_frac Minimum fraction of parent-cell observations per child
#'   leaf (default \code{0.05}).
#' @param max_depth Maximum binary tree depth (default \code{3L}).
#' @param grid_q Number of candidate quantile split points per coordinate axis.
#' @param split_penalty Optional numeric split penalty threshold. If \code{NULL},
#'   defaults to \code{0.5 * 1.5 * (p + 1) * log(n_cell)}.
#' @param lambda Ridge prior precision for NIG marginal likelihood.
#' @param a0 Inverse-Gamma shape hyperparameter.
#' @param b0 Inverse-Gamma scale hyperparameter.
#' @param h_halo Base halo blending half-bandwidth for smooth boundaries
#'   (default \code{0.08}), in coordinate units (coordinates must be scaled to
#'   the unit square by the caller).
#' @return A list representing the fitted Spatial GEB tree, including
#'   \code{root}, \code{leaves} (with \code{idx}, \code{idx_halo}, and
#'   \code{bbox}), and \code{splits}.
#' @export
fit_spatial_geb <- function(coords, y, X_cov = NULL,
                            min_leaf = 100L, min_leaf_frac = 0.05,
                            max_depth = 3L, grid_q = 19L,
                            split_penalty = NULL, lambda = 1e-2,
                            a0 = 1.0, b0 = 1.0,
                            h_halo = 0.08) {
  coords <- as.matrix(coords)
  n <- nrow(coords)
  if (n >= 2L) {
    coord_span <- max(diff(range(coords[, 1L])), diff(range(coords[, 2L])))
    if (is.finite(coord_span) && coord_span > 10.0) {
      warning(
        "Coordinate range exceeds 10; coordinates must be scaled to the unit square by the caller (h_halo is in coordinate units).",
        call. = FALSE
      )
    }
  }
  bbox_root <- c(min(coords[, 1L]), max(coords[, 1L]),
                 min(coords[, 2L]), max(coords[, 2L]))

  leaves <- list()
  splits_log <- list()
  leaf_counter <- 0L

  eval_cut <- function(idx, bbox, ll_parent, d, cut, min_eff) {
    vals <- coords[idx, d]
    left_mask <- vals <= cut
    n_l <- sum(left_mask)
    n_r <- length(idx) - n_l
    if (n_l < min_eff || n_r < min_eff) {
      return(list(gain = -Inf))
    }
    idx_l <- idx[left_mask]
    idx_r <- idx[!left_mask]
    bbox_l <- bbox
    bbox_r <- bbox
    if (d == 1L) {
      bbox_l[2L] <- cut
      bbox_r[1L] <- cut
    } else {
      bbox_l[4L] <- cut
      bbox_r[3L] <- cut
    }
    X_l <- .geb_local_design(coords[idx_l, , drop = FALSE], bbox_l,
                             if (is.null(X_cov)) NULL else X_cov[idx_l, , drop = FALSE])
    X_r <- .geb_local_design(coords[idx_r, , drop = FALSE], bbox_r,
                             if (is.null(X_cov)) NULL else X_cov[idx_r, , drop = FALSE])
    ll_l <- nig_marginal_loglik(X_l, y[idx_l], lambda = lambda, a0 = a0, b0 = b0)
    ll_r <- nig_marginal_loglik(X_r, y[idx_r], lambda = lambda, a0 = a0, b0 = b0)
    list(
      gain = (ll_l + ll_r) - ll_parent,
      idx_l = idx_l, idx_r = idx_r,
      bbox_l = bbox_l, bbox_r = bbox_r
    )
  }

  recurse <- function(idx, bbox, depth) {
    n_c <- length(idx)
    min_eff <- max(as.integer(min_leaf), as.integer(floor(min_leaf_frac * n_c)))
    X_c <- .geb_local_design(coords[idx, , drop = FALSE], bbox,
                             if (is.null(X_cov)) NULL else X_cov[idx, , drop = FALSE])
    p_c <- ncol(X_c)
    ll_parent <- nig_marginal_loglik(X_c, y[idx], lambda = lambda, a0 = a0, b0 = b0)
    pen <- if (is.null(split_penalty)) 1.5 * 0.5 * (p_c + 1.0) * log(max(n_c, 2L)) else split_penalty

    best_gain <- -Inf
    best_dim <- NA_integer_
    best_cut <- NA_real_
    best_left <- NULL
    best_right <- NULL
    best_bbox_l <- NULL
    best_bbox_r <- NULL

    if (depth < max_depth && n_c >= 2L * min_eff) {
      probs <- seq(1.0 / (grid_q + 1.0), grid_q / (grid_q + 1.0), length.out = grid_q)
      # Stage 1: Coarse quantile pass
      for (d in 1L:2L) {
        vals <- coords[idx, d]
        cands <- unique(as.numeric(stats::quantile(vals, probs = probs, names = FALSE)))
        for (cut in cands) {
          ev <- eval_cut(idx, bbox, ll_parent, d, cut, min_eff)
          if (ev$gain > best_gain) {
            best_gain <- ev$gain
            best_dim <- d
            best_cut <- cut
            best_left <- ev$idx_l
            best_right <- ev$idx_r
            best_bbox_l <- ev$bbox_l
            best_bbox_r <- ev$bbox_r
          }
        }
      }

      # Stage 2: Fine local refinement around winning coarse cut (+/- 5 sub-cuts)
      if (!is.na(best_dim) && is.finite(best_gain)) {
        span <- if (best_dim == 1L) (bbox[2L] - bbox[1L]) else (bbox[4L] - bbox[3L])
        half_win <- span / (grid_q + 1.0)
        coarse_cut <- best_cut
        for (s in (-5L):5L) {
          if (s == 0L) next
          cut <- coarse_cut + (s / 5.0) * half_win
          ev <- eval_cut(idx, bbox, ll_parent, best_dim, cut, min_eff)
          if (ev$gain > best_gain) {
            best_gain <- ev$gain
            best_cut <- cut
            best_left <- ev$idx_l
            best_right <- ev$idx_r
            best_bbox_l <- ev$bbox_l
            best_bbox_r <- ev$bbox_r
          }
        }
      }
    }

    if (is.finite(best_gain) && best_gain > pen) {
      cs <- compute_boundary_cliff_stats(
        coords_norm = coords[idx, , drop = FALSE],
        y = y[idx],
        split_dim = best_dim,
        split_val = best_cut,
        h_halo = h_halo,
        X_cov = if (is.null(X_cov)) NULL else X_cov[idx, , drop = FALSE]
      )
      heff <- cs$h_eff
      jt <- if (length(cs$T2) > 0L) sqrt(max(cs$T2)) else 0.0
      splits_log[[length(splits_log) + 1L]] <<- list(
        depth = depth, dim = best_dim, cut = best_cut,
        gain = best_gain, penalty = pen, n_left = length(best_left),
        n_right = length(best_right), bbox = bbox,
        jump_tstat = jt, s_cliff = cs$s_cliff, p_cliff_bch = cs$p_cliff_bch,
        q_seg = cs$q_seg, G = cs$G, halo_eff = heff
      )
      node_l <- recurse(best_left, best_bbox_l, depth + 1L)
      node_r <- recurse(best_right, best_bbox_r, depth + 1L)
      return(list(
        is_leaf = FALSE, dim = best_dim, cut = best_cut,
        gain = best_gain, jump_tstat = jt, s_cliff = cs$s_cliff,
        p_cliff_bch = cs$p_cliff_bch,
        halo_eff = heff, bbox = bbox, left = node_l, right = node_r
      ))
    }

    leaf_counter <<- leaf_counter + 1L
    lid <- leaf_counter
    leaves[[lid]] <<- list(
      leaf_id = lid, idx = idx, idx_halo = integer(0L),
      bbox = bbox, n = n_c
    )
    list(is_leaf = TRUE, leaf_id = lid, bbox = bbox, n = n_c)
  }

  root <- recurse(seq_len(n), bbox_root, 0L)
  tree <- structure(
    list(root = root, leaves = leaves, splits = splits_log,
         n_leaves = leaf_counter, bbox = bbox_root),
    class = "spatial_geb"
  )

  # Build halo-augmented training index sets across smooth (halo_eff >= 1e-10) splits
  if (leaf_counter > 0L) {
    halo_buckets <- vector("list", leaf_counter)
    for (lid in seq_len(leaf_counter)) halo_buckets[[lid]] <- integer(0L)
    lw_train <- geb_leaf_weights(tree, coords, enable_halo = TRUE)
    for (i in seq_len(n)) {
      lids <- lw_train[[i]]$leaf_id
      for (lid in lids) {
        halo_buckets[[lid]] <- c(halo_buckets[[lid]], i)
      }
    }
    for (lid in seq_len(leaf_counter)) {
      tree$leaves[[lid]]$idx_halo <- halo_buckets[[lid]]
    }
  }

  tree
}

#' Compute Adaptive Halo Leaf Weights for Spatial GEB Coordinates
#'
#' Evaluates sparse \eqn{(leaf\_id, weight)} pairs summing to 1 for each row of
#' \code{coords} using \code{\link{smooth_quintic_step}} across smooth splits
#' (\code{halo_eff >= 1e-10}). Numerical zero-bandwidth splits
#' (\code{halo_eff < 1e-10}) or \code{enable_halo = FALSE} assign weight 1 on
#' the true side only to guard against \code{0/0}.
#'
#' @param tree Fitted \code{spatial_geb} object from \code{\link{fit_spatial_geb}}.
#' @param coords Numeric \eqn{m \times 2} matrix (or length-2 vector) of query coordinates.
#' @param enable_halo Logical; if \code{TRUE} (default), blends across smooth splits.
#' @return A list of length \eqn{m}; element \code{i} is a list with integer
#'   vector \code{leaf_id} and numeric vector \code{weight} summing to 1.
#' @export
geb_leaf_weights <- function(tree, coords, enable_halo = TRUE) {
  if (is.null(dim(coords))) {
    coords <- matrix(coords, ncol = 2L)
  } else {
    coords <- as.matrix(coords)
  }
  m <- nrow(coords)
  out <- vector("list", m)

  eval_point <- function(pt) {
    lids <- integer(0L)
    wts <- numeric(0L)
    rec <- function(node, w) {
      if (w <= 1e-9) return(invisible(NULL))
      if (node$is_leaf) {
        lids <<- c(lids, node$leaf_id)
        wts <<- c(wts, w)
        return(invisible(NULL))
      }
      val <- pt[node$dim]
      h <- if (enable_halo && !is.null(node$halo_eff)) node$halo_eff else 0.0
      if (h < 1e-10) {
        if (val <= node$cut) {
          rec(node$left, w)
        } else {
          rec(node$right, w)
        }
      } else {
        wr <- smooth_quintic_step((val - node$cut) / h)
        wl <- 1.0 - wr
        if (wl > 1e-9) rec(node$left, w * wl)
        if (wr > 1e-9) rec(node$right, w * wr)
      }
    }
    rec(tree$root, 1.0)
    list(leaf_id = lids, weight = wts)
  }

  for (i in seq_len(m)) {
    out[[i]] <- eval_point(coords[i, ])
  }
  out
}

#' Assign Spatial Coordinates to Fitted Spatial GEB Leaves
#'
#' @param tree Fitted \code{spatial_geb} object from \code{\link{fit_spatial_geb}}.
#' @param coords Numeric \eqn{m \times 2} matrix of query spatial coordinates.
#' @return Integer vector of leaf IDs of length \eqn{m}.
#' @export
assign_geb_cells <- function(tree, coords) {
  coords <- as.matrix(coords)
  m <- nrow(coords)
  out <- integer(m)

  traverse <- function(node, rows) {
    if (length(rows) == 0L) return(invisible(NULL))
    if (node$is_leaf) {
      out[rows] <<- node$leaf_id
      return(invisible(NULL))
    }
    go_left <- coords[rows, node$dim] <= node$cut
    traverse(node$left, rows[go_left])
    traverse(node$right, rows[!go_left])
  }

  traverse(tree$root, seq_len(m))
  out
}
