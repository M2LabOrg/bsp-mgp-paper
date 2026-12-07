#' Matern-3/2 Spatial Correlation Function
#'
#' Evaluates the isotropic Matern-3/2 correlation function
#' \eqn{C(d; \ell) = (1 + \sqrt{3} d / \ell) \exp(-\sqrt{3} d / \ell)}.
#'
#' @param d Numeric vector or matrix of non-negative Euclidean distances.
#' @param ell Positive spatial correlation range parameter.
#' @return Numeric vector or matrix of Matern-3/2 correlations.
#' @export
matern32_corr <- function(d, ell) {
  s <- sqrt(3.0) * d / max(ell, 1e-12)
  (1.0 + s) * exp(-s)
}

#' Smooth C2 Quintic Step Function
#'
#' Evaluates the \eqn{C^2}-continuous quintic Hermite step polynomial
#' \eqn{0.5 + \frac{15}{16} u - \frac{5}{8} u^3 + \frac{3}{16} u^5} clamped to
#' \eqn{[0, 1]} on \eqn{[-1, 1]}.
#'
#' @param u Numeric vector or matrix of scaled signed distances.
#' @return Numeric vector or matrix in \eqn{[0, 1]}.
#' @export
smooth_quintic_step <- function(u) {
  u_c <- pmin(pmax(u, -1.0), 1.0)
  out <- 0.5 + (15.0 / 16.0) * u_c - (5.0 / 8.0) * (u_c^3) + (3.0 / 16.0) * (u_c^5)
  pmin(pmax(out, 0.0), 1.0)
}

#' Exact 2D Euclidean k-Nearest Neighbors Helper
#'
#' Vectorized base-R exact Euclidean \eqn{k}-nearest neighbor search in
#' \eqn{\mathbb{R}^2}, with optional index exclusion and predecessor prefix
#' restriction for Vecchia ordering.
#'
#' @param pts Numeric \eqn{n \times 2} matrix of reference coordinates.
#' @param query_pt Numeric length-2 vector (or \eqn{1 \times 2} matrix) giving
#'   the query coordinate.
#' @param m Integer number of nearest neighbors to return.
#' @param exclude_idx Optional integer vector of indices in \code{1:n} to exclude.
#' @param max_idx Optional integer upper bound restricting candidate indices to
#'   \code{1:max_idx}.
#' @return Integer vector of up to \code{m} nearest neighbor indices ordered by
#'   increasing Euclidean distance.
#' @export
find_knn_2d <- function(pts, query_pt, m, exclude_idx = NULL, max_idx = NULL) {
  pts <- as.matrix(pts)
  n <- nrow(pts)
  m <- as.integer(m)
  if (n == 0L || m <= 0L) return(integer(0L))

  if (!is.null(max_idx)) {
    max_i <- as.integer(max_idx)
    if (max_i <= 0L) return(integer(0L))
    cand <- seq_len(min(n, max_i))
  } else {
    cand <- seq_len(n)
  }

  if (!is.null(exclude_idx) && length(exclude_idx) > 0L) {
    cand <- cand[!(cand %in% exclude_idx)]
  }
  if (length(cand) == 0L) return(integer(0L))

  q <- as.numeric(query_pt)
  dx <- pts[cand, 1L] - q[1L]
  dy <- pts[cand, 2L] - q[2L]
  d2 <- dx * dx + dy * dy

  k <- min(m, length(cand))
  ord <- order(d2)[seq_len(k)]
  cand[ord]
}

#' Local m-NN Matern-3/2 NNGP Kriging at a Single Query Point
#'
#' Computes the local Nearest Neighbor Gaussian Process (NNGP) posterior mean,
#' kriging weight vector \code{bvec}, and normalized latent/observation
#' predictive variances given a neighbor index set \code{nbr_idx}.
#'
#' @param q_pt Numeric length-2 query coordinate.
#' @param nbr_idx Integer vector of neighbor indices into \code{pts} and \code{res}.
#' @param pts Numeric \eqn{n \times 2} matrix of reference coordinates.
#' @param res Numeric vector of length \eqn{n} containing coarse residuals.
#' @param ell Positive Matern-3/2 correlation range parameter.
#' @param eta Non-negative nugget-to-signal variance ratio.
#' @return A list with elements \code{mean_res} (kriged residual mean),
#'   \code{d_lat} (normalized latent variance \eqn{1 - k_0^T (K + \eta I)^{-1} k_0}),
#'   \code{d_obs} (normalized observation variance \code{d_lat + eta}),
#'   and \code{bvec} (kriging weights of length \code{length(nbr_idx)}).
#' @export
nngp_krige_point <- function(q_pt, nbr_idx, pts, res, ell, eta) {
  m <- length(nbr_idx)
  if (m == 0L) {
    return(list(mean_res = 0.0, d_lat = 1.0, d_obs = 1.0 + eta, bvec = numeric(0L)))
  }

  q <- as.numeric(q_pt)
  nbr_pts <- pts[nbr_idx, , drop = FALSE]
  d0 <- sqrt((nbr_pts[, 1L] - q[1L])^2 + (nbr_pts[, 2L] - q[2L])^2)
  k0 <- matern32_corr(d0, ell)

  dx <- outer(nbr_pts[, 1L], nbr_pts[, 1L], "-")
  dy <- outer(nbr_pts[, 2L], nbr_pts[, 2L], "-")
  A <- matern32_corr(sqrt(dx * dx + dy * dy), ell)
  diag(A) <- 1.0 + eta + 1e-6

  R <- tryCatch(chol(A), error = function(e) NULL)
  if (is.null(R)) {
    diag(A) <- diag(A) + 1e-4
    R <- chol(A)
  }

  y_tmp <- backsolve(R, k0, transpose = TRUE)
  bvec <- backsolve(R, y_tmp)

  mean_res <- sum(bvec * res[nbr_idx])
  quad <- sum(k0 * bvec)
  d_lat <- max(1.0 - quad, 1e-5)

  list(mean_res = mean_res, d_lat = d_lat, d_obs = d_lat + eta, bvec = bvec)
}

#' Estimate Local Vecchia/NNGP Hyperparameters via Profile Log-Likelihood
#'
#' Estimates Matern-3/2 correlation range \code{ell}, nugget-to-signal ratio
#' \code{eta}, and marginal variance \code{sigma2} on coarse cell residuals via
#' a fast 2D coarse grid search (\eqn{6 \times 6}) plus 1-step multiplicative
#' refinement (\eqn{3 \times 3}) over the profiled Vecchia log-likelihood on
#' up to \code{n_est_max = 400L} stratified points ordered by
#' \code{coords[, 1] + 0.37 * coords[, 2]}.
#'
#' @param coords Numeric \eqn{n \times 2} matrix of spatial coordinates.
#' @param res Numeric vector of coarse residuals of length \eqn{n}.
#' @param bbox Numeric cell bounding box \code{c(x_min, x_max, y_min, y_max)}.
#' @param m_est Number of predecessor neighbors used in Vecchia likelihood
#'   (default \code{12L}).
#' @param n_est_max Maximum subsampled points for \eqn{O(1)} hyperparameter
#'   estimation (default \code{400L}).
#' @return A list with estimated \code{ell}, \code{eta}, and \code{sigma2}.
#' @export
estimate_vecchia_params <- function(coords, res, bbox,
                                    m_est = 12L, n_est_max = 400L) {
  coords <- as.matrix(coords)
  n <- nrow(coords)
  ord <- order(coords[, 1L] + 0.37 * coords[, 2L])

  n_est <- min(n, as.integer(n_est_max))
  if (n <= n_est_max) {
    sub_idx <- ord
  } else {
    pos <- as.integer(floor((seq(0L, n_est - 1L) * n) / n_est)) + 1L
    sub_idx <- ord[pos]
  }

  pts <- coords[sub_idx, , drop = FALSE]
  res_sub <- res[sub_idx]
  ne <- nrow(pts)

  # Precompute predecessor neighbor sets and pairwise distances once
  pred_nbrs <- vector("list", ne)
  d0_list <- vector("list", ne)
  D_nn_list <- vector("list", ne)
  if (ne >= 2L) {
    for (i in 2L:ne) {
      nbrs <- find_knn_2d(pts, pts[i, ], m_est, exclude_idx = i, max_idx = i)
      pred_nbrs[[i]] <- nbrs
      if (length(nbrs) > 0L) {
        nbr_pts <- pts[nbrs, , drop = FALSE]
        d0_list[[i]] <- sqrt((nbr_pts[, 1L] - pts[i, 1L])^2 +
                             (nbr_pts[, 2L] - pts[i, 2L])^2)
        dx <- outer(nbr_pts[, 1L], nbr_pts[, 1L], "-")
        dy <- outer(nbr_pts[, 2L], nbr_pts[, 2L], "-")
        D_nn_list[[i]] <- sqrt(dx * dx + dy * dy)
      }
    }
  }

  vecchia_ll <- function(ell, eta) {
    sum_logd <- 0.0
    sum_q <- 0.0
    for (i in seq_len(ne)) {
      nbrs <- pred_nbrs[[i]]
      if (length(nbrs) == 0L) {
        d0 <- 1.0 + eta
        sum_logd <- sum_logd + log(d0)
        sum_q <- sum_q + (res_sub[i] * res_sub[i]) / d0
      } else {
        k0 <- matern32_corr(d0_list[[i]], ell)
        A <- matern32_corr(D_nn_list[[i]], ell)
        diag(A) <- 1.0 + eta + 1e-6
        R <- tryCatch(chol(A), error = function(e) NULL)
        if (is.null(R)) {
          diag(A) <- diag(A) + 1e-4
          R <- chol(A)
        }
        y_tmp <- backsolve(R, k0, transpose = TRUE)
        bvec <- backsolve(R, y_tmp)
        mean_r <- sum(bvec * res_sub[nbrs])
        quad <- sum(k0 * bvec)
        d_lat <- max(1.0 - quad, 1e-5)
        d_obs <- d_lat + eta
        err <- res_sub[i] - mean_r
        sum_logd <- sum_logd + log(d_obs)
        sum_q <- sum_q + (err * err) / d_obs
      }
    }
    sig2 <- max(sum_q / max(ne, 1L), 1e-8)
    ll <- -0.5 * sum_logd - 0.5 * ne * log(sig2)
    list(ll = ll, sigma2 = sig2)
  }

  diag_len <- sqrt((bbox[2L] - bbox[1L])^2 + (bbox[4L] - bbox[3L])^2)
  diag_len <- max(diag_len, 1e-8)
  ell_grid <- c(0.04, 0.07, 0.11, 0.17, 0.26, 0.40) * diag_len
  eta_grid <- c(0.06, 0.15, 0.30, 0.60, 1.20, 2.50)

  best_ll <- -Inf
  best_ell <- 0.12 * diag_len
  best_eta <- 0.30
  best_sigma2 <- 1.0

  for (ell in ell_grid) {
    for (eta in eta_grid) {
      ev <- vecchia_ll(ell, eta)
      if (ev$ll > best_ll) {
        best_ll <- ev$ll
        best_ell <- ell
        best_eta <- eta
        best_sigma2 <- ev$sigma2
      }
    }
  }

  # 1-step multiplicative refinement around best (ell, eta)
  ell0 <- best_ell
  eta0 <- best_eta
  mults <- c(0.75, 1.0, 1.33)
  for (me in mults) {
    for (mn in mults) {
      if (me == 1.0 && mn == 1.0) next
      ell <- max(0.015 * diag_len, ell0 * me)
      eta <- max(0.02, eta0 * mn)
      ev <- vecchia_ll(ell, eta)
      if (ev$ll > best_ll) {
        best_ll <- ev$ll
        best_ell <- ell
        best_eta <- eta
        best_sigma2 <- ev$sigma2
      }
    }
  }

  list(ell = best_ell, eta = best_eta, sigma2 = best_sigma2)
}

#' Build Hybrid Sequential Vecchia Cache for Joint Predictive Simulation
#'
#' Precomputes (i) marginal NNGP kriging predictions \code{rhat}, variances
#' \code{d_lat} / \code{d_obs}, and residual-projected design weights
#' \code{v0 = test_Phi - B_tr \%*\% train_Phi}, and (ii) hybrid sequential
#' Vecchia conditioning coefficients \code{c_te} and conditional innovation
#' variances \code{d_seq} over a deterministic coordinate ordering
#' \code{order(test_coords[, 1] + 0.37 * test_coords[, 2])}.
#'
#' @param train_coords Numeric \eqn{n_{\mathrm{tr}} \times 2} training coordinates.
#' @param train_resid Numeric vector of coarse training residuals.
#' @param train_Phi Numeric \eqn{n_{\mathrm{tr}} \times p} training coarse design matrix.
#' @param test_coords Numeric \eqn{n_{\mathrm{te}} \times 2} test coordinates.
#' @param test_Phi Numeric \eqn{n_{\mathrm{te}} \times p} test coarse design matrix.
#' @param ell Positive Matern-3/2 correlation range parameter.
#' @param eta Non-negative nugget-to-signal variance ratio.
#' @param m_tr Integer number of training nearest neighbors (default \code{16L}).
#' @param m_te Integer number of prior test nearest neighbors in sequential
#'   ordering (default \code{16L}).
#' @return A list containing \code{seq_order} (permutation mapping sequential
#'   index \code{j} to original row index in \code{test_coords}), \code{rhat},
#'   \code{d_lat}, \code{d_obs}, \code{v0} (in original \code{test_coords} row
#'   order), and sequential-order \code{d_seq}, \code{idx_te}, \code{c_te}.
#' @export
build_hybrid_seq_vecchia_cache <- function(train_coords, train_resid, train_Phi,
                                           test_coords, test_Phi, ell, eta,
                                           m_tr = 16L, m_te = 16L) {
  train_coords <- as.matrix(train_coords)
  test_coords <- as.matrix(test_coords)
  train_Phi <- as.matrix(train_Phi)
  test_Phi <- as.matrix(test_Phi)
  train_resid <- as.numeric(train_resid)

  n_tr <- nrow(train_coords)
  n_te <- nrow(test_coords)
  p <- ncol(test_Phi)
  m_tr <- as.integer(m_tr)
  m_te <- as.integer(m_te)

  if (n_te == 0L) {
    return(list(
      seq_order = integer(0L),
      rhat = numeric(0L),
      d_lat = numeric(0L),
      d_obs = numeric(0L),
      v0 = matrix(0.0, nrow = 0L, ncol = p),
      d_seq = numeric(0L),
      idx_te = list(),
      c_te = list()
    ))
  }

  seq_order <- order(test_coords[, 1L] + 0.37 * test_coords[, 2L])
  rhat <- numeric(n_te)
  d_lat <- numeric(n_te)
  d_obs <- numeric(n_te)
  v0 <- matrix(0.0, nrow = n_te, ncol = p)
  d_seq <- numeric(n_te)
  idx_te <- vector("list", n_te)
  c_te <- vector("list", n_te)

  test_seq_coords <- test_coords[seq_order, , drop = FALSE]

  for (j in seq_len(n_te)) {
    orig_j <- seq_order[j]
    q_pt <- test_coords[orig_j, ]

    # 1. Marginal kriging on ktr nearest training points (nugget eta + 1e-6)
    nbr_tr <- find_knn_2d(train_coords, q_pt, m_tr)
    ktr <- length(nbr_tr)
    if (ktr == 0L) {
      rhat[orig_j] <- 0.0
      d_lat[orig_j] <- 1.0
      d_obs[orig_j] <- 1.0 + eta
      v0[orig_j, ] <- test_Phi[orig_j, ]
    } else {
      kp_tr <- nngp_krige_point(q_pt, nbr_tr, train_coords, train_resid, ell, eta)
      b_tr <- kp_tr$bvec
      rhat[orig_j] <- kp_tr$mean_res
      d_lat[orig_j] <- kp_tr$d_lat
      d_obs[orig_j] <- kp_tr$d_obs
      v0[orig_j, ] <- test_Phi[orig_j, ] -
        as.numeric(crossprod(b_tr, train_Phi[nbr_tr, , drop = FALSE]))
    }

    # 2. Hybrid sequential conditioning on ktr training NNs + kte prior test NNs
    kte <- if (j > 1L && m_te > 0L) min(m_te, j - 1L) else 0L
    if (kte == 0L) {
      d_seq[j] <- d_lat[orig_j]
      idx_te[[j]] <- integer(0L)
      c_te[[j]] <- numeric(0L)
    } else {
      nbr_te_seq <- find_knn_2d(test_seq_coords, q_pt, kte, max_idx = j - 1L)
      kte <- length(nbr_te_seq)
      idx_te[[j]] <- nbr_te_seq

      comb_pts <- rbind(
        if (ktr > 0L) train_coords[nbr_tr, , drop = FALSE] else matrix(0.0, nrow = 0L, ncol = 2L),
        test_seq_coords[nbr_te_seq, , drop = FALSE]
      )
      m_tot <- ktr + kte
      d0_h <- sqrt((comb_pts[, 1L] - q_pt[1L])^2 + (comb_pts[, 2L] - q_pt[2L])^2)
      k0_h <- matern32_corr(d0_h, ell)

      dx_h <- outer(comb_pts[, 1L], comb_pts[, 1L], "-")
      dy_h <- outer(comb_pts[, 2L], comb_pts[, 2L], "-")
      A_h <- matern32_corr(sqrt(dx_h * dx_h + dy_h * dy_h), ell)
      nug_vec <- c(rep(eta + 1e-6, ktr), rep(1e-6, kte))
      diag(A_h) <- diag(A_h) + nug_vec

      R_h <- tryCatch(chol(A_h), error = function(e) NULL)
      if (is.null(R_h)) {
        diag(A_h) <- diag(A_h) + 1e-4
        R_h <- chol(A_h)
      }
      y_h <- backsolve(R_h, k0_h, transpose = TRUE)
      b_h <- backsolve(R_h, y_h)

      d_seq[j] <- max(1.0 - sum(b_h * k0_h), 1e-5)
      c_te[[j]] <- b_h[(ktr + 1L):m_tot]
    }
  }

  list(
    seq_order = seq_order,
    rhat = rhat,
    d_lat = d_lat,
    d_obs = d_obs,
    v0 = v0,
    d_seq = d_seq,
    idx_te = idx_te,
    c_te = c_te
  )
}

#' Weighted Empirical Quantile / Comonotonic Inverse CDF Helper
#'
#' Computes weighted empirical quantiles at probability levels \code{probs}
#' using exact step-function inversion of the normalized weighted empirical CDF.
#'
#' @param vals Numeric vector of sample values.
#' @param weights Numeric vector of non-negative weights (same length as \code{vals}).
#' @param probs Numeric vector of probabilities in \eqn{[0, 1]}.
#' @return Numeric vector of weighted quantiles of length \code{length(probs)}.
#' @export
weighted_empirical_quantile <- function(vals, weights, probs) {
  n <- length(vals)
  if (n == 0L) return(rep(0.0, length(probs)))
  ord <- order(vals)
  v_sorted <- vals[ord]
  w_sorted <- pmax(weights[ord], 0.0)
  w_sum <- sum(w_sorted)
  if (w_sum <= 0.0) {
    cdf <- seq_len(n) / n
  } else {
    cdf <- cumsum(w_sorted) / w_sum
  }
  idx <- findInterval(probs, cdf, left.open = TRUE) + 1L
  idx <- pmin(pmax(idx, 1L), n)
  v_sorted[idx]
}
