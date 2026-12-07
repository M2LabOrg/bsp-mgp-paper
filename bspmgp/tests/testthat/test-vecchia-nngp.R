test_that("matern32_corr and find_knn_2d satisfy basic mathematical properties", {
  d <- c(0.0, 0.1, 0.5, 2.0)
  c_val <- matern32_corr(d, ell = 0.2)
  expect_equal(c_val[1L], 1.0, tolerance = 1e-12)
  expect_true(all(diff(c_val) < 0.0))
  expect_true(all(c_val > 0.0))

  pts <- cbind(c(0.0, 0.1, 0.3, 0.8), c(0.0, 0.0, 0.0, 0.0))
  nbrs <- find_knn_2d(pts, c(0.05, 0.0), m = 2L)
  expect_equal(nbrs, c(1L, 2L))
  nbrs_excl <- find_knn_2d(pts, c(0.05, 0.0), m = 2L, exclude_idx = 1L)
  expect_equal(nbrs_excl, c(2L, 3L))
  nbrs_pref <- find_knn_2d(pts, c(0.5, 0.0), m = 2L, max_idx = 2L)
  expect_equal(nbrs_pref, c(2L, 1L))
})

test_that("estimate_vecchia_params recovers reasonable Matern-3/2 scale and range", {
  set.seed(201)
  n <- 350L
  coords <- cbind(runif(n), runif(n))
  D <- as.matrix(dist(coords))
  ell_true <- 0.16
  sigma_true <- 1.0
  eta_true <- 0.25
  K <- (sigma_true^2) * matern32_corr(D, ell_true)
  diag(K) <- diag(K) + 1e-6
  w <- as.numeric(t(chol(K)) %*% rnorm(n))
  res <- w + rnorm(n, sd = sqrt(eta_true) * sigma_true)

  vp <- estimate_vecchia_params(coords, res, bbox = c(0, 1, 0, 1), m_est = 12L, n_est_max = 350L)
  expect_true(vp$ell > 0.03 && vp$ell < 0.70)
  expect_true(vp$eta >= 0.02 && vp$eta < 1.50)
  expect_true(vp$sigma2 > 0.30 && vp$sigma2 < 2.50)
})

test_that("build_hybrid_seq_vecchia_cache yields positive-definite joint covariance and v0 cancellation", {
  set.seed(202)
  n_tr <- 120L
  n_te <- 25L
  bbox <- c(0.0, 1.0, 0.0, 1.0)
  tr_coords <- cbind(runif(n_tr), runif(n_tr))
  te_coords <- cbind(runif(n_te), runif(n_te))
  x_tr <- cbind(rnorm(n_tr))
  x_te <- cbind(rnorm(n_te))

  Phi_tr <- build_wendland_design(tr_coords, bbox, n_knots_1d = 2L, X_cov = x_tr)
  Phi_te <- build_wendland_design(te_coords, bbox, n_knots_1d = 2L, X_cov = x_te)
  resid_tr <- rnorm(n_tr, sd = 0.5)

  cache <- build_hybrid_seq_vecchia_cache(
    train_coords = tr_coords,
    train_resid = resid_tr,
    train_Phi = Phi_tr,
    test_coords = te_coords,
    test_Phi = Phi_te,
    ell = 0.25,
    eta = 0.15,
    m_tr = 16L,
    m_te = 16L
  )

  expect_equal(length(cache$seq_order), n_te)
  expect_equal(sort(cache$seq_order), seq_len(n_te))
  expect_true(all(cache$d_lat >= 1e-5))
  expect_true(all(cache$d_seq >= 1e-5))
  expect_equal(cache$d_obs, cache$d_lat + 0.15, tolerance = 1e-12)

  # Reconstruct implied joint sequential covariance Sigma_seq = (I - C)^(-1) D (I - C)^(-T)
  C_mat <- matrix(0.0, nrow = n_te, ncol = n_te)
  for (j in seq_len(n_te)) {
    if (length(cache$idx_te[[j]]) > 0L) {
      C_mat[j, cache$idx_te[[j]]] <- cache$c_te[[j]]
    }
  }
  L_inv <- solve(diag(n_te) - C_mat)
  Sigma_seq <- L_inv %*% diag(cache$d_seq, n_te, n_te) %*% t(L_inv)
  eigs <- eigen(0.5 * (Sigma_seq + t(Sigma_seq)), symmetric = TRUE, only.values = TRUE)$values
  expect_true(all(eigs > 0.0))

  # v0 cancellation: smooth constant/spatial trend columns shrink strongly,
  # whereas independent covariate column retains substantial norm
  v0_const_norm <- sqrt(mean(cache$v0[, 1L]^2))
  v0_cov_norm <- sqrt(mean(cache$v0[, ncol(Phi_te)]^2))
  expect_true(v0_const_norm < 0.15)
  expect_true(v0_cov_norm > 0.50)
})
