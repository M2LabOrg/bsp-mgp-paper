test_that("fit_rls_mgp_cell uses T_mgp=0L, n_blocks_1d=6L, df_scale, and 1e-4 covariate ridge", {
  set.seed(301)
  n <- 300L
  coords <- cbind(runif(n), runif(n))
  bbox <- c(0.0, 1.0, 0.0, 1.0)
  X_cov <- cbind(rnorm(n), rnorm(n))
  y <- 1.0 + 0.8 * X_cov[, 1L] - 0.6 * X_cov[, 2L] + rnorm(n, sd = 0.4)

  cf <- fit_rls_mgp_cell(
    coords = coords, y = y, bbox = bbox, X_cov = X_cov,
    B = 40L, n_knots_1d = 2L, use_nngp = TRUE, m_nn = 8L
  )
  expect_equal(cf$T_mgp, 0L)
  expect_true(cf$M_act >= 25L && cf$M_act <= 36L)
  expect_true(cf$df_scale >= 1.0)
  expect_true(cf$p_eff > 0.0 && cf$p_eff < cf$p)

  # Verify exact penalty alignment: 1e-6 intercept, 1e-2 spatial, 1e-4 covariates
  Phi <- build_wendland_design(coords, bbox, n_knots_1d = 2L, X_cov = X_cov)
  p <- ncol(Phi)
  pen <- c(1e-6, rep(1e-2, p - 3L), 1e-4, 1e-4)
  beta_expected <- as.numeric(solve(crossprod(Phi) + diag(pen), crossprod(Phi, y)))
  expect_equal(cf$beta_hat, beta_expected, tolerance = 1e-10)
})

test_that("predict_bsp_mgp joint sequential draws differ cleanly from m_te=0 independent draws", {
  set.seed(302)
  n <- 320L
  coords <- cbind(runif(n), runif(n))
  D <- as.matrix(dist(coords))
  K <- 0.8 * matern32_corr(D, 0.20)
  diag(K) <- diag(K) + 1e-6
  w <- as.numeric(t(chol(K)) %*% rnorm(n))
  y <- 1.0 + 0.5 * coords[, 1L] + w + rnorm(n, sd = 0.3)

  fit <- fit_bsp_mgp(
    coords, y, partition = FALSE,
    B = 80L, n_knots_1d = 2L, min_leaf = 80L, m_nn = 12L
  )
  expect_equal(fit$T_mgp, 0L)
  expect_equal(fit$n_blocks_1d, 6L)

  # Localized query cluster where joint sequential spatial correlation boosts areal SD
  g1 <- seq(0.42, 0.58, length.out = 6L)
  test_pts <- as.matrix(expand.grid(s1 = g1, s2 = g1))

  set.seed(999)
  pred_joint <- predict_bsp_mgp(fit, test_pts, m_te = 16L)
  set.seed(999)
  pred_indep <- predict_bsp_mgp(fit, test_pts, m_te = 0L)

  ar_joint <- areal_summary(pred_joint)
  ar_indep <- areal_summary(pred_indep)
  expect_true(ar_joint$f_sd > ar_indep$f_sd)
  expect_equal(pred_joint$mean, pred_indep$mean, tolerance = 1e-12)
  expect_true(all(pred_joint$upper95 > pred_joint$lower95))
  expect_true(all(pred_joint$y_upper95 > pred_joint$y_lower95))
})

test_that("compute_winkler_score and optional T_mgp > 0 RLS ablation behave properly", {
  y <- c(1.0, 2.5, -0.5)
  lo <- c(0.0, 1.0, 0.0)
  hi <- c(2.0, 2.0, 1.0)
  # Penalties at alpha=0.05 (2/alpha = 40): 0, 40*(2.5-2.0)=20, 40*(0 - -0.5)=20
  # Widths: 2, 1, 1 -> total scores: 2, 21, 21 -> mean = 44/3
  expect_equal(compute_winkler_score(y, lo, hi, alpha = 0.05), 44.0 / 3.0, tolerance = 1e-12)

  set.seed(303)
  n <- 240L
  coords <- cbind(runif(n), runif(n))
  y_sim <- 1.0 + coords[, 1L] + rnorm(n, sd = 0.4)
  fit_ablate <- fit_bsp_mgp(
    coords, y_sim, partition = FALSE,
    B = 30L, T_mgp = 200L, n_knots_1d = 2L,
    n_blocks_1d = 6L, m_nn = 8L
  )
  expect_equal(fit_ablate$T_mgp, 200L)
  pred_ablate <- predict_bsp_mgp(fit_ablate, coords[1:10, , drop = FALSE], m_te = 8L)
  expect_equal(dim(pred_ablate$f_draws), c(30L, 10L))
  expect_true(all(is.finite(pred_ablate$f_draws)))
})
