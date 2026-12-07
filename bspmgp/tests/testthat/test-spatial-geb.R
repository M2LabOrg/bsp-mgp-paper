test_that("compute_boundary_cliff_stats returns small s_cliff on smooth nonlinear field", {
  set.seed(101)
  n <- 600L
  coords <- cbind(runif(n), runif(n))
  # Smooth sinusoidal variation along both axes (no discontinuity at s1 = 0.5)
  y <- 1.2 + 0.8 * sin(2.0 * pi * coords[, 2L]) +
    0.5 * cos(2.0 * pi * coords[, 1L]) + rnorm(n, sd = 0.25)

  res <- compute_boundary_cliff_stats(
    coords_norm = coords,
    y = y,
    split_dim = 1L,
    split_val = 0.5,
    h_halo = 0.08
  )
  expect_true(is.finite(res$s_cliff))
  expect_true(res$s_cliff >= 0.0 && res$s_cliff < 0.35)
  expect_true(res$p_cliff_bch > 0.02)
  expect_equal(res$h_eff, 0.08 * (1.0 - res$s_cliff), tolerance = 1e-12)
  expect_false("p_cliff" %in% names(res))
})

test_that("compute_boundary_cliff_stats detects sharp constant cliff near s_cliff = 1", {
  set.seed(102)
  n <- 600L
  coords <- cbind(runif(n), runif(n))
  y <- ifelse(coords[, 1L] <= 0.5, 2.5, -2.0) +
    0.6 * sin(2.0 * pi * coords[, 2L]) + rnorm(n, sd = 0.25)

  res <- compute_boundary_cliff_stats(
    coords_norm = coords,
    y = y,
    split_dim = 1L,
    split_val = 0.5,
    h_halo = 0.08
  )
  expect_true(res$s_cliff > 0.90)
  expect_true(res$p_cliff_bch < 1e-3)
  expect_true(res$h_eff < 0.01)
  expect_equal(res$q_seg, 2L)
})

test_that("compute_boundary_cliff_stats detects sign-changing cliff via q_seg = 2", {
  set.seed(103)
  n <- 800L
  coords <- cbind(runif(n), runif(n))
  # Sign-changing jump across s1 = 0.5: -3.0 on lower half, +3.0 on upper half
  jump <- ifelse(coords[, 2L] <= 0.5, -3.0, 3.0)
  y <- ifelse(coords[, 1L] > 0.5, jump, 0.0) + rnorm(n, sd = 0.25)

  res_q2 <- compute_boundary_cliff_stats(
    coords_norm = coords, y = y, split_dim = 1L, split_val = 0.5,
    h_halo = 0.08, q_seg = 2L
  )
  res_q1 <- compute_boundary_cliff_stats(
    coords_norm = coords, y = y, split_dim = 1L, split_val = 0.5,
    h_halo = 0.08, q_seg = 1L
  )
  expect_equal(res_q2$q_seg, 2L)
  expect_true(res_q2$s_cliff > 0.85)
  expect_true(res_q2$s_cliff > res_q1$s_cliff)
})

test_that("compute_boundary_cliff_stats handles covariate-confounded cliff with X_cov", {
  set.seed(104)
  n <- 800L
  coords <- cbind(runif(n), runif(n))
  # Covariate jumps negatively across s1 = 0.5, masking a raw-y jump if omitted
  x_cov <- cbind(ifelse(coords[, 1L] > 0.5, -3.0, 0.0) + rnorm(n, sd = 0.2))
  # True spatial jump is +3.0, cancelled in marginal y by +1.0 * x_cov
  y <- ifelse(coords[, 1L] > 0.5, 3.0, 0.0) + 1.0 * x_cov[, 1L] + rnorm(n, sd = 0.2)

  res_cov <- compute_boundary_cliff_stats(
    coords_norm = coords, y = y, split_dim = 1L, split_val = 0.5,
    h_halo = 0.08, X_cov = x_cov
  )
  res_nocov <- compute_boundary_cliff_stats(
    coords_norm = coords, y = y, split_dim = 1L, split_val = 0.5,
    h_halo = 0.08, X_cov = NULL
  )
  expect_true(res_cov$s_cliff > 0.85)
  expect_true(res_nocov$s_cliff < 0.20)
})

test_that("smooth_quintic_step and geb_leaf_weights satisfy C2 smoothness and partition of unity", {
  u <- seq(-1.5, 1.5, length.out = 61L)
  s <- smooth_quintic_step(u)
  expect_true(all(s >= 0.0 & s <= 1.0))
  expect_equal(s[u <= -1.0], rep(0.0, sum(u <= -1.0)), tolerance = 1e-12)
  expect_equal(s[u >= 1.0], rep(1.0, sum(u >= 1.0)), tolerance = 1e-12)
  expect_equal(s + smooth_quintic_step(-u), rep(1.0, length(u)), tolerance = 1e-12)

  set.seed(105)
  n <- 400L
  coords <- cbind(runif(n), runif(n))
  # Continuous piecewise-linear kink at s1 = 0.5: large NIG split gain, no jump discontinuity
  y <- 8.0 * abs(coords[, 1L] - 0.5) + rnorm(n, sd = 0.25)
  tree <- fit_spatial_geb(
    coords, y, min_leaf = 60L, min_leaf_frac = 0.05,
    max_depth = 2L, h_halo = 0.08
  )
  expect_true(length(tree$splits) >= 1L)
  expect_true(tree$n_leaves >= 2L)
  expect_false(isTRUE(tree$root$is_leaf))
  expect_true(is.finite(tree$root$halo_eff) && tree$root$halo_eff > 1e-4)

  # Query point strictly inside the root split's halo receives strictly interior weights summing to 1
  pt_halo <- matrix(c(0.5, 0.5), nrow = 1L)
  pt_halo[1L, tree$root$dim] <- tree$root$cut + 0.25 * tree$root$halo_eff
  lw_pt <- geb_leaf_weights(tree, pt_halo, enable_halo = TRUE)
  expect_true(length(lw_pt[[1L]]$leaf_id) >= 2L)
  expect_true(all(lw_pt[[1L]]$weight > 0.0 & lw_pt[[1L]]$weight < 1.0))
  expect_equal(sum(lw_pt[[1L]]$weight), 1.0, tolerance = 1e-12)

  qpts <- cbind(seq(0.05, 0.95, length.out = 25L), seq(0.05, 0.95, length.out = 25L))
  lw <- geb_leaf_weights(tree, qpts, enable_halo = TRUE)
  sums <- vapply(lw, function(el) sum(el$weight), numeric(1L))
  expect_equal(sums, rep(1.0, nrow(qpts)), tolerance = 1e-12)

  # Numeric zero-bandwidth guard (< 1e-10) behaves as hard split without NaN
  tree_hard <- tree
  tree_hard$root$halo_eff <- 1e-12
  lw_h <- geb_leaf_weights(tree_hard, qpts, enable_halo = TRUE)
  sums_h <- vapply(lw_h, function(el) sum(el$weight), numeric(1L))
  expect_equal(sums_h, rep(1.0, nrow(qpts)), tolerance = 1e-12)
  expect_true(all(!is.nan(unlist(lapply(lw_h, `[[`, "weight")))))
})

test_that("fit_spatial_geb and fit_bsp_mgp warn when coordinate range exceeds 10", {
  set.seed(106)
  n <- 120L
  coords_big <- cbind(runif(n, 0.0, 100.0), runif(n, 0.0, 100.0))
  y <- rnorm(n)
  expect_warning(
    fit_spatial_geb(coords_big, y, min_leaf = 40L, max_depth = 1L),
    "unit square"
  )
  expect_warning(
    fit_bsp_mgp(coords_big, y, partition = FALSE, B = 10L, n_knots_1d = 2L, m_nn = 6L),
    "unit square"
  )
})

test_that("build_wendland_design places a single knot at 0.5 when n_knots_1d = 1L", {
  bbox <- c(0.0, 1.0, 0.0, 1.0)
  pts <- rbind(c(0.5, 0.5), c(0.25, 0.5), c(0.75, 0.5))
  Phi <- build_wendland_design(pts, bbox, n_knots_1d = 1L)
  expect_equal(ncol(Phi), 4L)
  expect_equal(Phi[1L, 4L], 1.0, tolerance = 1e-12)
  expect_equal(Phi[2L, 4L], Phi[3L, 4L], tolerance = 1e-12)
})
