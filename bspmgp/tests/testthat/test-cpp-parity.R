test_that("R implementation matches C++ parity fixture within strict tolerances", {
  data_path <- system.file("extdata", "cpp_parity_data.csv", package = "bspmgp")
  fix_path <- system.file("extdata", "cpp_parity_fixture.csv", package = "bspmgp")
  if (data_path == "" || fix_path == "") {
    skip("C++ parity fixture CSVs not present in inst/extdata; generated in CI.")
  }

  dat <- utils::read.csv(data_path)
  fix_df <- utils::read.csv(fix_path)

  get_fix <- function(sec, key, idx = 0L) {
    m <- fix_df$section == sec & fix_df$key == key & fix_df$index == idx
    stopifnot(sum(m) == 1L)
    fix_df$value[m]
  }

  tr_mask <- dat$split == "train"
  te_mask <- dat$split == "test"
  tr_coords <- as.matrix(dat[tr_mask, c("s1", "s2")])
  te_coords <- as.matrix(dat[te_mask, c("s1", "s2")])
  tr_y <- dat$y[tr_mask]
  cov_cols <- grep("^x", names(dat), value = TRUE)
  tr_X <- if (length(cov_cols) > 0L) as.matrix(dat[tr_mask, cov_cols, drop = FALSE]) else NULL
  te_X <- if (length(cov_cols) > 0L) as.matrix(dat[te_mask, cov_cols, drop = FALSE]) else NULL

  # 1. Deterministic BCH boundary cliff stats at fixed split (dim = 1, cut = 0.5)
  cs <- compute_boundary_cliff_stats(
    coords_norm = tr_coords,
    y = tr_y,
    split_dim = 1L,
    split_val = 0.5,
    h_halo = 0.08,
    X_cov = tr_X
  )
  expect_equal(cs$q_seg, as.integer(get_fix("cliff_stats", "q_use", 0L)))
  expect_equal(cs$G, as.integer(get_fix("cliff_stats", "G", 0L)))
  expect_equal(cs$delta[1L], get_fix("cliff_stats", "delta_1", 0L), tolerance = 1e-7)
  expect_equal(cs$delta[2L], get_fix("cliff_stats", "delta_2", 0L), tolerance = 1e-7)
  expect_equal(cs$T2[1L], get_fix("cliff_stats", "t2_1", 0L), tolerance = 1e-6)
  expect_equal(cs$T2[2L], get_fix("cliff_stats", "t2_2", 0L), tolerance = 1e-6)
  expect_equal(cs$p_cliff_bch, get_fix("cliff_stats", "p_cliff_bch", 0L), tolerance = 1e-7)
  expect_equal(cs$s_cliff, get_fix("cliff_stats", "s_cliff", 0L), tolerance = 1e-7)
  expect_equal(cs$h_eff, get_fix("cliff_stats", "h_eff", 0L), tolerance = 1e-7)

  # 1b. Narrow perpendicular span inside full [0, 1]^2 node bbox
  nar_idx <- which(tr_coords[, 2L] >= 0.15 & tr_coords[, 2L] <= 0.72)
  cs_nar <- compute_boundary_cliff_stats(
    coords_norm = tr_coords[nar_idx, , drop = FALSE],
    y = tr_y[nar_idx],
    split_dim = 1L,
    split_val = 0.5,
    h_halo = 0.08,
    X_cov = tr_X[nar_idx, , drop = FALSE]
  )
  expect_equal(cs_nar$q_seg, as.integer(get_fix("cliff_stats_narrow_perp", "q_use", 0L)))
  expect_equal(cs_nar$G, as.integer(get_fix("cliff_stats_narrow_perp", "G", 0L)))
  expect_equal(cs_nar$delta[1L], get_fix("cliff_stats_narrow_perp", "delta_1", 0L), tolerance = 1e-7)
  if (cs_nar$q_seg >= 2L) {
    expect_equal(cs_nar$delta[2L], get_fix("cliff_stats_narrow_perp", "delta_2", 0L), tolerance = 1e-7)
    expect_equal(cs_nar$T2[2L], get_fix("cliff_stats_narrow_perp", "t2_2", 0L), tolerance = 1e-6)
  }
  expect_equal(cs_nar$T2[1L], get_fix("cliff_stats_narrow_perp", "t2_1", 0L), tolerance = 1e-6)
  expect_equal(cs_nar$p_cliff_bch, get_fix("cliff_stats_narrow_perp", "p_cliff_bch", 0L), tolerance = 1e-7)
  expect_equal(cs_nar$s_cliff, get_fix("cliff_stats_narrow_perp", "s_cliff", 0L), tolerance = 1e-7)

  # 1c. Small strip (n_s = 20 + d_cov = 21) triggers q_use = 2 -> 1 fallback
  in_strip <- which(abs(tr_coords[, 1L] - 0.5) <= 0.08)
  strip_l <- in_strip[tr_coords[in_strip, 1L] <= 0.5]
  strip_r <- in_strip[tr_coords[in_strip, 1L] > 0.5]
  sm_idx <- c(strip_l[seq_len(min(10L, length(strip_l)))],
              strip_r[seq_len(min(11L, length(strip_r)))])
  cs_sm <- compute_boundary_cliff_stats(
    coords_norm = tr_coords[sm_idx, , drop = FALSE],
    y = tr_y[sm_idx],
    split_dim = 1L,
    split_val = 0.5,
    h_halo = 0.08,
    X_cov = tr_X[sm_idx, , drop = FALSE]
  )
  expect_equal(cs_sm$q_seg, 1L)
  expect_equal(cs_sm$q_seg, as.integer(get_fix("cliff_stats_small_strip", "q_use", 0L)))
  expect_equal(cs_sm$G, as.integer(get_fix("cliff_stats_small_strip", "G", 0L)))
  expect_equal(cs_sm$delta[1L], get_fix("cliff_stats_small_strip", "delta_1", 0L), tolerance = 1e-7)
  expect_equal(cs_sm$T2[1L], get_fix("cliff_stats_small_strip", "t2_1", 0L), tolerance = 1e-6)
  expect_equal(cs_sm$p_cliff_bch, get_fix("cliff_stats_small_strip", "p_cliff_bch", 0L), tolerance = 1e-7)
  expect_equal(cs_sm$s_cliff, get_fix("cliff_stats_small_strip", "s_cliff", 0L), tolerance = 1e-7)

  # 2. Deterministic GEB tree & local cell parameters
  set.seed(20261208L)
  fit <- fit_bsp_mgp(
    coords = tr_coords,
    y = tr_y,
    X_cov = tr_X,
    partition = TRUE,
    B = 200L,
    T_mgp = 0L,
    n_knots_1d = 3L,
    lambda = 1e-2,
    bagging = "spatial_block",
    n_blocks_1d = 6L,
    min_leaf = 100L,
    min_leaf_frac = 0.05,
    max_depth = 3L,
    use_nngp = TRUE,
    m_nn = 16L,
    h_halo = 0.08,
    enable_halo = TRUE
  )
  expect_equal(fit$tree$n_leaves, as.integer(get_fix("geb_tree", "n_leaves", 0L)))
  s1 <- fit$tree$splits[[1L]]
  expect_equal(s1$dim, as.integer(get_fix("geb_tree", "split_dim", 1L)))
  expect_equal(s1$cut, get_fix("geb_tree", "split_cut", 1L), tolerance = 1e-7)
  expect_equal(s1$gain, get_fix("geb_tree", "split_gain", 1L), tolerance = 1e-6)
  expect_equal(s1$s_cliff, get_fix("geb_tree", "split_s_cliff", 1L), tolerance = 1e-7)
  expect_equal(s1$halo_eff, get_fix("geb_tree", "split_halo_eff", 1L), tolerance = 1e-7)

  for (lf in seq_len(fit$tree$n_leaves)) {
    cl <- fit$cells[[lf]]
    expect_equal(nrow(cl$coords), as.integer(get_fix("local_cell", "n_r", lf)))
    expect_equal(cl$p_eff, get_fix("local_cell", "p_eff", lf), tolerance = 1e-6)
    expect_equal(cl$df_scale, get_fix("local_cell", "df_scale", lf), tolerance = 1e-7)
    expect_equal(cl$vp$ell, get_fix("local_cell", "vp_ell", lf), tolerance = 1e-7)
    expect_equal(cl$vp$eta, get_fix("local_cell", "vp_eta", lf), tolerance = 1e-7)
    expect_equal(cl$vp$sigma2, get_fix("local_cell", "vp_sigma2", lf), tolerance = 1e-6)
    expect_equal(cl$sigma2_loo, get_fix("local_cell", "sigma2_loo", lf), tolerance = 1e-6)
    bkey <- paste0("beta_hat_l", lf)
    for (j in seq_along(cl$beta_hat)) {
      expect_equal(cl$beta_hat[j], get_fix("local_cell", bkey, j), tolerance = 1e-6)
    }
  }

  # 3. Deterministic predictive means, blending weights, and hybrid Vecchia cache parity
  pred <- predict_bsp_mgp(fit, te_coords, new_X_cov = te_X, enable_halo = TRUE, m_te = 16L)
  lw_list <- geb_leaf_weights(fit$tree, te_coords, enable_halo = TRUE)
  w_mat <- matrix(0.0, nrow = nrow(te_coords), ncol = fit$tree$n_leaves)
  for (i in seq_len(nrow(te_coords))) {
    lids <- lw_list[[i]]$leaf_id
    wts <- lw_list[[i]]$weight
    for (k in seq_along(lids)) w_mat[i, lids[k]] <- w_mat[i, lids[k]] + wts[k]
  }
  for (i in seq_len(nrow(te_coords))) {
    expect_equal(pred$mean[i], get_fix("predict_point", "mean_f", i), tolerance = 1e-6)
    expect_equal(w_mat[i, 1L], get_fix("predict_point", "psi_l1", i), tolerance = 1e-7)
    expect_equal(w_mat[i, 2L], get_fix("predict_point", "psi_l2", i), tolerance = 1e-7)
  }

  # Verify leaf-1 and leaf-2 v0 norms and d_lat on test sites with unit weight
  for (lf in seq_len(fit$tree$n_leaves)) {
    active_i <- which(w_mat[, lf] > 0)
    cl <- fit$cells[[lf]]
    Phi_te <- build_wendland_design(
      te_coords[active_i, , drop = FALSE], cl$bbox,
      n_knots_1d = cl$n_knots_1d,
      X_cov = if (is.null(te_X)) NULL else te_X[active_i, , drop = FALSE]
    )
    cache <- build_hybrid_seq_vecchia_cache(
      train_coords = cl$coords,
      train_resid = cl$coarse_res,
      train_Phi = cl$Phi,
      test_coords = te_coords[active_i, , drop = FALSE],
      test_Phi = Phi_te,
      ell = cl$vp$ell,
      eta = cl$vp$eta,
      m_tr = cl$m_nn,
      m_te = 16L
    )
    for (k in seq_along(active_i)) {
      i <- active_i[k]
      if (w_mat[i, lf] > 0.999999) {
        expect_equal(cache$d_lat[k], get_fix("predict_point", "d_lat", i), tolerance = 1e-6)
        expect_equal(cache$d_obs[k], get_fix("predict_point", "d_obs", i), tolerance = 1e-6)
        expect_equal(sqrt(sum(cache$v0[k, ]^2)), get_fix("predict_point", "v0_l2norm", i), tolerance = 1e-6)
      }
    }
  }
})
