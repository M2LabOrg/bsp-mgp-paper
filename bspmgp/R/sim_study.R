#' Compute Empirical Continuous Ranked Probability Score (CRPS)
#'
#' Evaluates the exact vectorized \eqn{O(B \log B)} empirical CRPS averaged
#' across \eqn{m} test observations from a \eqn{B \times m} matrix of
#' predictive draws:
#' \deqn{\mathrm{CRPS}(F_j, y_j) = \frac{1}{B} \sum_{b=1}^B |v_{b,j} - y_j| -
#'   \frac{1}{B^2} \sum_{b=1}^B (2b - B - 1) v_{(b), j}.}
#'
#' @param draws_mat Numeric \eqn{B \times m} matrix of predictive draws.
#' @param y_obs Numeric vector of observed test values of length \eqn{m}.
#' @return Mean CRPS across the \eqn{m} test observations (or numeric vector
#'   if \code{draws_mat} has 1 column).
#' @export
compute_crps_draws <- function(draws_mat, y_obs) {
  draws_mat <- as.matrix(draws_mat)
  B <- nrow(draws_mat)
  m <- ncol(draws_mat)
  if (B == 0L || m == 0L) return(0.0)
  y_obs <- as.numeric(y_obs)
  wt <- 2.0 * seq_len(B) - B - 1.0
  inv_b2 <- 1.0 / (as.numeric(B) * as.numeric(B))
  crps_vec <- numeric(m)
  for (j in seq_len(m)) {
    v <- sort(draws_mat[, j])
    term1 <- mean(abs(v - y_obs[j]))
    term2 <- sum(wt * v) * inv_b2
    crps_vec[j] <- term1 - term2
  }
  mean(crps_vec)
}

#' Compute Mean Winkler Interval Score
#'
#' Evaluates the strictly proper Winkler (1972) / Gneiting-Raftery (2007)
#' interval score for \eqn{(1 - \alpha)} central prediction intervals
#' \code{[lo, hi]} against target values \code{y}:
#' \deqn{S_\alpha(l, u; y) = (u - l) + \frac{2}{\alpha}(l - y)\mathbf{1}\{y < l\}
#'   + \frac{2}{\alpha}(y - u)\mathbf{1}\{y > u\}.}
#'
#' @param y Numeric vector of true target values.
#' @param lo Numeric vector of lower interval bounds.
#' @param hi Numeric vector of upper interval bounds.
#' @param alpha Nominal miscoverage level in \eqn{(0, 1)} (default \code{0.05}).
#' @return Mean Winkler interval score across all entries of \code{y}.
#' @export
compute_winkler_score <- function(y, lo, hi, alpha = 0.05) {
  y <- as.numeric(y)
  lo <- as.numeric(lo)
  hi <- as.numeric(hi)
  pen_scale <- 2.0 / alpha
  scores <- (hi - lo) +
    pen_scale * pmax(lo - y, 0.0) +
    pen_scale * pmax(y - hi, 0.0)
  mean(scores)
}

#' Evaluate Extreme-Tail Calibration, Miscoverage Asymmetry, and CRPS
#'
#' Computes 95\% predictive observation coverage, lower/upper 2.5\% tail
#' miscoverage asymmetry (\code{miss_lo25}, \code{miss_hi25}, \code{tail_asym}),
#' empirical and predicted exceedance probabilities, Brier scores, and pinball
#' losses at the 95th, 98th, and 99th empirical test percentiles (using Weibull
#' type-6 quantiles), plus CRPS.
#'
#' @param y_draws Numeric \eqn{B \times m} matrix of predictive observation draws.
#' @param y_obs Numeric vector of held-out observations of length \eqn{m}.
#' @return Named list with elements \code{y_cov95}, \code{miss_lo25},
#'   \code{miss_hi25}, \code{tail_asym}, \code{exc95_emp}, \code{exc95_pred},
#'   \code{brier95}, \code{pinball95}, \code{exc98_emp}, \code{exc98_pred},
#'   \code{brier98}, \code{pinball98}, \code{exc99_emp}, \code{exc99_pred},
#'   \code{brier99}, \code{pinball99}, and \code{crps}.
#' @export
eval_tail_asymmetry <- function(y_draws, y_obs) {
  y_draws <- as.matrix(y_draws)
  y_obs <- as.numeric(y_obs)

  q025 <- apply(y_draws, 2L, stats::quantile, probs = 0.025, names = FALSE, type = 6L)
  q975 <- apply(y_draws, 2L, stats::quantile, probs = 0.975, names = FALSE, type = 6L)
  miss_lo25 <- mean(y_obs < q025)
  miss_hi25 <- mean(y_obs > q975)
  y_cov95 <- mean(y_obs >= q025 & y_obs <= q975)
  tail_asym <- abs(miss_hi25 - miss_lo25)

  eval_q_level <- function(prob) {
    thr <- as.numeric(stats::quantile(y_obs, probs = prob, names = FALSE, type = 6L))
    ind <- as.numeric(y_obs > thr)
    p_pred <- colMeans(y_draws > thr)
    yq <- apply(y_draws, 2L, stats::quantile, probs = prob, names = FALSE, type = 6L)
    err <- y_obs - yq
    pinball <- mean(ifelse(err >= 0.0, prob * err, (prob - 1.0) * err))
    list(
      emp = mean(ind),
      pred = mean(p_pred),
      brier = mean((p_pred - ind)^2),
      pinball = pinball
    )
  }

  r95 <- eval_q_level(0.95)
  r98 <- eval_q_level(0.98)
  r99 <- eval_q_level(0.99)
  crps_val <- compute_crps_draws(y_draws, y_obs)

  list(
    y_cov95 = y_cov95,
    miss_lo25 = miss_lo25,
    miss_hi25 = miss_hi25,
    tail_asym = tail_asym,
    exc95_emp = r95$emp,
    exc95_pred = r95$pred,
    brier95 = r95$brier,
    pinball95 = r95$pinball,
    exc98_emp = r98$emp,
    exc98_pred = r98$pred,
    brier98 = r98$brier,
    pinball98 = r98$pinball,
    exc99_emp = r99$emp,
    exc99_pred = r99$pred,
    brier99 = r99$brier,
    pinball99 = r99$pinball,
    crps = crps_val
  )
}
