// sim_cpp/sbbpp_engine.cpp
// C++17 ADEMP Benchmark & Parity Engine for SB-BPP (M2LabOrg/bsp-mgp-paper)
//
// Strictly implements the default SB-BPP specification (1-to-1 parity with bspmgp v0.4.0):
//   - Stage 1: Spatial GEB (Q=19, J_fine=5, min_leaf=max(100, floor(0.05*n_C)),
//              max_depth=3, c0=1.5, gamma_n = c0*0.5*p_reg*log(n_C), h_halo=0.08)
//              + Sidak BCH cluster-robust cliff score (L_perp=4, q_seg=2, G<=8,
//              exact F_{1, G-1} via continued-fraction betainc, smooth h_eff = h_halo*(1 - s_cliff))
//   - Stage 2: Local Wendland C2 + covariates (ridge 1e-6 / 1e-2 / 1e-4),
//              Vecchia estimation (n_est=min(n_r,400), m_est=12, 6x6+3x3 grid),
//              LOO innovations (n_loo=min(n_r,1200), m=16)
//   - Stage 3: Spatial-Block Bayesian Bootstrap (T_mgp=0, M_1d=6, df_scale),
//              v0-consistent hybrid joint sequential Vecchia (m_tr=16, m_te=16),
//              Gaussian-copula + block-weighted empirical LOO CDF inversion,
//              comonotonic shared (xi, zeta) blended across smooth seams.
//
// Compile:
//   g++ -O3 -march=native -fopenmp -std=c++17 -Wall -Wextra sim_cpp/sbbpp_engine.cpp -o /tmp/sbbpp_engine
// Parity dump:
//   /tmp/sbbpp_engine --dump-parity bspmgp/inst/extdata
// One-replicate CONUS map export:
//   /tmp/sbbpp_engine --export-conus-map
// Run all benchmarks:
//   /tmp/sbbpp_engine

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace bsp2 {

struct Vec2 {
  double x = 0.0;
  double y = 0.0;
};

struct BBox {
  double xmin = 0.0, xmax = 1.0, ymin = 0.0, ymax = 1.0;
};

struct Mat {
  int r = 0, c = 0;
  std::vector<double> a;
  Mat() = default;
  Mat(int rows, int cols, double val = 0.0) : r(rows), c(cols), a(rows * cols, val) {}
  inline double& operator()(int i, int j) { return a[i * c + j]; }
  inline double operator()(int i, int j) const { return a[i * c + j]; }
};

inline double dist2d(const Vec2& a, const Vec2& b) {
  double dx = a.x - b.x;
  double dy = a.y - b.y;
  return std::sqrt(dx * dx + dy * dy);
}

inline double matern32_corr(double d, double ell) {
  double s = 1.7320508075688772 * d / std::max(ell, 1e-12);
  return (1.0 + s) * std::exp(-s);
}

inline double wendland_c2(double r) {
  if (r >= 1.0) return 0.0;
  double pos = 1.0 - r;
  double p2 = pos * pos;
  return p2 * p2 * (4.0 * r + 1.0);
}

inline double smooth_quintic_step(double u) {
  if (u <= -1.0) return 0.0;
  if (u >= 1.0) return 1.0;
  double u3 = u * u * u;
  double u5 = u3 * u * u;
  return 0.5 + (15.0 / 16.0) * u - (5.0 / 8.0) * u3 + (3.0 / 16.0) * u5;
}

inline double norm_cdf(double z) {
  return 0.5 * std::erfc(-z * 0.70710678118654752440);
}

// =========================================================================
// Exact Incomplete Beta I_x(a, b) via Lentz Continued Fraction (< 1e-14 err)
// =========================================================================

double betacf(double a, double b, double x) {
  constexpr int MAXIT = 200;
  constexpr double EPS = 3e-15;
  constexpr double FPMIN = 1e-300;
  double qab = a + b;
  double qap = a + 1.0;
  double qam = a - 1.0;
  double c = 1.0;
  double d = 1.0 - qab * x / qap;
  if (std::abs(d) < FPMIN) d = FPMIN;
  d = 1.0 / d;
  double h = d;
  for (int m = 1; m <= MAXIT; ++m) {
    int m2 = 2 * m;
    double aa = m * (b - m) * x / ((qam + m2) * (a + m2));
    d = 1.0 + aa * d;
    if (std::abs(d) < FPMIN) d = FPMIN;
    c = 1.0 + aa / c;
    if (std::abs(c) < FPMIN) c = FPMIN;
    d = 1.0 / d;
    h *= d * c;
    aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
    d = 1.0 + aa * d;
    if (std::abs(d) < FPMIN) d = FPMIN;
    c = 1.0 + aa / c;
    if (std::abs(c) < FPMIN) c = FPMIN;
    d = 1.0 / d;
    double del = d * c;
    h *= del;
    if (std::abs(del - 1.0) < EPS) break;
  }
  return h;
}

double betainc(double a, double b, double x) {
  if (x <= 0.0) return 0.0;
  if (x >= 1.0) return 1.0;
  double bt = std::exp(std::lgamma(a + b) - std::lgamma(a) - std::lgamma(b) +
                       a * std::log(x) + b * std::log(1.0 - x));
  if (x < (a + 1.0) / (a + b + 2.0)) {
    return bt * betacf(a, b, x) / a;
  } else {
    return 1.0 - bt * betacf(b, a, 1.0 - x) / b;
  }
}

// Survival function P(F_{1, d2} >= t2) = I_x(d2/2, 1/2), x = d2 / (d2 + t2)
inline double f_sf_1_d2(double t2, int d2) {
  if (t2 <= 0.0) return 1.0;
  double df2 = static_cast<double>(std::max(d2, 1));
  double x = df2 / (df2 + t2);
  return betainc(0.5 * df2, 0.5, x);
}

// =========================================================================
// Linear Algebra (General & Zero-Alloc Small Stack Solvers)
// =========================================================================

Mat slice_rows(const Mat& M, const std::vector<int>& idx) {
  if (M.c == 0 || M.r == 0) return Mat(static_cast<int>(idx.size()), M.c, 0.0);
  Mat out(static_cast<int>(idx.size()), M.c, 0.0);
  for (size_t i = 0; i < idx.size(); ++i) {
    int id = idx[i];
    for (int j = 0; j < M.c; ++j) out(static_cast<int>(i), j) = M(id, j);
  }
  return out;
}

bool cholesky(const Mat& A, Mat& L) {
  int n = A.r;
  L = Mat(n, n, 0.0);
  for (int i = 0; i < n; ++i) {
    double* __restrict__ Li = L.a.data() + static_cast<size_t>(i) * n;
    for (int j = 0; j <= i; ++j) {
      const double* __restrict__ Lj = L.a.data() + static_cast<size_t>(j) * n;
      double dot = 0.0;
#ifdef _OPENMP
#pragma omp simd reduction(+:dot)
#endif
      for (int k = 0; k < j; ++k) dot += Li[k] * Lj[k];
      double s = A(i, j) - dot;
      if (i == j) {
        if (s <= 1e-12) return false;
        Li[j] = std::sqrt(s);
      } else {
        Li[j] = s / Lj[j];
      }
    }
  }
  return true;
}

// Fast row-major upper-triangular Cholesky: A -> U where A_orig = U^T U
bool cholesky_upper_inplace(Mat& A) {
  int n = A.r;
  for (int j = 0; j < n; ++j) {
    double diag = A(j, j);
    if (diag <= 1e-12) return false;
    double d = std::sqrt(diag);
    A(j, j) = d;
    double inv_d = 1.0 / d;
    double* __restrict__ Aj = A.a.data() + static_cast<size_t>(j) * n;
#ifdef _OPENMP
#pragma omp simd
#endif
    for (int k = j + 1; k < n; ++k) Aj[k] *= inv_d;
    for (int i = j + 1; i < n; ++i) {
      double Uji = Aj[i];
      double* __restrict__ Ai = A.a.data() + static_cast<size_t>(i) * n;
#ifdef _OPENMP
#pragma omp simd
#endif
      for (int k = i; k < n; ++k) Ai[k] -= Uji * Aj[k];
    }
  }
  return true;
}

std::vector<double> solve_upper_transpose(const Mat& U, const std::vector<double>& b) {
  int n = U.r;
  std::vector<double> y = b;
  double* __restrict__ yp = y.data();
  for (int i = 0; i < n; ++i) {
    const double* __restrict__ Ui = U.a.data() + static_cast<size_t>(i) * n;
    double yi = yp[i] / Ui[i];
    yp[i] = yi;
#ifdef _OPENMP
#pragma omp simd
#endif
    for (int k = i + 1; k < n; ++k) yp[k] -= Ui[k] * yi;
  }
  return y;
}

std::vector<double> solve_upper(const Mat& U, const std::vector<double>& y) {
  int n = U.r;
  std::vector<double> x(n, 0.0);
  const double* __restrict__ xp = x.data();
  for (int i = n - 1; i >= 0; --i) {
    double s = y[i];
    const double* __restrict__ Ui = U.a.data() + static_cast<size_t>(i) * n;
    double dot = 0.0;
#ifdef _OPENMP
#pragma omp simd reduction(+:dot)
#endif
    for (int k = i + 1; k < n; ++k) dot += Ui[k] * xp[k];
    x[i] = (s - dot) / Ui[i];
  }
  return x;
}

std::vector<double> solve_chol_lower(const Mat& L, const std::vector<double>& b) {
  int n = L.r;
  std::vector<double> y(n, 0.0);
  for (int i = 0; i < n; ++i) {
    double s = b[i];
    for (int k = 0; k < i; ++k) s -= L(i, k) * y[k];
    y[i] = s / L(i, i);
  }
  return y;
}

std::vector<double> solve_chol(const Mat& L, const std::vector<double>& b) {
  int n = L.r;
  std::vector<double> y = solve_chol_lower(L, b);
  std::vector<double> x(n, 0.0);
  for (int i = n - 1; i >= 0; --i) {
    double s = y[i];
    for (int k = i + 1; k < n; ++k) s -= L(k, i) * x[k];
    x[i] = s / L(i, i);
  }
  return x;
}

Mat invert_spd(const Mat& A) {
  int n = A.r;
  Mat L;
  if (!cholesky(A, L)) {
    Mat reg = A;
    double jit = 1e-6;
    while (!cholesky(reg, L) && jit < 1.0) {
      for (int i = 0; i < n; ++i) reg(i, i) += jit;
      jit *= 10.0;
    }
  }
  Mat inv(n, n, 0.0);
  std::vector<double> e(n, 0.0);
  for (int j = 0; j < n; ++j) {
    std::fill(e.begin(), e.end(), 0.0);
    e[j] = 1.0;
    auto col = solve_chol(L, e);
    for (int i = 0; i < n; ++i) inv(i, j) = col[i];
  }
  return inv;
}

// Fast stack-memory solver for m <= 36 SPD systems A * x = rhs (A stored in stride m)
template <int MAXM = 36>
inline bool solve_small_spd(int m, double* A, const double* rhs, double* sol) {
  double L[MAXM * MAXM];
  for (int i = 0; i < m; ++i) {
    const double* Ai = A + i * m;
    double* Li = L + i * m;
    for (int j = 0; j <= i; ++j) {
      double s = Ai[j];
      const double* Lj = L + j * m;
      for (int k = 0; k < j; ++k) s -= Li[k] * Lj[k];
      if (i == j) {
        if (s <= 1e-12) return false;
        Li[j] = std::sqrt(s);
      } else {
        Li[j] = s / Lj[j];
      }
    }
  }
  double y[MAXM];
  for (int i = 0; i < m; ++i) {
    double s = rhs[i];
    const double* Li = L + i * m;
    for (int k = 0; k < i; ++k) s -= Li[k] * y[k];
    y[i] = s / Li[i];
  }
  for (int i = m - 1; i >= 0; --i) {
    double s = y[i];
    for (int k = i + 1; k < m; ++k) s -= L[k * m + i] * sol[k];
    sol[i] = s / L[i * m + i];
  }
  return true;
}

template <int MAXM = 36>
inline void solve_small_spd_safe(int m, double* A, const double* rhs, double* sol) {
  if (!solve_small_spd<MAXM>(m, A, rhs, sol)) {
    for (int i = 0; i < m; ++i) A[i * m + i] += 1e-4;
    if (!solve_small_spd<MAXM>(m, A, rhs, sol)) {
      for (int i = 0; i < m; ++i) A[i * m + i] += 1e-2;
      if (!solve_small_spd<MAXM>(m, A, rhs, sol)) {
        // All three attempts failed: return a defined (zero) solution instead of
        // leaving sol uninitialised for the caller to read.
        for (int i = 0; i < m; ++i) sol[i] = 0.0;
      }
    }
  }
}

// =========================================================================
// Fast 2D Uniform Spatial Grid Index for O(1) expected-time m-NN search
// =========================================================================

struct SpatialGrid2D {
  BBox bb;
  int gx = 1, gy = 1;
  double inv_dx = 1.0, inv_dy = 1.0;
  std::vector<Vec2> pts;
  std::vector<std::vector<int>> buckets;

  void build(const std::vector<Vec2>& points, const BBox& box, int target_per_cell = 8) {
    pts = points;
    bb = box;
    int n = static_cast<int>(pts.size());
    double wx = std::max(bb.xmax - bb.xmin, 1e-8);
    double wy = std::max(bb.ymax - bb.ymin, 1e-8);
    double area_cells = std::max(1.0, static_cast<double>(n) / std::max(target_per_cell, 1));
    double aspect = wx / wy;
    gx = std::max(1, static_cast<int>(std::round(std::sqrt(area_cells * aspect))));
    gy = std::max(1, static_cast<int>(std::round(std::sqrt(area_cells / aspect))));
    gx = std::min(gx, 160);
    gy = std::min(gy, 160);
    inv_dx = gx / wx;
    inv_dy = gy / wy;
    buckets.assign(gx * gy, {});
    for (int i = 0; i < n; ++i) {
      int cx = std::min(gx - 1, std::max(0, static_cast<int>((pts[i].x - bb.xmin) * inv_dx)));
      int cy = std::min(gy - 1, std::max(0, static_cast<int>((pts[i].y - bb.ymin) * inv_dy)));
      buckets[cx * gy + cy].push_back(i);
    }
  }

  void knn_into(const Vec2& q, int m, std::vector<int>& out,
                std::vector<std::pair<double, int>>& best,
                int exclude_idx = -1, int max_idx = -1) const {
    out.clear();
    int n = static_cast<int>(pts.size());
    if (n == 0 || m <= 0) return;
    int cx = std::min(gx - 1, std::max(0, static_cast<int>((q.x - bb.xmin) * inv_dx)));
    int cy = std::min(gy - 1, std::max(0, static_cast<int>((q.y - bb.ymin) * inv_dy)));
    double cell_w = std::max(bb.xmax - bb.xmin, 1e-8) / gx;
    double cell_h = std::max(bb.ymax - bb.ymin, 1e-8) / gy;
    double min_cell = std::min(cell_w, cell_h);

    double ox = std::max(0.0, std::max(bb.xmin - q.x, q.x - bb.xmax));
    double oy = std::max(0.0, std::max(bb.ymin - q.y, q.y - bb.ymax));
    double out_dist = std::hypot(ox, oy);

    best.clear();
    int max_ring = std::max(gx, gy);
    for (int ring = 0; ring <= max_ring; ++ring) {
      int x0 = std::max(0, cx - ring), x1 = std::min(gx - 1, cx + ring);
      int y0 = std::max(0, cy - ring), y1 = std::min(gy - 1, cy + ring);
      for (int ix = x0; ix <= x1; ++ix) {
        for (int iy = y0; iy <= y1; ++iy) {
          if (std::max(std::abs(ix - cx), std::abs(iy - cy)) != ring) continue;
          for (int idx : buckets[ix * gy + iy]) {
            if (idx == exclude_idx) continue;
            if (max_idx >= 0 && idx >= max_idx) continue;
            double dx = pts[idx].x - q.x;
            double dy = pts[idx].y - q.y;
            best.push_back({dx * dx + dy * dy, idx});
          }
        }
      }
      if (static_cast<int>(best.size()) >= m) {
        std::nth_element(best.begin(), best.begin() + (m - 1), best.end());
        double r_m = std::sqrt(best[m - 1].first);
        double min_next_ring = std::max(0.0, static_cast<double>(ring) * min_cell - out_dist);
        if (ring >= 1 && r_m <= min_next_ring) break;
      }
    }
    int k = std::min(m, static_cast<int>(best.size()));
    std::partial_sort(best.begin(), best.begin() + k, best.end());
    out.resize(k);
    for (int i = 0; i < k; ++i) out[i] = best[i].second;
  }

  std::vector<int> knn(const Vec2& q, int m, int exclude_idx = -1, int max_idx = -1) const {
    std::vector<int> out;
    std::vector<std::pair<double, int>> best;
    best.reserve(m + 32);
    knn_into(q, m, out, best, exclude_idx, max_idx);
    return out;
  }
};

// =========================================================================
// STAGE 1: Spatial GEB Partitioning + Sidak BCH Cliff Score
// =========================================================================

double nig_marginal_loglik_subset(const std::vector<Vec2>& coords,
                                  const std::vector<double>& y,
                                  const std::vector<int>& idx,
                                  const BBox& bb,
                                  const Mat& X_cov,
                                  double lambda = 1e-2,
                                  double a0 = 1.0,
                                  double b0 = 1.0) {
  int n = static_cast<int>(idx.size());
  int d_cov = X_cov.c;
  int p = 6 + d_cov;
  if (n <= p + 2) return -std::numeric_limits<double>::infinity();

  double dx = std::max(bb.xmax - bb.xmin, 1e-8);
  double dy = std::max(bb.ymax - bb.ymin, 1e-8);
  double inv_hx = 1.0 / (0.5 * dx);
  double inv_hy = 1.0 / (0.5 * dy);
  double mx = 0.5 * (bb.xmin + bb.xmax);
  double my = 0.5 * (bb.ymin + bb.ymax);

  Mat V_inv(p, p, 0.0);
  std::vector<double> Xty(p, 0.0);
  std::vector<double> row(p, 0.0);
  double yty = 0.0;

  for (int i = 0; i < n; ++i) {
    int id = idx[i];
    double yi = y[id];
    yty += yi * yi;
    double u1 = (coords[id].x - mx) * inv_hx;
    double u2 = (coords[id].y - my) * inv_hy;
    row[0] = 1.0;
    row[1] = u1;
    row[2] = u2;
    row[3] = u1 * u2;
    row[4] = u1 * u1;
    row[5] = u2 * u2;
    for (int c = 0; c < d_cov; ++c) row[6 + c] = X_cov(id, c);
    for (int j = 0; j < p; ++j) {
      double xij = row[j];
      Xty[j] += xij * yi;
      for (int k = j; k < p; ++k) V_inv(j, k) += xij * row[k];
    }
  }
  for (int j = 0; j < p; ++j) {
    V_inv(j, j) += lambda;
    for (int k = 0; k < j; ++k) V_inv(j, k) = V_inv(k, j);
  }

  Mat L;
  if (!cholesky(V_inv, L)) return -std::numeric_limits<double>::infinity();
  double log_det_V_inv = 0.0;
  for (int j = 0; j < p; ++j) log_det_V_inv += 2.0 * std::log(L(j, j));
  double log_det_V0_inv = p * std::log(lambda);

  auto z = solve_chol_lower(L, Xty);
  double quad = 0.0;
  for (double v : z) quad += v * v;
  double rss_pen = std::max(yty - quad, 1e-12);

  double an = a0 + 0.5 * n;
  double bn = b0 + 0.5 * rss_pen;
  constexpr double LOG_2PI = 1.8378770664093453;

  return 0.5 * (log_det_V0_inv - log_det_V_inv) +
         a0 * std::log(b0) - an * std::log(bn) +
         std::lgamma(an) - std::lgamma(a0) - 0.5 * n * LOG_2PI;
}

struct BoundaryCliffStats {
  int n_s = 0;
  int q_use = 1;
  int G = 0;
  int p_s = 0;
  double delta_1 = 0.0;
  double delta_2 = 0.0;
  double se_1 = 0.0;
  double se_2 = 0.0;
  double t2_1 = 0.0;
  double t2_2 = 0.0;
  double p_1 = 1.0;
  double p_2 = 1.0;
  double p_cliff_bch = 1.0;
  double alpha_ns = 0.02;
  double s_cliff = 0.0;
  double h_eff = 0.08;
};

BoundaryCliffStats compute_bch_cliff_stats(const std::vector<Vec2>& coords,
                                           const std::vector<double>& y,
                                           const std::vector<int>& idx, int dim,
                                           double cut, double h_halo,
                                           const Mat& X_cov) {
  BoundaryCliffStats out;
  out.h_eff = h_halo;

  std::vector<int> strip;
  strip.reserve(idx.size() / 4 + 16);
  int n_l = 0, n_r = 0;
  double a_perp = 1e30, b_perp = -1e30;
  for (int id : idx) {
    double sd = (dim == 0) ? coords[id].x : coords[id].y;
    if (std::abs(sd - cut) <= h_halo) {
      strip.push_back(id);
      if (sd <= cut) ++n_l; else ++n_r;
      double sp = (dim == 0) ? coords[id].y : coords[id].x;
      a_perp = std::min(a_perp, sp);
      b_perp = std::max(b_perp, sp);
    }
  }
  int ns = static_cast<int>(strip.size());
  int d_cov = X_cov.c;
  out.n_s = ns;

  if (std::min(n_l, n_r) < 6 || ns < (8 + d_cov) + 12) {
    return out;
  }

  double inv_span_perp = 1.0 / std::max(b_perp - a_perp, 1e-12);
  double h_safe = std::max(h_halo, 1e-12);

  // Check q_seg = 2 segment counts (u_perp <= 0 vs u_perp > 0)
  int n1_l = 0, n1_r = 0, n2_l = 0, n2_r = 0;
  for (int id : strip) {
    double sd = (dim == 0) ? coords[id].x : coords[id].y;
    double sp = (dim == 0) ? coords[id].y : coords[id].x;
    double u_perp = 2.0 * (sp - a_perp) * inv_span_perp - 1.0;
    bool right = (sd > cut);
    if (u_perp <= 0.0) {
      if (right) ++n1_r; else ++n1_l;
    } else {
      if (right) ++n2_r; else ++n2_l;
    }
  }
  int q_use = 2;
  if (n1_l < 4 || n1_r < 4 || n2_l < 4 || n2_r < 4) {
    q_use = 1;
  }
  int n_seg_main = (q_use > 1) ? (q_use - 1) : 0;
  int p_s = 7 + n_seg_main + q_use + d_cov;
  if (ns < p_s + 12) {
    if (q_use == 2) {
      q_use = 1;
      n_seg_main = 0;
      p_s = 8 + d_cov;
    }
    if (ns < p_s + 12) {
      return out;
    }
  }
  out.q_use = q_use;
  out.p_s = p_s;

  // Build X_strip in exact column order matching bspmgp/R/spatial_geb.R:
  // [1, u_perp, P2(u_perp), P3(u_perp), (I(S_2) if q_use==2), u_d, u_d_pos, u_d*u_perp,
  //  I(S_1 & s_d>c), (I(S_2 & s_d>c) if q_use==2), X_cov...]
  Mat X_rows(ns, p_s, 0.0);
  Mat XtX(p_s, p_s, 0.0);
  std::vector<double> Xty(p_s, 0.0);
  std::vector<double> sp_vals(ns);

  for (int i = 0; i < ns; ++i) {
    int id = strip[i];
    double sd = (dim == 0) ? coords[id].x : coords[id].y;
    double sp = (dim == 0) ? coords[id].y : coords[id].x;
    sp_vals[i] = sp;
    double u_perp = 2.0 * (sp - a_perp) * inv_span_perp - 1.0;
    double u_d = (sd - cut) / h_safe;
    double u_d_pos = std::max(u_d, 0.0);
    double right_ind = (sd > cut) ? 1.0 : 0.0;

    X_rows(i, 0) = 1.0;
    X_rows(i, 1) = u_perp;
    X_rows(i, 2) = 0.5 * (3.0 * u_perp * u_perp - 1.0);
    X_rows(i, 3) = 0.5 * (5.0 * u_perp * u_perp * u_perp - 3.0 * u_perp);
    int c_off = 4;
    if (q_use == 2) {
      X_rows(i, c_off++) = (u_perp > 0.0) ? 1.0 : 0.0;
    }
    X_rows(i, c_off++) = u_d;
    X_rows(i, c_off++) = u_d_pos;
    X_rows(i, c_off++) = u_d * u_perp;
    if (q_use == 2) {
      X_rows(i, c_off++) = (u_perp <= 0.0) ? right_ind : 0.0;
      X_rows(i, c_off++) = (u_perp > 0.0) ? right_ind : 0.0;
    } else {
      X_rows(i, c_off++) = right_ind;
    }
    for (int c = 0; c < d_cov; ++c) {
      X_rows(i, c_off + c) = X_cov(id, c);
    }

    double yi = y[id];
    for (int j = 0; j < p_s; ++j) {
      double xij = X_rows(i, j);
      Xty[j] += xij * yi;
      for (int k = j; k < p_s; ++k) XtX(j, k) += xij * X_rows(i, k);
    }
  }
  for (int j = 0; j < p_s; ++j) {
    XtX(j, j) += 1e-6;
    for (int k = 0; k < j; ++k) XtX(j, k) = XtX(k, j);
  }
  Mat H_inv = invert_spd(XtX);
  std::vector<double> beta(p_s, 0.0);
  for (int j = 0; j < p_s; ++j)
    for (int k = 0; k < p_s; ++k) beta[j] += H_inv(j, k) * Xty[k];

  // G contiguous clusters sorted by s_perp (stable sort by original index)
  int G = std::min(8, std::max(q_use + 2, ns / 10));
  out.G = G;
  std::vector<int> ord(ns);
  std::iota(ord.begin(), ord.end(), 0);
  std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) {
    return sp_vals[a] < sp_vals[b];
  });
  std::vector<int> grp(ns, 0);
  for (int rank = 0; rank < ns; ++rank) {
    grp[ord[rank]] = std::min(G - 1, (rank * G) / ns);
  }

  Mat score_g(G, p_s, 0.0);
  double rss = 0.0;
  for (int i = 0; i < ns; ++i) {
    int id = strip[i];
    double pred = 0.0;
    for (int j = 0; j < p_s; ++j) pred += X_rows(i, j) * beta[j];
    double r = y[id] - pred;
    rss += r * r;
    int g = grp[i];
    for (int j = 0; j < p_s; ++j) score_g(g, j) += X_rows(i, j) * r;
  }

  Mat meat(p_s, p_s, 0.0);
  double cr_scale = static_cast<double>(G) / std::max(G - 1, 1);
  for (int g = 0; g < G; ++g) {
    for (int j = 0; j < p_s; ++j)
      for (int k = 0; k < p_s; ++k) meat(j, k) += cr_scale * score_g(g, j) * score_g(g, k);
  }

  double s2_ols = rss / std::max(ns - p_s, 1);
  double min_p = 1.0;

  int jump_start = 7 + n_seg_main;
  for (int k = 0; k < q_use; ++k) {
    int col = jump_start + k;
    double v_cl = 0.0;
    for (int j = 0; j < p_s; ++j) {
      double tmp = 0.0;
      for (int l = 0; l < p_s; ++l) tmp += meat(j, l) * H_inv(l, col);
      v_cl += H_inv(col, j) * tmp;
    }
    double v_ols = s2_ols * H_inv(col, col);
    double denom = std::max({v_cl, v_ols, 1e-12});
    double t2 = (beta[col] * beta[col]) / denom;
    double pk = f_sf_1_d2(t2, G - 1);
    min_p = std::min(min_p, pk);
    if (k == 0) {
      out.delta_1 = beta[col];
      out.se_1 = std::sqrt(denom);
      out.t2_1 = t2;
      out.p_1 = pk;
    } else {
      out.delta_2 = beta[col];
      out.se_2 = std::sqrt(denom);
      out.t2_2 = t2;
      out.p_2 = pk;
    }
  }

  double p_bch = (q_use == 1)
                 ? min_p
                 : -std::expm1(static_cast<double>(q_use) * std::log1p(-std::min(min_p, 1.0 - 1e-16)));
  p_bch = std::min(1.0, std::max(0.0, p_bch));
  double alpha_ns = std::min(0.02, 0.25 / std::sqrt(static_cast<double>(ns)));
  double s_cliff = 1.0 / (1.0 + std::pow(p_bch / alpha_ns, 1.5));
  double h_eff = h_halo * (1.0 - s_cliff);

  out.p_cliff_bch = p_bch;
  out.alpha_ns = alpha_ns;
  out.s_cliff = s_cliff;
  out.h_eff = h_eff;
  return out;
}

struct GEBNode {
  bool is_leaf = true;
  int leaf_id = -1;
  int dim = -1;
  double cut = 0.0;
  double gain = 0.0;
  BoundaryCliffStats cliff;
  double halo_eff = 0.0;
  BBox bbox;
  std::vector<int> idx;
  std::vector<int> idx_halo;
  int left = -1;
  int right = -1;
};

struct GEBSplitRecord {
  int depth = 0;
  int dim = -1;
  double cut = 0.0;
  double gain = 0.0;
  BoundaryCliffStats cliff;
  double halo_eff = 0.0;
};

struct GEBTree {
  std::vector<GEBNode> nodes;
  std::vector<int> leaf_nodes;
  std::vector<GEBSplitRecord> splits;

  int assign(const Vec2& pt) const {
    int cur = 0;
    while (!nodes[cur].is_leaf) {
      double val = (nodes[cur].dim == 0) ? pt.x : pt.y;
      cur = (val <= nodes[cur].cut) ? nodes[cur].left : nodes[cur].right;
    }
    return nodes[cur].leaf_id;
  }

  void leaf_weights(const Vec2& pt, std::vector<std::pair<int, double>>& out,
                    bool enable_halo = true) const {
    out.clear();
    auto rec = [&](auto&& self, int nid, double w) -> void {
      if (w <= 1e-9) return;
      const auto& nd = nodes[nid];
      if (nd.is_leaf) {
        out.push_back({nd.leaf_id, w});
        return;
      }
      double val = (nd.dim == 0) ? pt.x : pt.y;
      double h = enable_halo ? nd.halo_eff : 0.0;
      if (h < 1e-10) {
        self(self, (val <= nd.cut) ? nd.left : nd.right, w);
      } else {
        double wr = smooth_quintic_step((val - nd.cut) / h);
        double wl = 1.0 - wr;
        if (wl > 1e-9) self(self, nd.left, w * wl);
        if (wr > 1e-9) self(self, nd.right, w * wr);
      }
    };
    rec(rec, 0, 1.0);
  }
};

GEBTree fit_spatial_geb(const std::vector<Vec2>& coords, const std::vector<double>& y,
                        const Mat& X_cov, int max_depth = 3,
                        int grid_q = 19, int j_fine = 5,
                        double lambda = 1e-2, double h_halo = 0.08,
                        double c0 = 1.5) {
  GEBTree tree;
  int n = static_cast<int>(coords.size());
  BBox root_bb{1e30, -1e30, 1e30, -1e30};
  for (const auto& pt : coords) {
    root_bb.xmin = std::min(root_bb.xmin, pt.x);
    root_bb.xmax = std::max(root_bb.xmax, pt.x);
    root_bb.ymin = std::min(root_bb.ymin, pt.y);
    root_bb.ymax = std::max(root_bb.ymax, pt.y);
  }

  std::vector<int> all_idx(n);
  std::iota(all_idx.begin(), all_idx.end(), 0);
  int p_reg = 6 + X_cov.c + 1;

  auto eval_cut = [&](const std::vector<int>& idx, const BBox& bb, double ll_parent,
                      int min_leaf, int d, double cut,
                      std::vector<int>& il, std::vector<int>& ir,
                      BBox& bbl, BBox& bbr) -> double {
    il.clear();
    ir.clear();
    for (int id : idx) {
      double v = (d == 0) ? coords[id].x : coords[id].y;
      if (v <= cut) il.push_back(id);
      else ir.push_back(id);
    }
    if (static_cast<int>(il.size()) < min_leaf || static_cast<int>(ir.size()) < min_leaf)
      return -std::numeric_limits<double>::infinity();
    bbl = bb;
    bbr = bb;
    if (d == 0) { bbl.xmax = cut; bbr.xmin = cut; }
    else { bbl.ymax = cut; bbr.ymin = cut; }
    double ll_l = nig_marginal_loglik_subset(coords, y, il, bbl, X_cov, lambda);
    double ll_r = nig_marginal_loglik_subset(coords, y, ir, bbr, X_cov, lambda);
    return (ll_l + ll_r) - ll_parent;
  };

  auto build = [&](auto&& self, const std::vector<int>& idx, const BBox& bb, int depth) -> int {
    int node_id = static_cast<int>(tree.nodes.size());
    tree.nodes.push_back(GEBNode{});
    tree.nodes[node_id].bbox = bb;
    int nc = static_cast<int>(idx.size());
    int min_leaf = std::max(100, static_cast<int>(std::floor(0.05 * nc)));

    double ll_parent = nig_marginal_loglik_subset(coords, y, idx, bb, X_cov, lambda);
    double gamma_n = c0 * 0.5 * static_cast<double>(p_reg) * std::log(static_cast<double>(std::max(nc, 2)));

    double best_gain = -std::numeric_limits<double>::infinity();
    int best_dim = -1;
    double best_cut = 0.0;
    std::vector<int> best_l, best_r, tmp_l, tmp_r;
    BBox best_bbl, best_bbr, tmp_bbl, tmp_bbr;

    if (depth < max_depth && nc >= 2 * min_leaf) {
      std::vector<double> sorted_v(nc);
      for (int d = 0; d < 2; ++d) {
        for (int i = 0; i < nc; ++i) sorted_v[i] = (d == 0) ? coords[idx[i]].x : coords[idx[i]].y;
        std::sort(sorted_v.begin(), sorted_v.end());
        double prev_cut = -1e300;
        for (int q = 1; q <= grid_q; ++q) {
          double frac = static_cast<double>(q) / (grid_q + 1.0);
          double fidx = frac * (nc - 1);
          int lo = static_cast<int>(std::floor(fidx));
          int hi = static_cast<int>(std::ceil(fidx));
          double w = fidx - lo;
          double cut = sorted_v[lo] * (1.0 - w) + sorted_v[hi] * w;
          if (std::abs(cut - prev_cut) <= 1e-12) continue;
          prev_cut = cut;
          double gain = eval_cut(idx, bb, ll_parent, min_leaf, d, cut, tmp_l, tmp_r, tmp_bbl, tmp_bbr);
          if (gain > best_gain) {
            best_gain = gain;
            best_dim = d;
            best_cut = cut;
            best_l = tmp_l;
            best_r = tmp_r;
            best_bbl = tmp_bbl;
            best_bbr = tmp_bbr;
          }
        }
      }
      if (best_dim >= 0 && std::isfinite(best_gain)) {
        double span = (best_dim == 0) ? (bb.xmax - bb.xmin) : (bb.ymax - bb.ymin);
        double half_win = span / (grid_q + 1.0);
        double coarse_cut = best_cut;
        for (int s = -j_fine; s <= j_fine; ++s) {
          if (s == 0) continue;
          double cut = coarse_cut + (static_cast<double>(s) / j_fine) * half_win;
          double gain = eval_cut(idx, bb, ll_parent, min_leaf, best_dim, cut, tmp_l, tmp_r, tmp_bbl, tmp_bbr);
          if (gain > best_gain) {
            best_gain = gain;
            best_cut = cut;
            best_l = tmp_l;
            best_r = tmp_r;
            best_bbl = tmp_bbl;
            best_bbr = tmp_bbr;
          }
        }
      }
    }

    if (std::isfinite(best_gain) && best_gain > gamma_n) {
      auto cs = compute_bch_cliff_stats(coords, y, idx, best_dim, best_cut, h_halo, X_cov);
      double heff = cs.h_eff;
      tree.splits.push_back({depth, best_dim, best_cut, best_gain, cs, heff});
      int lid = self(self, best_l, best_bbl, depth + 1);
      int rid = self(self, best_r, best_bbr, depth + 1);
      tree.nodes[node_id].is_leaf = false;
      tree.nodes[node_id].dim = best_dim;
      tree.nodes[node_id].cut = best_cut;
      tree.nodes[node_id].gain = best_gain;
      tree.nodes[node_id].cliff = cs;
      tree.nodes[node_id].halo_eff = heff;
      tree.nodes[node_id].left = lid;
      tree.nodes[node_id].right = rid;
      return node_id;
    }

    int lf_id = static_cast<int>(tree.leaf_nodes.size());
    tree.nodes[node_id].is_leaf = true;
    tree.nodes[node_id].leaf_id = lf_id;
    tree.nodes[node_id].idx = idx;
    tree.leaf_nodes.push_back(node_id);
    return node_id;
  };

  build(build, all_idx, root_bb, 0);

  for (int nid : tree.leaf_nodes) tree.nodes[nid].idx_halo.clear();
  std::vector<std::pair<int, double>> lw;
  for (int i = 0; i < n; ++i) {
    tree.leaf_weights(coords[i], lw, true);
    for (const auto& kv : lw) {
      tree.nodes[tree.leaf_nodes[kv.first]].idx_halo.push_back(i);
    }
  }
  return tree;
}

GEBTree make_single_cell_tree(int n, const BBox& bb) {
  GEBTree t;
  t.nodes.push_back(GEBNode{});
  t.nodes[0].is_leaf = true;
  t.nodes[0].leaf_id = 0;
  t.nodes[0].bbox = bb;
  t.nodes[0].idx.resize(n);
  std::iota(t.nodes[0].idx.begin(), t.nodes[0].idx.end(), 0);
  t.nodes[0].idx_halo = t.nodes[0].idx;
  t.leaf_nodes.push_back(0);
  return t;
}

// =========================================================================
// STAGE 2 + 3: Local Wendland + Vecchia + Spatial-Block Bayesian Bootstrap
// =========================================================================

Mat build_wendland_design(const std::vector<Vec2>& coords, const BBox& bb,
                          const Mat& X_cov, int n_knots_1d = 3, double radius_scale = 1.6) {
  int n = static_cast<int>(coords.size());
  int nk = n_knots_1d * n_knots_1d;
  int d_cov = X_cov.c;
  int p = 3 + nk + d_cov;
  Mat Phi(n, p, 0.0);
  double dx = std::max(bb.xmax - bb.xmin, 1e-8);
  double dy = std::max(bb.ymax - bb.ymin, 1e-8);

  std::vector<double> knots(n_knots_1d);
  for (int k = 0; k < n_knots_1d; ++k) {
    knots[k] = (n_knots_1d == 1) ? 0.5 : (0.15 + 0.70 * k / (n_knots_1d - 1.0));
  }
  double spacing = (n_knots_1d > 1) ? (knots[1] - knots[0]) : 0.7;
  double rad = radius_scale * spacing;

  for (int i = 0; i < n; ++i) {
    double u1 = (coords[i].x - bb.xmin) / dx;
    double u2 = (coords[i].y - bb.ymin) / dy;
    Phi(i, 0) = 1.0;
    Phi(i, 1) = u1 - 0.5;
    Phi(i, 2) = u2 - 0.5;
    int col = 3;
    for (int kx = 0; kx < n_knots_1d; ++kx) {
      for (int ky = 0; ky < n_knots_1d; ++ky) {
        double d1 = u1 - knots[kx];
        double d2 = u2 - knots[ky];
        Phi(i, col++) = wendland_c2(std::sqrt(d1 * d1 + d2 * d2) / rad);
      }
    }
    for (int c = 0; c < d_cov; ++c) Phi(i, col++) = X_cov(i, c);
  }
  return Phi;
}

struct NNGPLocalPred {
  double mean_res = 0.0;
  double d_lat = 1.0;
  double d_obs = 1.0;
};

template <int MAXM = 20>
NNGPLocalPred nngp_krige_point_fast(const Vec2& q, const std::vector<int>& nbrs,
                                    const std::vector<Vec2>& pts, const std::vector<double>& res,
                                    double ell, double eta, double* b_out = nullptr) {
  int m = static_cast<int>(nbrs.size());
  if (m == 0) return {0.0, 1.0, 1.0 + eta};

  double A[MAXM * MAXM];
  double k0[MAXM];
  double bvec[MAXM];
  for (int a = 0; a < m; ++a) {
    int ia = nbrs[a];
    k0[a] = matern32_corr(dist2d(q, pts[ia]), ell);
    A[a * m + a] = 1.0 + eta + 1e-6;
    for (int b = a + 1; b < m; ++b) {
      int ib = nbrs[b];
      double c = matern32_corr(dist2d(pts[ia], pts[ib]), ell);
      A[a * m + b] = A[b * m + a] = c;
    }
  }
  solve_small_spd_safe<MAXM>(m, A, k0, bvec);
  double mean_r = 0.0, quad = 0.0;
  for (int a = 0; a < m; ++a) {
    mean_r += bvec[a] * res[nbrs[a]];
    quad += k0[a] * bvec[a];
  }
  if (b_out) {
    for (int a = 0; a < m; ++a) b_out[a] = bvec[a];
  }
  double d_lat = std::max(1.0 - quad, 1e-5);
  return {mean_r, d_lat, d_lat + eta};
}

struct VecchiaParams {
  double ell = 0.12;
  double eta = 0.35;
  double sigma2 = 1.0;
};

VecchiaParams estimate_vecchia_params(const std::vector<Vec2>& pts_all,
                                      const std::vector<double>& res_all,
                                      const BBox& bb, int m_est = 12, int n_est_max = 400) {
  int n = static_cast<int>(pts_all.size());
  std::vector<int> ord(n);
  std::iota(ord.begin(), ord.end(), 0);
  std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) {
    return (pts_all[a].x + 0.37 * pts_all[a].y) < (pts_all[b].x + 0.37 * pts_all[b].y);
  });

  int ne = std::min(n, n_est_max);
  std::vector<Vec2> pts(ne);
  std::vector<double> res(ne);
  if (n <= n_est_max) {
    for (int i = 0; i < ne; ++i) { pts[i] = pts_all[ord[i]]; res[i] = res_all[ord[i]]; }
  } else {
    for (int i = 0; i < ne; ++i) {
      int idx = ord[(static_cast<int64_t>(i) * n) / ne];
      pts[i] = pts_all[idx];
      res[i] = res_all[idx];
    }
  }

  SpatialGrid2D grid;
  grid.build(pts, bb, 6);

  std::vector<std::vector<int>> pred_nbrs(ne);
  std::vector<std::vector<double>> d0_list(ne), dnn_list(ne);
  std::vector<std::pair<double, int>> scratch;
  scratch.reserve(m_est + 32);

  for (int i = 1; i < ne; ++i) {
    grid.knn_into(pts[i], m_est, pred_nbrs[i], scratch, i, i);
    int k = static_cast<int>(pred_nbrs[i].size());
    d0_list[i].resize(k);
    dnn_list[i].resize(k * k);
    for (int a = 0; a < k; ++a) {
      int ia = pred_nbrs[i][a];
      d0_list[i][a] = dist2d(pts[i], pts[ia]);
      dnn_list[i][a * k + a] = 0.0;
      for (int b = a + 1; b < k; ++b) {
        int ib = pred_nbrs[i][b];
        double d = dist2d(pts[ia], pts[ib]);
        dnn_list[i][a * k + b] = dnn_list[i][b * k + a] = d;
      }
    }
  }

  auto vecchia_ll = [&](double ell, double eta, double& sig2_out) -> double {
    double sum_logd = 0.0;
    double sum_q = 0.0;
    double A[16 * 16], k0[16], bvec[16];
    for (int i = 0; i < ne; ++i) {
      int k = static_cast<int>(pred_nbrs[i].size());
      if (k == 0) {
        double d0 = 1.0 + eta;
        sum_logd += std::log(d0);
        sum_q += (res[i] * res[i]) / d0;
      } else {
        const auto& nbrs = pred_nbrs[i];
        const auto& d0v = d0_list[i];
        const auto& dnn = dnn_list[i];
        for (int a = 0; a < k; ++a) {
          k0[a] = matern32_corr(d0v[a], ell);
          A[a * k + a] = 1.0 + eta + 1e-6;
          for (int b = a + 1; b < k; ++b) {
            double c = matern32_corr(dnn[a * k + b], ell);
            A[a * k + b] = A[b * k + a] = c;
          }
        }
        solve_small_spd_safe<16>(k, A, k0, bvec);
        double mean_r = 0.0, quad = 0.0;
        for (int a = 0; a < k; ++a) {
          mean_r += bvec[a] * res[nbrs[a]];
          quad += k0[a] * bvec[a];
        }
        double d_lat = std::max(1.0 - quad, 1e-5);
        double d_obs = d_lat + eta;
        double err = res[i] - mean_r;
        sum_logd += std::log(d_obs);
        sum_q += (err * err) / d_obs;
      }
    }
    sig2_out = std::max(sum_q / std::max(ne, 1), 1e-8);
    return -0.5 * sum_logd - 0.5 * ne * std::log(sig2_out);
  };

  double diag_len = std::max(std::hypot(bb.xmax - bb.xmin, bb.ymax - bb.ymin), 1e-8);
  const double ell_mult[6] = {0.04, 0.07, 0.11, 0.17, 0.26, 0.40};
  const double eta_grid[6] = {0.06, 0.15, 0.30, 0.60, 1.20, 2.50};

  double best_ll = -std::numeric_limits<double>::infinity();
  VecchiaParams best{0.12 * diag_len, 0.30, 1.0};
  for (double em : ell_mult) {
    double ell = em * diag_len;
    for (double eta : eta_grid) {
      double s2 = 1.0;
      double ll = vecchia_ll(ell, eta, s2);
      if (ll > best_ll) { best_ll = ll; best = {ell, eta, s2}; }
    }
  }
  double ell0 = best.ell, eta0 = best.eta;
  const double mults[3] = {0.75, 1.0, 1.33};
  for (double me : mults) {
    for (double mn : mults) {
      if (me == 1.0 && mn == 1.0) continue;
      double ell = std::max(0.015 * diag_len, ell0 * me);
      double eta = std::max(0.02, eta0 * mn);
      double s2 = 1.0;
      double ll = vecchia_ll(ell, eta, s2);
      if (ll > best_ll) { best_ll = ll; best = {ell, eta, s2}; }
    }
  }
  return best;
}

enum class BagMode { None, IID, SpatialBlock };

struct WeightedEmpirical {
  std::vector<double> vals;
  std::vector<double> cdf;

  double quantile(double u) const {
    if (vals.empty()) return 0.0;
    auto it = std::lower_bound(cdf.begin(), cdf.end(), u);
    size_t idx = (it == cdf.end()) ? (vals.size() - 1) : static_cast<size_t>(it - cdf.begin());
    return vals[idx];
  }
};

struct CellFitBSP {
  BBox bbox;
  int n = 0;
  int p = 0;
  int n_knots_1d = 3;
  int d_cov = 0;
  int m_nn = 16;
  bool use_nngp = true;

  int M_act = 1;
  double p_eff = 1.0;
  double df_scale = 1.0;

  std::vector<Vec2> coords;
  Mat Phi_tr;
  std::vector<double> coarse_res;
  SpatialGrid2D grid;

  std::vector<double> beta_hat;
  std::vector<std::vector<double>> beta_draws;  // B x p

  VecchiaParams vp;
  double sigma2_loo = 1.0;
  std::vector<double> u_loo;
  std::vector<double> q_loo;
  std::vector<double> sigma2_draws;
  std::vector<WeightedEmpirical> emp_u_draws;
};

CellFitBSP fit_cell_bsp(const std::vector<Vec2>& coords, const std::vector<double>& y,
                        const Mat& X_cov, const BBox& bb, int B, int T_mgp,
                        int n_knots_1d, double lambda, BagMode bag_mode,
                        int n_blocks_1d, bool use_nngp, int m_nn,
                        std::mt19937_64& rng, bool uncapped_loo = false,
                        bool apply_df_scale = true) {
  Mat Phi = build_wendland_design(coords, bb, X_cov, n_knots_1d);
  int n = Phi.r;
  int p = Phi.c;
  int d_cov = X_cov.c;
  int cov_start = p - d_cov;

  Mat XtX(p, p, 0.0);
  std::vector<double> Xty0(p, 0.0);
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < p; ++j) {
      double xij = Phi(i, j);
      Xty0[j] += xij * y[i];
      for (int k = j; k < p; ++k) XtX(j, k) += xij * Phi(i, k);
    }
  }
  Mat A0 = XtX;
  for (int j = 0; j < p; ++j) {
    double pen_j = (j == 0) ? 1e-6 : (j >= cov_start ? 1e-4 : lambda);
    A0(j, j) += pen_j;
    for (int k = 0; k < j; ++k) {
      XtX(j, k) = XtX(k, j);
      A0(j, k) = A0(k, j);
    }
  }
  Mat P0 = invert_spd(A0);
  std::vector<double> beta_hat(p, 0.0);
  for (int j = 0; j < p; ++j)
    for (int k = 0; k < p; ++k) beta_hat[j] += P0(j, k) * Xty0[k];

  double p_eff = 0.0;
  for (int j = 0; j < p; ++j)
    for (int k = 0; k < p; ++k) p_eff += P0(j, k) * XtX(k, j);

  std::vector<double> coarse_res(n, 0.0), e_loo(n, 0.0);
  for (int i = 0; i < n; ++i) {
    double fit = 0.0, hii = 0.0;
    for (int j = 0; j < p; ++j) {
      fit += Phi(i, j) * beta_hat[j];
      double pj = 0.0;
      for (int k = 0; k < p; ++k) pj += P0(j, k) * Phi(i, k);
      hii += Phi(i, j) * pj;
    }
    coarse_res[i] = y[i] - fit;
    double denom = std::max(1.0 - std::min(hii, 0.95), 0.05);
    e_loo[i] = coarse_res[i] / denom;
  }

  CellFitBSP out;
  out.bbox = bb;
  out.n = n;
  out.p = p;
  out.n_knots_1d = n_knots_1d;
  out.d_cov = d_cov;
  out.m_nn = m_nn;
  out.use_nngp = use_nngp;
  out.p_eff = p_eff;
  out.coords = coords;
  out.Phi_tr = std::move(Phi);
  out.coarse_res = std::move(coarse_res);
  out.beta_hat = beta_hat;
  out.beta_draws.resize(B, std::vector<double>(p, 0.0));
  out.sigma2_draws.assign(B, 0.0);
  out.emp_u_draws.resize(B);

  int n_loo = 0;
  std::vector<int> u_order;
  if (use_nngp) {
    out.grid.build(coords, bb, 8);
    out.vp = estimate_vecchia_params(coords, out.coarse_res, bb, std::min(12, m_nn), 400);

    n_loo = uncapped_loo ? n : std::min(n, 1200);
    std::vector<double> e_nngp(n_loo, 0.0), d_obs_v(n_loo, 1.0);
    double sum_q = 0.0;
    std::vector<int> nbrs;
    std::vector<std::pair<double, int>> scratch;
    scratch.reserve(m_nn + 32);

    for (int k = 0; k < n_loo; ++k) {
      int i = (n_loo == n) ? k : static_cast<int>((static_cast<int64_t>(k) * n) / n_loo);
      out.grid.knn_into(coords[i], m_nn, nbrs, scratch, i, -1);
      auto pr = nngp_krige_point_fast<20>(coords[i], nbrs, coords, out.coarse_res, out.vp.ell, out.vp.eta);
      e_nngp[k] = out.coarse_res[i] - pr.mean_res;
      d_obs_v[k] = pr.d_obs;
      sum_q += (e_nngp[k] * e_nngp[k]) / pr.d_obs;
    }
    out.sigma2_loo = std::max(sum_q / std::max(n_loo, 1), 1e-8);
    out.q_loo.assign(n_loo, 0.0);
    out.u_loo.assign(n_loo, 0.0);
    for (int k = 0; k < n_loo; ++k) {
      out.q_loo[k] = (e_nngp[k] * e_nngp[k]) / d_obs_v[k];
      out.u_loo[k] = e_nngp[k] / std::sqrt(out.sigma2_loo * d_obs_v[k]);
    }
    u_order.resize(n_loo);
    std::iota(u_order.begin(), u_order.end(), 0);
    std::sort(u_order.begin(), u_order.end(), [&](int a, int b) { return out.u_loo[a] < out.u_loo[b]; });
  }

  // Spatial blocks + O(M * p^2) precomputed sufficient stats
  int n_blocks = n_blocks_1d * n_blocks_1d;
  std::vector<int> blocks(n, 0);
  std::vector<std::vector<int>> block_members(n_blocks);
  double dx = std::max(bb.xmax - bb.xmin, 1e-8);
  double dy = std::max(bb.ymax - bb.ymin, 1e-8);
  for (int i = 0; i < n; ++i) {
    double u1 = std::min(std::max((coords[i].x - bb.xmin) / dx, 0.0), 1.0 - 1e-12);
    double u2 = std::min(std::max((coords[i].y - bb.ymin) / dy, 0.0), 1.0 - 1e-12);
    int bx = static_cast<int>(u1 * n_blocks_1d);
    int by = static_cast<int>(u2 * n_blocks_1d);
    int bk = bx * n_blocks_1d + by;
    blocks[i] = bk;
    block_members[bk].push_back(i);
  }

  std::vector<int> loo_blocks(n_loo, 0);
  if (use_nngp) {
    for (int k = 0; k < n_loo; ++k) {
      int orig_i = (n_loo == n) ? k : static_cast<int>((static_cast<int64_t>(k) * n) / n_loo);
      loo_blocks[k] = blocks[orig_i];
    }
  }

  std::vector<Mat> G_blk(n_blocks, Mat(p, p, 0.0));
  std::vector<std::vector<double>> h_blk(n_blocks, std::vector<double>(p, 0.0));
  std::vector<double> esum_blk(n_blocks, 0.0);
  std::vector<double> cnt_blk(n_blocks, 0.0);
  if (bag_mode == BagMode::SpatialBlock || bag_mode == BagMode::None) {
    for (int i = 0; i < n; ++i) {
      int bk = blocks[i];
      cnt_blk[bk] += 1.0;
      esum_blk[bk] += e_loo[i];
      for (int j = 0; j < p; ++j) {
        double xij = out.Phi_tr(i, j);
        h_blk[bk][j] += xij * y[i];
        for (int k = j; k < p; ++k) G_blk[bk](j, k) += xij * out.Phi_tr(i, k);
      }
    }
  }

  int M_act = 0;
  if (bag_mode == BagMode::SpatialBlock) {
    for (int k = 0; k < n_blocks; ++k) if (cnt_blk[k] > 0.0) ++M_act;
  } else {
    M_act = n;
  }
  out.M_act = M_act;
  double df_scale = apply_df_scale
                    ? std::sqrt(static_cast<double>(M_act) / std::max(static_cast<double>(M_act) - p_eff, 0.25 * M_act))
                    : 1.0;
  if (bag_mode == BagMode::None) df_scale = 1.0;
  out.df_scale = df_scale;

  std::exponential_distribution<double> exp1(1.0);
  std::vector<double> w(n, 1.0), wb(n_blocks, 1.0), P_phi(p, 0.0);
  std::vector<double> blk_mass(n_blocks, 0.0);

  for (int b = 0; b < B; ++b) {
    Mat Ab(p, p, 0.0);
    std::vector<double> Xtyb(p, 0.0);
    double mean_eb = 0.0;

    if (bag_mode == BagMode::SpatialBlock) {
      double wsum = 0.0, wsum_e = 0.0;
      for (int k = 0; k < n_blocks; ++k) {
        if (cnt_blk[k] == 0.0) { wb[k] = 0.0; continue; }
        wb[k] = exp1(rng);
        wsum += wb[k] * cnt_blk[k];
        wsum_e += wb[k] * esum_blk[k];
      }
      double scale = n / std::max(wsum, 1e-12);
      mean_eb = wsum_e / std::max(wsum, 1e-12);
      for (int k = 0; k < n_blocks; ++k) {
        double wk = wb[k] * scale;
        blk_mass[k] = wk * cnt_blk[k];
        if (cnt_blk[k] == 0.0) continue;
        for (int j = 0; j < p; ++j) {
          Xtyb[j] += wk * h_blk[k][j];
          for (int l = j; l < p; ++l) Ab(j, l) += wk * G_blk[k](j, l);
        }
      }
    } else if (bag_mode == BagMode::IID) {
      double wsum = 0.0, wsum_e = 0.0;
      for (int i = 0; i < n; ++i) {
        w[i] = exp1(rng);
        wsum += w[i];
        wsum_e += w[i] * e_loo[i];
      }
      double scale = n / std::max(wsum, 1e-12);
      for (double& wi : w) wi *= scale;
      mean_eb = wsum_e / std::max(wsum, 1e-12);
      for (int i = 0; i < n; ++i) {
        double wi = w[i];
        for (int j = 0; j < p; ++j) {
          double wx = wi * out.Phi_tr(i, j);
          Xtyb[j] += wx * y[i];
          for (int k = j; k < p; ++k) Ab(j, k) += wx * out.Phi_tr(i, k);
        }
      }
    } else {
      double esum = 0.0;
      for (int k = 0; k < n_blocks; ++k) {
        wb[k] = 1.0;
        blk_mass[k] = cnt_blk[k];
        esum += esum_blk[k];
        if (cnt_blk[k] == 0.0) continue;
        for (int j = 0; j < p; ++j) {
          Xtyb[j] += h_blk[k][j];
          for (int l = j; l < p; ++l) Ab(j, l) += G_blk[k](j, l);
        }
      }
      mean_eb = esum / std::max(n, 1);
    }

    for (int j = 0; j < p; ++j) {
      double pen_j = (j == 0) ? 1e-6 : (j >= cov_start ? 1e-4 : lambda);
      Ab(j, j) += pen_j;
      for (int k = 0; k < j; ++k) Ab(j, k) = Ab(k, j);
    }

    Mat Pb = invert_spd(Ab);
    std::vector<double> beta_cur(p, 0.0);
    for (int j = 0; j < p; ++j)
      for (int k = 0; k < p; ++k) beta_cur[j] += Pb(j, k) * Xtyb[k];

    if (T_mgp > 0) {
      if (bag_mode == BagMode::IID) {
        std::discrete_distribution<int> wdist(w.begin(), w.end());
        for (int t = 0; t < T_mgp; ++t) {
          int iloc = wdist(rng);
          int ierr = wdist(rng);
          double denom = 1.0;
          for (int j = 0; j < p; ++j) {
            double s = 0.0;
            for (int k = 0; k < p; ++k) s += Pb(j, k) * out.Phi_tr(iloc, k);
            P_phi[j] = s;
            denom += out.Phi_tr(iloc, j) * s;
          }
          double inv_d = 1.0 / denom;
          double e_t = e_loo[ierr] - mean_eb;
          for (int j = 0; j < p; ++j) {
            double kj = P_phi[j] * inv_d;
            beta_cur[j] += kj * e_t;
            for (int k = 0; k < p; ++k) Pb(j, k) -= kj * P_phi[k];
          }
        }
      } else {
        std::discrete_distribution<int> bdist(blk_mass.begin(), blk_mass.end());
        for (int t = 0; t < T_mgp; ++t) {
          int bk1 = bdist(rng);
          int bk2 = bdist(rng);
          int m1 = static_cast<int>(block_members[bk1].size());
          int m2 = static_cast<int>(block_members[bk2].size());
          int iloc = block_members[bk1][rng() % m1];
          int ierr = block_members[bk2][rng() % m2];
          double denom = 1.0;
          for (int j = 0; j < p; ++j) {
            double s = 0.0;
            for (int k = 0; k < p; ++k) s += Pb(j, k) * out.Phi_tr(iloc, k);
            P_phi[j] = s;
            denom += out.Phi_tr(iloc, j) * s;
          }
          double inv_d = 1.0 / denom;
          double e_t = e_loo[ierr] - mean_eb;
          for (int j = 0; j < p; ++j) {
            double kj = P_phi[j] * inv_d;
            beta_cur[j] += kj * e_t;
            for (int k = 0; k < p; ++k) Pb(j, k) -= kj * P_phi[k];
          }
        }
      }
    }

    for (int j = 0; j < p; ++j) {
      out.beta_draws[b][j] = beta_hat[j] + df_scale * (beta_cur[j] - beta_hat[j]);
    }

    if (use_nngp) {
      double num_s2 = 0.0, den_s2 = 0.0;
      auto& emp = out.emp_u_draws[b];
      emp.vals.resize(n_loo);
      emp.cdf.resize(n_loo);
      for (int r = 0; r < n_loo; ++r) {
        int k = u_order[r];
        int orig_i = (n_loo == n) ? k : static_cast<int>((static_cast<int64_t>(k) * n) / n_loo);
        double wk = (bag_mode == BagMode::SpatialBlock) ? wb[loo_blocks[k]]
                   : (bag_mode == BagMode::IID ? w[orig_i] : 1.0);
        num_s2 += wk * out.q_loo[k];
        den_s2 += wk;
        emp.vals[r] = out.u_loo[k];
        emp.cdf[r] = den_s2;
      }
      double inv_den = 1.0 / std::max(den_s2, 1e-12);
      for (double& c : emp.cdf) c *= inv_den;
      out.sigma2_draws[b] = std::max(num_s2 * inv_den, 1e-8);
    }
  }
  return out;
}

// =========================================================================
// Prediction (Hybrid Joint Sequential Vecchia m_tr=16, m_te=16 + v0 + Copula)
// =========================================================================

struct PredResult {
  std::vector<double> mean_f;
  std::vector<std::vector<double>> f_draws;  // B x n_te
  std::vector<std::vector<double>> y_draws;  // B x n_te
};

struct LeafSeqCache {
  int n_q = 0;
  std::vector<int> orig_idx;
  std::vector<double> wts;
  std::vector<double> fhat;
  std::vector<double> d_lat;
  std::vector<double> d_obs;
  std::vector<double> d_seq;
  Mat v0;           // n_q x p
  Mat Phi_te;       // n_q x p
  std::vector<std::vector<int>> idx_te;     // local indices in 0 .. k-1
  std::vector<std::vector<double>> c_te;
};

LeafSeqCache build_leaf_seq_cache(const CellFitBSP& cf,
                                  const std::vector<int>& rows,
                                  const std::vector<double>& wts,
                                  const std::vector<Vec2>& qpts,
                                  const Mat& X_cov_te,
                                  int m_tr = 16, int m_te = 16) {
  LeafSeqCache sc;
  int n_q = static_cast<int>(rows.size());
  sc.n_q = n_q;
  if (n_q == 0) return sc;

  // Order active test points by x + 0.37*y
  std::vector<int> local_ord(n_q);
  std::iota(local_ord.begin(), local_ord.end(), 0);
  std::stable_sort(local_ord.begin(), local_ord.end(), [&](int a, int b) {
    const Vec2& pa = qpts[rows[a]];
    const Vec2& pb = qpts[rows[b]];
    return (pa.x + 0.37 * pa.y) < (pb.x + 0.37 * pb.y);
  });

  sc.orig_idx.resize(n_q);
  sc.wts.resize(n_q);
  std::vector<Vec2> ord_pts(n_q);
  for (int k = 0; k < n_q; ++k) {
    int li = local_ord[k];
    sc.orig_idx[k] = rows[li];
    sc.wts[k] = wts[li];
    ord_pts[k] = qpts[rows[li]];
  }
  Mat X_sub = slice_rows(X_cov_te, sc.orig_idx);
  sc.Phi_te = build_wendland_design(ord_pts, cf.bbox, X_sub, cf.n_knots_1d);

  int p = cf.p;
  sc.fhat.assign(n_q, 0.0);
  if (!cf.use_nngp) {
    for (int k = 0; k < n_q; ++k) {
      double ch = 0.0;
      for (int c = 0; c < p; ++c) ch += sc.Phi_te(k, c) * cf.beta_hat[c];
      sc.fhat[k] = ch;
    }
    return sc;
  }

  sc.d_lat.assign(n_q, 1.0);
  sc.d_obs.assign(n_q, 1.0 + cf.vp.eta);
  sc.d_seq.assign(n_q, 1.0);
  sc.v0 = Mat(n_q, p, 0.0);
  sc.idx_te.resize(n_q);
  sc.c_te.resize(n_q);

  SpatialGrid2D te_grid;
  te_grid.build(ord_pts, cf.bbox, 6);

  std::vector<int> nbr_tr, nbr_te;
  std::vector<std::pair<double, int>> scratch_tr, scratch_te;
  scratch_tr.reserve(m_tr + 32);
  scratch_te.reserve(m_te + 32);

  double b_tr[20];
  double Ah[36 * 36], k0h[36], bh[36];

  // Fast O(n_q * m_tr) distance + neighbor lookups with stack arrays
  for (int j = 0; j < n_q; ++j) {
    const Vec2& q = ord_pts[j];
    cf.grid.knn_into(q, m_tr, nbr_tr, scratch_tr, -1, -1);
    int ktr = static_cast<int>(nbr_tr.size());

    auto kp = nngp_krige_point_fast<20>(q, nbr_tr, cf.coords, cf.coarse_res, cf.vp.ell, cf.vp.eta, b_tr);
    double chat = 0.0;
    for (int c = 0; c < p; ++c) {
      double phi_jc = sc.Phi_te(j, c);
      chat += phi_jc * cf.beta_hat[c];
      double pb = 0.0;
      for (int a = 0; a < ktr; ++a) pb += b_tr[a] * cf.Phi_tr(nbr_tr[a], c);
      sc.v0(j, c) = phi_jc - pb;
    }
    sc.fhat[j] = chat + kp.mean_res;
    sc.d_lat[j] = kp.d_lat;
    sc.d_obs[j] = kp.d_obs;

    // Hybrid joint conditional on m_tr train + m_te prior test
    if (j == 0 || m_te <= 0) {
      sc.d_seq[j] = kp.d_lat;
      continue;
    }
    te_grid.knn_into(q, m_te, nbr_te, scratch_te, j, j);
    int kte = static_cast<int>(nbr_te.size());
    if (kte == 0) {
      sc.d_seq[j] = kp.d_lat;
      continue;
    }
    int kh = ktr + kte;
    for (int a = 0; a < kh; ++a) {
      Vec2 pa = (a < ktr) ? cf.coords[nbr_tr[a]] : ord_pts[nbr_te[a - ktr]];
      k0h[a] = matern32_corr(dist2d(q, pa), cf.vp.ell);
      Ah[a * kh + a] = 1.0 + ((a < ktr) ? (cf.vp.eta + 1e-6) : 1e-6);
      for (int b = a + 1; b < kh; ++b) {
        Vec2 pb = (b < ktr) ? cf.coords[nbr_tr[b]] : ord_pts[nbr_te[b - ktr]];
        double c = matern32_corr(dist2d(pa, pb), cf.vp.ell);
        Ah[a * kh + b] = Ah[b * kh + a] = c;
      }
    }
    solve_small_spd_safe<36>(kh, Ah, k0h, bh);
    double qd = 0.0;
    for (int a = 0; a < kh; ++a) qd += bh[a] * k0h[a];
    sc.d_seq[j] = std::max(1.0 - qd, 1e-5);
    sc.idx_te[j] = nbr_te;
    sc.c_te[j].resize(kte);
    for (int a = 0; a < kte; ++a) sc.c_te[j][a] = bh[ktr + a];
  }
  return sc;
}

PredResult predict_bsp_joint(const GEBTree& tree, const std::vector<CellFitBSP>& cells,
                             const std::vector<Vec2>& qpts, const Mat& X_cov_te, int B,
                             bool enable_halo, std::mt19937_64& rng,
                             int m_tr = 16, int m_te = 16) {
  int n_te = static_cast<int>(qpts.size());
  int nl = static_cast<int>(tree.leaf_nodes.size());
  PredResult pr;
  pr.mean_f.assign(n_te, 0.0);
  pr.f_draws.assign(B, std::vector<double>(n_te, 0.0));
  pr.y_draws.assign(B, std::vector<double>(n_te, 0.0));

  std::vector<std::vector<int>> leaf_rows(nl);
  std::vector<std::vector<double>> leaf_wts(nl);
  std::vector<std::pair<int, double>> lw;
  for (int i = 0; i < n_te; ++i) {
    tree.leaf_weights(qpts[i], lw, enable_halo);
    for (const auto& kv : lw) {
      leaf_rows[kv.first].push_back(i);
      leaf_wts[kv.first].push_back(kv.second);
    }
  }

  // Shared comonotonic (xi, zeta) across active leaves at each test point
  std::normal_distribution<double> norm01(0.0, 1.0);
  Mat xi_mat(B, n_te, 0.0), zeta_mat(B, n_te, 0.0);
  for (int b = 0; b < B; ++b) {
    for (int i = 0; i < n_te; ++i) {
      xi_mat(b, i) = norm01(rng);
      zeta_mat(b, i) = norm01(rng);
    }
  }

  for (int lf = 0; lf < nl; ++lf) {
    if (leaf_rows[lf].empty()) continue;
    const auto& cf = cells[lf];
    LeafSeqCache sc = build_leaf_seq_cache(cf, leaf_rows[lf], leaf_wts[lf], qpts, X_cov_te, m_tr, m_te);
    int n_q = sc.n_q;
    int p = cf.p;

    for (int k = 0; k < n_q; ++k) {
      pr.mean_f[sc.orig_idx[k]] += sc.wts[k] * sc.fhat[k];
    }

    if (!cf.use_nngp) {
      for (int b = 0; b < B; ++b) {
        const auto& bdraw = cf.beta_draws[b];
        for (int k = 0; k < n_q; ++k) {
          double val = 0.0;
          for (int c = 0; c < p; ++c) val += sc.Phi_te(k, c) * bdraw[c];
          int gi = sc.orig_idx[k];
          double w = sc.wts[k];
          pr.f_draws[b][gi] += w * val;
          pr.y_draws[b][gi] += w * val;
        }
      }
      continue;
    }

    std::vector<double> dbeta(p), wtilde(n_q, 0.0);
    double sqrt_eta = std::sqrt(cf.vp.eta);
    for (int b = 0; b < B; ++b) {
      for (int c = 0; c < p; ++c) dbeta[c] = cf.beta_draws[b][c] - cf.beta_hat[c];
      double sig2_b = cf.sigma2_draws[b];
      double sqrt_sig2_b = std::sqrt(sig2_b);

      for (int k = 0; k < n_q; ++k) {
        int gi = sc.orig_idx[k];
        double wt = sc.wts[k];
        double csum = 0.0;
        const auto& ites = sc.idx_te[k];
        const auto& ctes = sc.c_te[k];
        for (size_t t = 0; t < ites.size(); ++t) csum += ctes[t] * wtilde[ites[t]];
        double wk = csum + std::sqrt(sig2_b * sc.d_seq[k]) * xi_mat(b, gi);
        wtilde[k] = wk;

        double v0db = 0.0;
        for (int c = 0; c < p; ++c) v0db += sc.v0(k, c) * dbeta[c];
        double f_lf = sc.fhat[k] + v0db + wk;

        double z_obs = (wk / sqrt_sig2_b + sqrt_eta * zeta_mat(b, gi)) / std::sqrt(sc.d_obs[k]);
        double u = norm_cdf(z_obs);
        double u_innov = cf.emp_u_draws[b].quantile(u);
        double y_lf = sc.fhat[k] + v0db + std::sqrt(sig2_b * sc.d_obs[k]) * u_innov;
        pr.f_draws[b][gi] += wt * f_lf;
        pr.y_draws[b][gi] += wt * y_lf;
      }
    }
  }
  return pr;
}

// Hard-Partition Gaussian NNGP (and Global Stationary NNGP when passed single-cell tree)
// Exact hybrid joint sequential Vecchia draws (m_tr=16, m_te=16), plug-in vp
PredResult predict_gaussian_nngp_joint(const GEBTree& tree, const std::vector<CellFitBSP>& cells,
                                       const std::vector<Vec2>& qpts, const Mat& X_cov_te,
                                       int B, std::mt19937_64& rng,
                                       int m_tr = 16, int m_te = 16) {
  int n_te = static_cast<int>(qpts.size());
  int nl = static_cast<int>(tree.leaf_nodes.size());
  PredResult pr;
  pr.mean_f.assign(n_te, 0.0);
  pr.f_draws.assign(B, std::vector<double>(n_te, 0.0));
  pr.y_draws.assign(B, std::vector<double>(n_te, 0.0));

  std::vector<std::vector<int>> leaf_rows(nl);
  std::vector<std::vector<double>> leaf_wts(nl);
  for (int i = 0; i < n_te; ++i) {
    int lf = tree.assign(qpts[i]);
    leaf_rows[lf].push_back(i);
    leaf_wts[lf].push_back(1.0);
  }

  std::normal_distribution<double> norm01(0.0, 1.0);

  for (int lf = 0; lf < nl; ++lf) {
    if (leaf_rows[lf].empty()) continue;
    const auto& cf = cells[lf];
    LeafSeqCache sc = build_leaf_seq_cache(cf, leaf_rows[lf], leaf_wts[lf], qpts, X_cov_te, m_tr, m_te);
    int n_q = sc.n_q;
    for (int k = 0; k < n_q; ++k) pr.mean_f[sc.orig_idx[k]] = sc.fhat[k];

    double sig2 = cf.vp.sigma2;
    double sd_nug = std::sqrt(sig2 * cf.vp.eta);
    std::vector<double> wtilde(n_q, 0.0);
    for (int b = 0; b < B; ++b) {
      for (int k = 0; k < n_q; ++k) {
        int gi = sc.orig_idx[k];
        double csum = 0.0;
        const auto& ites = sc.idx_te[k];
        const auto& ctes = sc.c_te[k];
        for (size_t t = 0; t < ites.size(); ++t) csum += ctes[t] * wtilde[ites[t]];
        double wk = csum + std::sqrt(sig2 * sc.d_seq[k]) * norm01(rng);
        wtilde[k] = wk;
        double fb = sc.fhat[k] + wk;
        pr.f_draws[b][gi] = fb;
        pr.y_draws[b][gi] = fb + sd_nug * norm01(rng);
      }
    }
  }
  return pr;
}

// Cell-Wise Yeo-Johnson NNGP (hard GEB partition, cell-wise YJ marginal transform,
// exact hybrid joint sequential Vecchia draws m_tr=16, m_te=16 back-transformed to observation space)
inline double yj_forward(double y, double lam) {
  if (y >= 0.0) {
    if (std::abs(lam) < 1e-6) return std::log1p(y);
    return (std::pow(y + 1.0, lam) - 1.0) / lam;
  } else {
    double om = 2.0 - lam;
    if (std::abs(om) < 1e-6) return -std::log1p(-y);
    return -(std::pow(1.0 - y, om) - 1.0) / om;
  }
}

inline double yj_inverse(double z, double lam) {
  if (z >= 0.0) {
    if (std::abs(lam) < 1e-6) return std::expm1(std::min(z, 20.0));
    double base = std::max(1.0 + lam * z, 1e-8);
    return std::pow(base, 1.0 / lam) - 1.0;
  } else {
    double om = 2.0 - lam;
    if (std::abs(om) < 1e-6) return -std::expm1(std::min(-z, 20.0));
    double base = std::max(1.0 - om * z, 1e-8);
    return 1.0 - std::pow(base, 1.0 / om);
  }
}

inline double yj_log_jacobian(double y, double lam) {
  if (y >= 0.0) return (lam - 1.0) * std::log1p(y);
  return (1.0 - lam) * std::log1p(-y);
}

PredResult fit_predict_yj_nngp_joint(const GEBTree& tree, const std::vector<Vec2>& coords_tr,
                                     const std::vector<double>& y_tr, const Mat& X_cov_tr,
                                     const std::vector<Vec2>& coords_te, const Mat& X_cov_te,
                                     int B, int m_tr, int m_te, std::mt19937_64& rng) {
  int nl = static_cast<int>(tree.leaf_nodes.size());
  struct YJCell {
    double lam = 1.0;
    double shift = 0.0;
    double scale = 1.0;
    CellFitBSP cf;
  };
  std::vector<YJCell> wcells(nl);

  for (int lf = 0; lf < nl; ++lf) {
    const auto& nd = tree.nodes[tree.leaf_nodes[lf]];
    const auto& idx = nd.idx;
    int nc = static_cast<int>(idx.size());
    YJCell wc;
    std::vector<Vec2> cs;
    cs.reserve(nc);
    std::vector<double> yc(nc);
    double mean_y = 0.0, var_y = 0.0;
    for (int i = 0; i < nc; ++i) {
      cs.push_back(coords_tr[idx[i]]);
      yc[i] = y_tr[idx[i]];
      mean_y += yc[i];
    }
    mean_y /= std::max(nc, 1);
    for (double v : yc) var_y += (v - mean_y) * (v - mean_y);
    wc.shift = mean_y;
    wc.scale = std::max(std::sqrt(var_y / std::max(nc - 1, 1)), 1e-3);

    std::vector<double> ys(nc);
    for (int i = 0; i < nc; ++i) ys[i] = (yc[i] - wc.shift) / wc.scale;
    Mat Xc_cov = slice_rows(X_cov_tr, idx);
    Mat Phi = build_wendland_design(cs, nd.bbox, Xc_cov, 3);
    int p = Phi.c;
    int d_cov = Xc_cov.c;
    int cov_start = p - d_cov;

    // Profile lambda in [-0.2, 1.5] via NIG marginal likelihood + Jacobian
    Mat V_inv_base(p, p, 0.0);
    for (int i = 0; i < nc; ++i)
      for (int j = 0; j < p; ++j)
        for (int k = j; k < p; ++k) V_inv_base(j, k) += Phi(i, j) * Phi(i, k);
    for (int j = 0; j < p; ++j) {
      V_inv_base(j, j) += 1e-2;
      for (int k = 0; k < j; ++k) V_inv_base(j, k) = V_inv_base(k, j);
    }
    Mat L_nig;
    cholesky(V_inv_base, L_nig);
    double log_det_V_inv = 0.0;
    for (int j = 0; j < p; ++j) log_det_V_inv += 2.0 * std::log(L_nig(j, j));
    double log_det_V0_inv = p * std::log(1e-2);
    double an = 1.0 + 0.5 * nc;
    constexpr double LOG_2PI = 1.8378770664093453;

    double best_obj = -std::numeric_limits<double>::infinity();
    double best_lam = 1.0;
    std::vector<double> z(nc), Xtz(p);
    for (int li = 0; li <= 17; ++li) {
      double lam = -0.2 + 0.1 * li;
      double sum_jac = 0.0, ztz = 0.0;
      std::fill(Xtz.begin(), Xtz.end(), 0.0);
      for (int i = 0; i < nc; ++i) {
        double zi = yj_forward(ys[i], lam);
        z[i] = zi;
        ztz += zi * zi;
        sum_jac += yj_log_jacobian(ys[i], lam);
        for (int j = 0; j < p; ++j) Xtz[j] += Phi(i, j) * zi;
      }
      auto zsol = solve_chol_lower(L_nig, Xtz);
      double quad = 0.0;
      for (double v : zsol) quad += v * v;
      double bn = 1.0 + 0.5 * std::max(ztz - quad, 1e-12);
      double nig_ll = 0.5 * (log_det_V0_inv - log_det_V_inv) - an * std::log(bn) +
                      std::lgamma(an) - 0.5 * nc * LOG_2PI;
      double obj = nig_ll + sum_jac;
      if (obj > best_obj) { best_obj = obj; best_lam = lam; }
    }
    wc.lam = best_lam;
    for (int i = 0; i < nc; ++i) z[i] = yj_forward(ys[i], wc.lam);

    // Fit cell in warped z-space with plug-in NNGP
    Mat A0(p, p, 0.0);
    std::fill(Xtz.begin(), Xtz.end(), 0.0);
    for (int i = 0; i < nc; ++i) {
      for (int j = 0; j < p; ++j) {
        Xtz[j] += Phi(i, j) * z[i];
        for (int k = j; k < p; ++k) A0(j, k) += Phi(i, j) * Phi(i, k);
      }
    }
    for (int j = 0; j < p; ++j) {
      A0(j, j) += (j == 0 ? 1e-6 : (j >= cov_start ? 1e-4 : 1e-2));
      for (int k = 0; k < j; ++k) A0(j, k) = A0(k, j);
    }
    Mat P0 = invert_spd(A0);
    std::vector<double> beta_hat(p, 0.0);
    for (int j = 0; j < p; ++j)
      for (int k = 0; k < p; ++k) beta_hat[j] += P0(j, k) * Xtz[k];
    std::vector<double> cres(nc, 0.0);
    for (int i = 0; i < nc; ++i) {
      double fit = 0.0;
      for (int j = 0; j < p; ++j) fit += Phi(i, j) * beta_hat[j];
      cres[i] = z[i] - fit;
    }

    CellFitBSP cf;
    cf.bbox = nd.bbox;
    cf.n = nc;
    cf.p = p;
    cf.n_knots_1d = 3;
    cf.d_cov = d_cov;
    cf.m_nn = m_tr;
    cf.use_nngp = true;
    cf.coords = std::move(cs);
    cf.Phi_tr = std::move(Phi);
    cf.coarse_res = std::move(cres);
    cf.beta_hat = std::move(beta_hat);
    cf.grid.build(cf.coords, cf.bbox, 8);
    cf.vp = estimate_vecchia_params(cf.coords, cf.coarse_res, cf.bbox, std::min(12, m_tr), 400);
    wc.cf = std::move(cf);
    wcells[lf] = std::move(wc);
  }

  int n_te = static_cast<int>(coords_te.size());
  PredResult pr;
  pr.mean_f.assign(n_te, 0.0);
  pr.f_draws.assign(B, std::vector<double>(n_te, 0.0));
  pr.y_draws.assign(B, std::vector<double>(n_te, 0.0));

  std::vector<std::vector<int>> leaf_rows(nl);
  std::vector<std::vector<double>> leaf_wts(nl);
  for (int i = 0; i < n_te; ++i) {
    int lf = tree.assign(coords_te[i]);
    leaf_rows[lf].push_back(i);
    leaf_wts[lf].push_back(1.0);
  }

  std::normal_distribution<double> norm01(0.0, 1.0);
  for (int lf = 0; lf < nl; ++lf) {
    if (leaf_rows[lf].empty()) continue;
    const auto& wc = wcells[lf];
    const auto& cf = wc.cf;
    LeafSeqCache sc = build_leaf_seq_cache(cf, leaf_rows[lf], leaf_wts[lf], coords_te, X_cov_te, m_tr, m_te);
    int n_q = sc.n_q;
    double sig2 = cf.vp.sigma2;
    double sd_nug = std::sqrt(sig2 * cf.vp.eta);
    std::vector<double> wtilde(n_q, 0.0), f_sum(n_q, 0.0);
    static constexpr double gh9_z[9] = {
      -4.512745863399783, -3.205429002856470, -2.076847978677830,
      -1.023255663789133,  0.000000000000000,  1.023255663789133,
       2.076847978677830,  3.205429002856470,  4.512745863399783
    };
    static constexpr double gh9_w[9] = {
      2.234584400774652e-05, 2.789141321231766e-03, 4.991640676521788e-02,
      2.440975028949394e-01, 4.063492063492063e-01, 2.440975028949394e-01,
      4.991640676521788e-02, 2.789141321231766e-03, 2.234584400774652e-05
    };
    for (int b = 0; b < B; ++b) {
      for (int k = 0; k < n_q; ++k) {
        int gi = sc.orig_idx[k];
        double csum = 0.0;
        const auto& ites = sc.idx_te[k];
        const auto& ctes = sc.c_te[k];
        for (size_t t = 0; t < ites.size(); ++t) csum += ctes[t] * wtilde[ites[t]];
        double wk = csum + std::sqrt(sig2 * sc.d_seq[k]) * norm01(rng);
        wtilde[k] = wk;
        double zf = sc.fhat[k] + wk;
        double zy = zf + sd_nug * norm01(rng);
        double ef_std = 0.0;
        for (int q = 0; q < 9; ++q) {
          ef_std += gh9_w[q] * yj_inverse(zf + sd_nug * gh9_z[q], wc.lam);
        }
        double fb = wc.shift + wc.scale * ef_std;
        double yb = wc.shift + wc.scale * yj_inverse(zy, wc.lam);
        pr.f_draws[b][gi] = fb;
        pr.y_draws[b][gi] = yb;
        f_sum[k] += fb;
      }
    }
    for (int k = 0; k < n_q; ++k) {
      pr.mean_f[sc.orig_idx[k]] = f_sum[k] / B;
    }
  }
  return pr;
}

// =========================================================================
// Data Generators (Exact Cholesky for Suites 1-4; Exact m=24 Vecchia for CONUS)
// =========================================================================

struct SimData {
  std::vector<Vec2> coords_tr, coords_te;
  Mat X_cov_tr, X_cov_te;
  std::vector<double> y_tr, f_tr, mu_tr, f_te, mu_te, y_te;
  std::vector<int> reg_tr, reg_te;
  int n_regimes = 2;
  std::vector<double> areal_true;
};

// Exact Cholesky GP simulation for Matern-3/2 field
std::vector<double> matern32_draw(const std::vector<Vec2>& pts, double sigma, double ell,
                                  std::mt19937_64& rng) {
  int m = static_cast<int>(pts.size());
  std::vector<double> w(m, 0.0);
  if (m == 0) return w;
  Mat K(m, m, 0.0);
  double s2 = sigma * sigma;
  double c = 1.7320508075688772 / ell;
  for (int i = 0; i < m; ++i) {
    K(i, i) = s2 + 1e-7;
    for (int j = i + 1; j < m; ++j) {
      double d = c * dist2d(pts[i], pts[j]);
      double v = s2 * (1.0 + d) * std::exp(-d);
      K(i, j) = K(j, i) = v;
    }
  }
  cholesky_upper_inplace(K);
  std::normal_distribution<double> norm(0.0, 1.0);
  std::vector<double> z(m);
  for (int i = 0; i < m; ++i) z[i] = norm(rng);
  for (int i = 0; i < m; ++i) {
    double zi = z[i];
    const double* Ui = &K.a[i * m];
    for (int j = i; j < m; ++j) w[j] += Ui[j] * zi;
  }
  return w;
}

// Exact Cholesky GP simulation for Suite 2 nonstationary blended kernel
std::vector<double> suite2_nonstat_draw(const std::vector<Vec2>& pts, std::mt19937_64& rng) {
  int m = static_cast<int>(pts.size());
  std::vector<double> w(m, 0.0);
  if (m == 0) return w;
  auto alpha_fn = [](double x) { return 1.0 / (1.0 + std::exp(-8.0 * (x - 0.5))); };
  std::vector<double> s1(m), s2(m);
  for (int i = 0; i < m; ++i) {
    double a = alpha_fn(pts[i].x);
    s1[i] = 0.75 * std::sqrt(1.0 - a);
    s2[i] = 1.25 * std::sqrt(a);
  }

  constexpr double c_lo = 1.7320508075688772 / 0.18;
  constexpr double c_hi = 1.7320508075688772 / 0.08;
  Mat K(m, m, 0.0);
  for (int i = 0; i < m; ++i) {
    K(i, i) = s1[i] * s1[i] + s2[i] * s2[i] + 1e-7;
    double xi = pts[i].x, yi = pts[i].y, s1i = s1[i], s2i = s2[i];
    double* __restrict__ Ki = K.a.data() + static_cast<size_t>(i) * m;
    for (int j = i + 1; j < m; ++j) {
      double dx = xi - pts[j].x, dy = yi - pts[j].y;
      double d = std::sqrt(dx * dx + dy * dy);
      double dl = c_lo * d, dh = c_hi * d;
      Ki[j] = (s1i * s1[j]) * ((1.0 + dl) * std::exp(-dl))
            + (s2i * s2[j]) * ((1.0 + dh) * std::exp(-dh));
    }
  }
  cholesky_upper_inplace(K);
  std::normal_distribution<double> norm(0.0, 1.0);
  std::vector<double> z(m);
  for (int i = 0; i < m; ++i) z[i] = norm(rng);
  for (int i = 0; i < m; ++i) {
    double zi = z[i];
    const double* Ui = &K.a[i * m];
    for (int j = i; j < m; ++j) w[j] += Ui[j] * zi;
  }
  return w;
}

// Fast exact m=24 sequential Matern-3/2 Vecchia GP generator (for large n >= 2000 & CONUS)
std::vector<double> matern32_seq_draw(const std::vector<Vec2>& pts, double sigma, double ell,
                                      const BBox& bb, int m_nn, std::mt19937_64& rng) {
  int n = static_cast<int>(pts.size());
  std::vector<double> w(n, 0.0);
  if (n == 0) return w;

  std::vector<int> ord(n);
  std::iota(ord.begin(), ord.end(), 0);
  std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) {
    return (pts[a].x + 0.37 * pts[a].y) < (pts[b].x + 0.37 * pts[b].y);
  });
  std::vector<Vec2> opts(n);
  for (int i = 0; i < n; ++i) opts[i] = pts[ord[i]];

  SpatialGrid2D grid;
  grid.build(opts, bb, 6);
  std::vector<int> nbrs;
  std::vector<std::pair<double, int>> scratch;
  scratch.reserve(m_nn + 32);
  std::normal_distribution<double> norm(0.0, 1.0);

  double s2 = sigma * sigma;
  double A[28 * 28], k0[28], bvec[28];
  std::vector<double> w_ord(n, 0.0);
  for (int i = 0; i < n; ++i) {
    if (i == 0) {
      w_ord[0] = sigma * norm(rng);
      continue;
    }
    grid.knn_into(opts[i], m_nn, nbrs, scratch, i, i);
    int k = static_cast<int>(nbrs.size());
    if (k == 0) {
      w_ord[i] = sigma * norm(rng);
      continue;
    }
    for (int a = 0; a < k; ++a) {
      int ia = nbrs[a];
      k0[a] = matern32_corr(dist2d(opts[i], opts[ia]), ell);
      A[a * k + a] = 1.0 + 1e-7;
      for (int b = a + 1; b < k; ++b) {
        int ib = nbrs[b];
        double c = matern32_corr(dist2d(opts[ia], opts[ib]), ell);
        A[a * k + b] = A[b * k + a] = c;
      }
    }
    solve_small_spd_safe<28>(k, A, k0, bvec);
    double mean_w = 0.0, qd = 0.0;
    for (int a = 0; a < k; ++a) {
      mean_w += bvec[a] * w_ord[nbrs[a]];
      qd += bvec[a] * k0[a];
    }
    double d_lat = std::max(1.0 - qd, 1e-6);
    w_ord[i] = mean_w + std::sqrt(s2 * d_lat) * norm(rng);
  }
  for (int i = 0; i < n; ++i) w[ord[i]] = w_ord[i];
  return w;
}

SimData simulate_suite(int suite_id, int n_tr, int g1d, uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> unif(0.0, 1.0);
  SimData dat;
  dat.coords_tr.resize(n_tr);
  for (int i = 0; i < n_tr; ++i) dat.coords_tr[i] = {unif(rng), unif(rng)};
  for (int ix = 0; ix < g1d; ++ix) {
    for (int iy = 0; iy < g1d; ++iy) {
      double x = 0.025 + 0.95 * ix / (g1d - 1.0);
      double y = 0.025 + 0.95 * iy / (g1d - 1.0);
      dat.coords_te.push_back({x, y});
    }
  }
  int n_te = static_cast<int>(dat.coords_te.size());
  int n_tot = n_tr + n_te;
  std::vector<Vec2> all_pts;
  all_pts.reserve(n_tot);
  all_pts.insert(all_pts.end(), dat.coords_tr.begin(), dat.coords_tr.end());
  all_pts.insert(all_pts.end(), dat.coords_te.begin(), dat.coords_te.end());

  std::vector<double> mu_all(n_tot, 0.0), f_all(n_tot, 0.0), y_all(n_tot, 0.0);
  std::vector<int> reg_all(n_tot, 0);

  std::gamma_distribution<double> gam(1.5, 1.0);
  std::gamma_distribution<double> chi4(2.0, 2.0);
  std::normal_distribution<double> norm(0.0, 1.0);

  // Heavy-tailed right-skewed noise (beyond A1 4+delta moments; stress test)
  auto skew_eps = [&](double tau) {
    double g = (gam(rng) - 1.5) / std::sqrt(1.5);
    double t4 = (norm(rng) / std::sqrt(chi4(rng) / 4.0)) / std::sqrt(2.0);
    return tau * (0.75 * g + 0.25 * t4) / std::sqrt(0.75 * 0.75 + 0.25 * 0.25);
  };

  // Suite 3 extreme right-tailed convective noise (shifted LogNormal + Lomax(3.4))
  const double sln = 0.85;
  const double mu_ln = std::exp(0.5 * sln * sln);
  const double var_ln = (std::exp(sln * sln) - 1.0) * std::exp(sln * sln);
  const double sd_ln = std::sqrt(var_ln);
  const double alpha_par = 3.4;
  const double mu_par = 1.0 / (alpha_par - 1.0);
  const double var_par = alpha_par / ((alpha_par - 1.0) * (alpha_par - 1.0) * (alpha_par - 2.0));
  const double sd_par = std::sqrt(var_par);

  auto extreme_eps = [&](double tau) {
    double u = unif(rng);
    double z;
    if (u < 0.88) {
      z = (std::exp(sln * norm(rng)) - mu_ln) / sd_ln;
    } else {
      double v = std::max(unif(rng), 1e-12);
      double lomax = std::pow(v, -1.0 / alpha_par) - 1.0;
      z = (lomax - mu_par) / sd_par;
    }
    return tau * z;
  };

  constexpr double TWO_PI = 6.283185307179586;

  if (suite_id == 0 || suite_id == 2) {
    dat.n_regimes = 2;
    dat.X_cov_tr = Mat(n_tr, 0);
    dat.X_cov_te = Mat(n_te, 0);
    std::vector<int> idx1, idx2;
    std::vector<Vec2> p1, p2;
    for (int i = 0; i < n_tot; ++i) {
      if (all_pts[i].x <= 0.5) { reg_all[i] = 0; idx1.push_back(i); p1.push_back(all_pts[i]); }
      else { reg_all[i] = 1; idx2.push_back(i); p2.push_back(all_pts[i]); }
    }
    auto w1 = matern32_draw(p1, 0.85, 0.14, rng);
    auto w2 = matern32_draw(p2, 1.15, 0.09, rng);
    double tau1 = (suite_id == 0) ? 0.45 : 0.65;
    double tau2 = (suite_id == 0) ? 0.65 : 0.95;

    for (size_t k = 0; k < idx1.size(); ++k) {
      int i = idx1[k];
      double mu = 1.5 + 0.8 * std::sin(TWO_PI * all_pts[i].y) + 0.5 * all_pts[i].x;
      mu_all[i] = mu;
      f_all[i] = mu + w1[k];
      y_all[i] = f_all[i] + ((suite_id == 0) ? skew_eps(tau1) : extreme_eps(tau1));
    }
    for (size_t k = 0; k < idx2.size(); ++k) {
      int i = idx2[k];
      double mu = -1.2 + 0.6 * std::cos(TWO_PI * all_pts[i].x) - 0.7 * all_pts[i].y;
      mu_all[i] = mu;
      f_all[i] = mu + w2[k];
      y_all[i] = f_all[i] + ((suite_id == 0) ? skew_eps(tau2) : extreme_eps(tau2));
    }
  } else if (suite_id == 1) {
    dat.n_regimes = 2;
    dat.X_cov_tr = Mat(n_tr, 0);
    dat.X_cov_te = Mat(n_te, 0);
    auto w_blend = suite2_nonstat_draw(all_pts, rng);
    for (int i = 0; i < n_tot; ++i) {
      double x = all_pts[i].x, y = all_pts[i].y;
      reg_all[i] = (x <= 0.5) ? 0 : 1;
      double alpha = 1.0 / (1.0 + std::exp(-8.0 * (x - 0.5)));
      double mu = 1.2 * std::sin(1.5 * TWO_PI * x) + 0.7 * std::cos(TWO_PI * y);
      double tau = 0.35 + 0.45 * alpha;
      mu_all[i] = mu;
      f_all[i] = mu + w_blend[i];
      y_all[i] = f_all[i] + skew_eps(tau);
    }
  } else {
    dat.n_regimes = 4;
    Mat X_all(n_tot, 2, 0.0);
    std::array<std::vector<int>, 4> ridx;
    std::array<std::vector<Vec2>, 4> rpts;
    for (int i = 0; i < n_tot; ++i) {
      double x = all_pts[i].x, y = all_pts[i].y;
      X_all(i, 0) = 0.5 * std::sin(TWO_PI * x) + 0.75 * norm(rng);
      X_all(i, 1) = 0.5 * std::cos(TWO_PI * y) + 0.75 * norm(rng);
      int r = 0;
      if (x <= 0.5) r = (y <= 0.45) ? 0 : 1;
      else r = (y <= 0.55) ? 2 : 3;
      reg_all[i] = r;
      ridx[r].push_back(i);
      rpts[r].push_back(all_pts[i]);
    }
    const double sig_r[4] = {0.75, 1.05, 1.20, 0.85};
    const double ell_r[4] = {0.14, 0.10, 0.08, 0.13};
    const double tau_r[4] = {0.40, 0.55, 0.70, 0.50};
    for (int r = 0; r < 4; ++r) {
      auto wr = matern32_draw(rpts[r], sig_r[r], ell_r[r], rng);
      for (size_t k = 0; k < ridx[r].size(); ++k) {
        int i = ridx[r][k];
        double x = all_pts[i].x, y = all_pts[i].y;
        double mu = 0.0;
        if (r == 0) mu = 1.6 + 0.6 * x + 0.4 * std::sin(TWO_PI * y);
        else if (r == 1) mu = -0.8 + 0.5 * std::cos(TWO_PI * x) + 0.4 * y;
        else if (r == 2) mu = -1.7 - 0.5 * x + 0.6 * std::sin(TWO_PI * y);
        else mu = 1.1 + 0.4 * std::cos(TWO_PI * x) - 0.5 * y;
        double cov_eff = 0.9 * X_all(i, 0) - 0.7 * X_all(i, 1);
        mu_all[i] = mu + cov_eff;
        f_all[i] = mu_all[i] + wr[k];
        y_all[i] = f_all[i] + skew_eps(tau_r[r]);
      }
    }
    dat.X_cov_tr = Mat(n_tr, 2, 0.0);
    dat.X_cov_te = Mat(n_te, 2, 0.0);
    for (int i = 0; i < n_tr; ++i) {
      dat.X_cov_tr(i, 0) = X_all(i, 0);
      dat.X_cov_tr(i, 1) = X_all(i, 1);
    }
    for (int i = 0; i < n_te; ++i) {
      dat.X_cov_te(i, 0) = X_all(n_tr + i, 0);
      dat.X_cov_te(i, 1) = X_all(n_tr + i, 1);
    }
  }

  dat.mu_tr.assign(mu_all.begin(), mu_all.begin() + n_tr);
  dat.f_tr.assign(f_all.begin(), f_all.begin() + n_tr);
  dat.y_tr.assign(y_all.begin(), y_all.begin() + n_tr);
  dat.mu_te.assign(mu_all.begin() + n_tr, mu_all.end());
  dat.f_te.assign(f_all.begin() + n_tr, f_all.end());
  dat.y_te.assign(y_all.begin() + n_tr, y_all.end());
  dat.reg_tr.assign(reg_all.begin(), reg_all.begin() + n_tr);
  dat.reg_te.assign(reg_all.begin() + n_tr, reg_all.end());

  dat.areal_true.assign(dat.n_regimes, 0.0);
  std::vector<int> rcnt(dat.n_regimes, 0);
  for (int i = 0; i < n_te; ++i) {
    int r = dat.reg_te[i];
    dat.areal_true[r] += dat.f_te[i];
    ++rcnt[r];
  }
  for (int r = 0; r < dat.n_regimes; ++r) {
    if (rcnt[r] > 0) dat.areal_true[r] /= rcnt[r];
  }
  return dat;
}

// CONUS Orographic Hydroclimate Application (n=10000, n_te=2000) using exact m=24 sequential GP
SimData simulate_conus_precip(int n_tr, int n_te, bool block_holdout, uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> unif(0.0, 1.0);
  std::normal_distribution<double> norm(0.0, 1.0);

  SimData dat;
  dat.n_regimes = 4;

  auto in_holdout_block = [&](const Vec2& p) {
    return p.x >= 0.60 && p.x <= 0.75 && p.y >= 0.45 && p.y <= 0.60;
  };

  if (!block_holdout) {
    dat.coords_tr.resize(n_tr);
    dat.coords_te.resize(n_te);
    for (int i = 0; i < n_tr; ++i) dat.coords_tr[i] = {unif(rng), unif(rng)};
    for (int i = 0; i < n_te; ++i) dat.coords_te[i] = {unif(rng), unif(rng)};
  } else {
    dat.coords_tr.reserve(n_tr);
    dat.coords_te.reserve(n_te);
    while (static_cast<int>(dat.coords_tr.size()) < n_tr) {
      Vec2 p{unif(rng), unif(rng)};
      if (!in_holdout_block(p)) dat.coords_tr.push_back(p);
    }
    while (static_cast<int>(dat.coords_te.size()) < n_te) {
      Vec2 p{0.60 + 0.15 * unif(rng), 0.45 + 0.15 * unif(rng)};
      dat.coords_te.push_back(p);
    }
  }

  int n_tot = n_tr + n_te;
  std::vector<Vec2> all_pts;
  all_pts.reserve(n_tot);
  all_pts.insert(all_pts.end(), dat.coords_tr.begin(), dat.coords_tr.end());
  all_pts.insert(all_pts.end(), dat.coords_te.begin(), dat.coords_te.end());

  std::array<std::vector<int>, 4> ridx;
  std::array<std::vector<Vec2>, 4> rpts;
  std::vector<int> reg_all(n_tot, 0);
  for (int i = 0; i < n_tot; ++i) {
    double x = all_pts[i].x, y = all_pts[i].y;
    int r = 0;
    if (x <= 0.12) r = 0;
    else if (x <= 0.35) r = 1;
    else if (x > 0.48 && y < 0.42) r = 3;
    else r = 2;
    reg_all[i] = r;
    ridx[r].push_back(i);
    rpts[r].push_back(all_pts[i]);
  }

  const double sig_r[4] = {0.95, 0.65, 0.85, 1.25};
  const double ell_r[4] = {0.08, 0.12, 0.15, 0.09};
  const double tau_r[4] = {0.75, 0.45, 0.65, 1.05};
  BBox unit_bb{0.0, 1.0, 0.0, 1.0};

  std::vector<double> w_all(n_tot, 0.0);
  for (int r = 0; r < 4; ++r) {
    auto wr = matern32_seq_draw(rpts[r], sig_r[r], ell_r[r], unit_bb, 24, rng);
    for (size_t k = 0; k < ridx[r].size(); ++k) {
      w_all[ridx[r][k]] = wr[k];
    }
  }

  const double sln = 0.85;
  const double mu_ln = std::exp(0.5 * sln * sln);
  const double sd_ln = std::sqrt((std::exp(sln * sln) - 1.0) * std::exp(sln * sln));
  const double alpha_par = 3.4;
  const double mu_par = 1.0 / (alpha_par - 1.0);
  const double sd_par = std::sqrt(alpha_par / ((alpha_par - 1.0) * (alpha_par - 1.0) * (alpha_par - 2.0)));
  auto extreme_eps = [&](double tau) {
    double u = unif(rng);
    double z;
    if (u < 0.88) z = (std::exp(sln * norm(rng)) - mu_ln) / sd_ln;
    else z = ((std::pow(std::max(unif(rng), 1e-12), -1.0 / alpha_par) - 1.0) - mu_par) / sd_par;
    return tau * z;
  };

  Mat X_all(n_tot, 2, 0.0);
  std::vector<double> mu_all(n_tot, 0.0), f_all(n_tot, 0.0), y_all(n_tot, 0.0);
  constexpr double TWO_PI = 6.283185307179586;

  for (int i = 0; i < n_tot; ++i) {
    double x = all_pts[i].x, y = all_pts[i].y;
    double elev = 1.3 * std::exp(-((x - 0.11) * (x - 0.11)) / 0.0025)
                + 1.8 * std::exp(-((x - 0.34) * (x - 0.34)) / 0.0060)
                + 0.6 * std::exp(-((x - 0.78) * (x - 0.78) + (y - 0.45) * (y - 0.45)) / 0.025)
                + 0.35 * norm(rng) - 0.6;
    double d_coast = std::min({x, 1.0 - x, y});
    double coast_prox = std::exp(-d_coast / 0.15) - 0.35 + 0.25 * norm(rng);
    X_all(i, 0) = elev;
    X_all(i, 1) = coast_prox;

    int r = reg_all[i];
    double mu = 0.0;
    if (r == 0) mu = 1.65 + 0.55 * std::sin(TWO_PI * y) - 0.4 * x;
    else if (r == 1) mu = -1.15 + 0.35 * std::cos(TWO_PI * y) + 0.5 * (x - 0.22);
    else if (r == 3) mu = 1.45 + 0.55 * std::sin(TWO_PI * x) - 0.6 * y;
    else mu = -0.10 + 0.40 * std::cos(TWO_PI * x) + 0.35 * std::sin(TWO_PI * y);
    mu_all[i] = mu + 0.45 * elev + 0.55 * coast_prox;
    f_all[i] = mu_all[i] + w_all[i];
    y_all[i] = f_all[i] + extreme_eps(tau_r[r]);
  }

  dat.X_cov_tr = Mat(n_tr, 2, 0.0);
  dat.X_cov_te = Mat(n_te, 2, 0.0);
  for (int i = 0; i < n_tr; ++i) {
    dat.X_cov_tr(i, 0) = X_all(i, 0);
    dat.X_cov_tr(i, 1) = X_all(i, 1);
  }
  for (int i = 0; i < n_te; ++i) {
    dat.X_cov_te(i, 0) = X_all(n_tr + i, 0);
    dat.X_cov_te(i, 1) = X_all(n_tr + i, 1);
  }
  dat.mu_tr.assign(mu_all.begin(), mu_all.begin() + n_tr);
  dat.f_tr.assign(f_all.begin(), f_all.begin() + n_tr);
  dat.y_tr.assign(y_all.begin(), y_all.begin() + n_tr);
  dat.mu_te.assign(mu_all.begin() + n_tr, mu_all.end());
  dat.f_te.assign(f_all.begin() + n_tr, f_all.end());
  dat.y_te.assign(y_all.begin() + n_tr, y_all.end());
  dat.reg_tr.assign(reg_all.begin(), reg_all.begin() + n_tr);
  dat.reg_te.assign(reg_all.begin() + n_tr, reg_all.end());

  dat.areal_true.assign(dat.n_regimes, 0.0);
  std::vector<int> rcnt(dat.n_regimes, 0);
  for (int i = 0; i < n_te; ++i) {
    int r = dat.reg_te[i];
    dat.areal_true[r] += dat.f_te[i];
    ++rcnt[r];
  }
  for (int r = 0; r < dat.n_regimes; ++r) {
    if (rcnt[r] > 0) dat.areal_true[r] /= rcnt[r];
  }
  return dat;
}

// =========================================================================
// True Oracle GP (exact true mean mu(s, X_cov), true Matern-3/2, exact Cholesky)
// =========================================================================

PredResult predict_true_oracle_gp(int suite_id, const SimData& dat, int B, std::mt19937_64& rng) {
  int n_tr = static_cast<int>(dat.coords_tr.size());
  int n_te = static_cast<int>(dat.coords_te.size());
  PredResult pr;
  pr.mean_f.assign(n_te, 0.0);
  pr.f_draws.assign(B, std::vector<double>(n_te, 0.0));
  pr.y_draws.assign(B, std::vector<double>(n_te, 0.0));
  std::normal_distribution<double> norm01(0.0, 1.0);

  auto eval_regime = [&](const std::vector<int>& tr_idx, const std::vector<int>& te_idx,
                         double sigma, double ell, double tau) {
    int m_tr = static_cast<int>(tr_idx.size());
    int m_te = static_cast<int>(te_idx.size());
    if (m_tr == 0 || m_te == 0) return;

    std::vector<double> res_tr(m_tr, 0.0);
    for (int i = 0; i < m_tr; ++i) res_tr[i] = dat.y_tr[tr_idx[i]] - dat.mu_tr[tr_idx[i]];

    Mat K(m_tr, m_tr, 0.0);
    double s2 = sigma * sigma;
    double t2 = tau * tau;
    double c = 1.7320508075688772 / ell;
    for (int i = 0; i < m_tr; ++i) {
      K(i, i) = s2 + t2 + 1e-7;
      for (int j = i + 1; j < m_tr; ++j) {
        double d = c * dist2d(dat.coords_tr[tr_idx[i]], dat.coords_tr[tr_idx[j]]);
        double v = s2 * (1.0 + d) * std::exp(-d);
        K(i, j) = K(j, i) = v;
      }
    }
    cholesky_upper_inplace(K);
    auto y1 = solve_upper_transpose(K, res_tr);
    auto alpha = solve_upper(K, y1);

    Mat V_te(m_tr, m_te, 0.0);
    Mat K_star(m_tr, m_te, 0.0);
    for (int i = 0; i < m_tr; ++i) {
      for (int j = 0; j < m_te; ++j) {
        double d = c * dist2d(dat.coords_tr[tr_idx[i]], dat.coords_te[te_idx[j]]);
        double v = s2 * (1.0 + d) * std::exp(-d);
        K_star(i, j) = v;
        V_te(i, j) = v;
      }
    }
    // Contiguous multi-RHS solve U^T V_te = K_star
    for (int i = 0; i < m_tr; ++i) {
      double inv_d = 1.0 / K(i, i);
      double* Vi = &V_te.a[i * m_te];
      for (int j = 0; j < m_te; ++j) Vi[j] *= inv_d;
      const double* Ki = &K.a[i * m_tr];
      for (int k = i + 1; k < m_tr; ++k) {
        double uik = Ki[k];
        double* Vk = &V_te.a[k * m_te];
        for (int j = 0; j < m_te; ++j) Vk[j] -= uik * Vi[j];
      }
    }

    Mat Sigma_post(m_te, m_te, 0.0);
    for (int i = 0; i < m_te; ++i) {
      double k_alpha = 0.0;
      for (int r = 0; r < m_tr; ++r) k_alpha += K_star(r, i) * alpha[r];
      pr.mean_f[te_idx[i]] = dat.mu_te[te_idx[i]] + k_alpha;
      for (int j = i; j < m_te; ++j) {
        double d = c * dist2d(dat.coords_te[te_idx[i]], dat.coords_te[te_idx[j]]);
        Sigma_post(i, j) = s2 * (1.0 + d) * std::exp(-d);
      }
    }
    // Subtract V_te^T V_te in r-outer cache-friendly pass
    for (int r = 0; r < m_tr; ++r) {
      const double* Vr = &V_te.a[r * m_te];
      for (int i = 0; i < m_te; ++i) {
        double vri = Vr[i];
        double* Si = &Sigma_post.a[i * m_te];
        for (int j = i; j < m_te; ++j) Si[j] -= vri * Vr[j];
      }
    }
    for (int i = 0; i < m_te; ++i) {
      Sigma_post(i, i) = std::max(Sigma_post(i, i), 1e-6);
      for (int j = 0; j < i; ++j) Sigma_post(i, j) = Sigma_post(j, i);
    }
    cholesky_upper_inplace(Sigma_post);

    std::vector<double> z(m_te);
    for (int b = 0; b < B; ++b) {
      for (int i = 0; i < m_te; ++i) z[i] = norm01(rng);
      std::vector<double> draw_f(m_te, 0.0);
      for (int i = 0; i < m_te; ++i) {
        double zi = z[i];
        const double* Ui = &Sigma_post.a[i * m_te];
        for (int j = i; j < m_te; ++j) draw_f[j] += Ui[j] * zi;
      }
      for (int i = 0; i < m_te; ++i) {
        int gid = te_idx[i];
        double fb = pr.mean_f[gid] + draw_f[i];
        pr.f_draws[b][gid] = fb;
        pr.y_draws[b][gid] = fb + tau * norm01(rng);
      }
    }
  };

  if (suite_id == 0 || suite_id == 2) {
    double tau1 = (suite_id == 0) ? 0.45 : 0.65;
    double tau2 = (suite_id == 0) ? 0.65 : 0.95;
    std::vector<int> tr0, tr1, te0, te1;
    for (int i = 0; i < n_tr; ++i) (dat.reg_tr[i] == 0 ? tr0 : tr1).push_back(i);
    for (int i = 0; i < n_te; ++i) (dat.reg_te[i] == 0 ? te0 : te1).push_back(i);
    eval_regime(tr0, te0, 0.85, 0.14, tau1);
    eval_regime(tr1, te1, 1.15, 0.09, tau2);
  } else if (suite_id == 1) {
    std::vector<double> res_tr(n_tr, 0.0);
    for (int i = 0; i < n_tr; ++i) res_tr[i] = dat.y_tr[i] - dat.mu_tr[i];

    auto alpha_tr = [&](double x) { return 1.0 / (1.0 + std::exp(-8.0 * (x - 0.5))); };
    std::vector<double> alp_tr(n_tr), alp_te(n_te), s1_tr(n_tr), s2_tr(n_tr), s1_te(n_te), s2_te(n_te);
    for (int i = 0; i < n_tr; ++i) {
      alp_tr[i] = alpha_tr(dat.coords_tr[i].x);
      s1_tr[i] = 0.75 * std::sqrt(1.0 - alp_tr[i]);
      s2_tr[i] = 1.25 * std::sqrt(alp_tr[i]);
    }
    for (int i = 0; i < n_te; ++i) {
      alp_te[i] = alpha_tr(dat.coords_te[i].x);
      s1_te[i] = 0.75 * std::sqrt(1.0 - alp_te[i]);
      s2_te[i] = 1.25 * std::sqrt(alp_te[i]);
    }

    constexpr double c_lo = 1.7320508075688772 / 0.18;
    constexpr double c_hi = 1.7320508075688772 / 0.08;
    auto cov_ns = [](const Vec2& a, const Vec2& b, double a1, double a2, double b1, double b2) {
      double d = dist2d(a, b);
      double dl = c_lo * d, dh = c_hi * d;
      return (a1 * b1) * ((1.0 + dl) * std::exp(-dl)) + (a2 * b2) * ((1.0 + dh) * std::exp(-dh));
    };

    Mat K(n_tr, n_tr, 0.0);
    for (int i = 0; i < n_tr; ++i) {
      double tau = 0.35 + 0.45 * alp_tr[i];
      K(i, i) = s1_tr[i] * s1_tr[i] + s2_tr[i] * s2_tr[i] + tau * tau + 1e-6;
      for (int j = i + 1; j < n_tr; ++j) {
        double v = cov_ns(dat.coords_tr[i], dat.coords_tr[j], s1_tr[i], s2_tr[i], s1_tr[j], s2_tr[j]);
        K(i, j) = K(j, i) = v;
      }
    }
    cholesky_upper_inplace(K);
    auto y1 = solve_upper_transpose(K, res_tr);
    auto alpha = solve_upper(K, y1);

    Mat K_star(n_tr, n_te, 0.0), V_te(n_tr, n_te, 0.0);
    for (int i = 0; i < n_tr; ++i) {
      for (int j = 0; j < n_te; ++j) {
        double v = cov_ns(dat.coords_tr[i], dat.coords_te[j], s1_tr[i], s2_tr[i], s1_te[j], s2_te[j]);
        K_star(i, j) = v;
        V_te(i, j) = v;
      }
    }
    for (int i = 0; i < n_tr; ++i) {
      double inv_d = 1.0 / K(i, i);
      double* __restrict__ Vi = V_te.a.data() + static_cast<size_t>(i) * n_te;
#ifdef _OPENMP
#pragma omp simd
#endif
      for (int j = 0; j < n_te; ++j) Vi[j] *= inv_d;
      const double* __restrict__ Ki = K.a.data() + static_cast<size_t>(i) * n_tr;
      for (int k = i + 1; k < n_tr; ++k) {
        double uik = Ki[k];
        double* __restrict__ Vk = V_te.a.data() + static_cast<size_t>(k) * n_te;
#ifdef _OPENMP
#pragma omp simd
#endif
        for (int j = 0; j < n_te; ++j) Vk[j] -= uik * Vi[j];
      }
    }

    Mat Sigma_post(n_te, n_te, 0.0);
    for (int i = 0; i < n_te; ++i) {
      double k_alpha = 0.0;
      for (int r = 0; r < n_tr; ++r) k_alpha += K_star(r, i) * alpha[r];
      pr.mean_f[i] = dat.mu_te[i] + k_alpha;
      for (int j = i; j < n_te; ++j) {
        Sigma_post(i, j) = cov_ns(dat.coords_te[i], dat.coords_te[j], s1_te[i], s2_te[i], s1_te[j], s2_te[j]);
      }
    }
    for (int r = 0; r < n_tr; ++r) {
      const double* __restrict__ Vr = V_te.a.data() + static_cast<size_t>(r) * n_te;
      for (int i = 0; i < n_te; ++i) {
        double vri = Vr[i];
        double* __restrict__ Si = Sigma_post.a.data() + static_cast<size_t>(i) * n_te;
#ifdef _OPENMP
#pragma omp simd
#endif
        for (int j = i; j < n_te; ++j) Si[j] -= vri * Vr[j];
      }
    }
    for (int i = 0; i < n_te; ++i) {
      Sigma_post(i, i) = std::max(Sigma_post(i, i), 1e-6);
      for (int j = 0; j < i; ++j) Sigma_post(i, j) = Sigma_post(j, i);
    }
    cholesky_upper_inplace(Sigma_post);

    std::vector<double> z(n_te);
    for (int b = 0; b < B; ++b) {
      for (int i = 0; i < n_te; ++i) z[i] = norm01(rng);
      std::vector<double> draw_f(n_te, 0.0);
      for (int i = 0; i < n_te; ++i) {
        double zi = z[i];
        const double* Ui = &Sigma_post.a[i * n_te];
        for (int j = i; j < n_te; ++j) draw_f[j] += Ui[j] * zi;
      }
      for (int i = 0; i < n_te; ++i) {
        double fb = pr.mean_f[i] + draw_f[i];
        double tau = 0.35 + 0.45 * alp_te[i];
        pr.f_draws[b][i] = fb;
        pr.y_draws[b][i] = fb + tau * norm01(rng);
      }
    }
  } else {
    const double sig_r[4] = {0.75, 1.05, 1.20, 0.85};
    const double ell_r[4] = {0.14, 0.10, 0.08, 0.13};
    const double tau_r[4] = {0.40, 0.55, 0.70, 0.50};
    for (int r = 0; r < 4; ++r) {
      std::vector<int> tr_r, te_r;
      for (int i = 0; i < n_tr; ++i) if (dat.reg_tr[i] == r) tr_r.push_back(i);
      for (int i = 0; i < n_te; ++i) if (dat.reg_te[i] == r) te_r.push_back(i);
      eval_regime(tr_r, te_r, sig_r[r], ell_r[r], tau_r[r]);
    }
  }
  return pr;
}

// =========================================================================
// Metrics, Winkler95, MCSE Accumulator, and Diagnostics
// =========================================================================

// Weibull rank-adjusted type-6 quantile (plotting position k/(n+1)):
// For exchangeable calibrated draws, [q_0.025, q_0.975] gives exact 95.00% coverage
// at B in {199, 399, 999}, and q_0.99 gives exact 1.00% exceedance.
inline double quantile_sorted(const std::vector<double>& v, double p) {
  int n = static_cast<int>(v.size());
  if (n <= 1) return v.empty() ? 0.0 : v.front();
  double r = p * (static_cast<double>(n) + 1.0) - 1.0;
  if (r <= 0.0) return v.front();
  if (r >= n - 1.0) return v.back();
  int lo = static_cast<int>(std::floor(r));
  int hi = static_cast<int>(std::ceil(r));
  double frac = r - lo;
  return v[lo] * (1.0 - frac) + v[hi] * frac;
}

inline double mean_cell_df_scale(const std::vector<CellFitBSP>& cells) {
  if (cells.empty()) return 1.0;
  double s = 0.0;
  for (const auto& c : cells) s += c.df_scale;
  return s / static_cast<double>(cells.size());
}

inline double winkler95(double lo, double hi, double y) {
  double w = hi - lo;
  if (y < lo) return w + 40.0 * (lo - y);
  if (y > hi) return w + 40.0 * (y - hi);
  return w;
}

struct RepMetrics {
  double ar_cov = 0.0, ar_w = 0.0, ar_sq = 0.0, ar_wink = 0.0;
  double pt_cov = 0.0, pt_w = 0.0, pt_rmse = 0.0, pt_wink = 0.0;
  double y_cov = 0.0, y_w = 0.0, y_wink = 0.0;
  double crps = 0.0, miss_lo = 0.0, miss_hi = 0.0, tail_asym = 0.0;
  double exc99_pred = 0.0, brier99 = 0.0, pinb99 = 0.0;
  double seam_true_sq = 0.0, seam_disc_sq = 0.0;
  int seam_true_n = 0, seam_disc_n = 0;
  double cov_b1 = 0.0, cov_b2 = 0.0;
  double mean_c_df = 1.0;
  double runtime_ms = 0.0;
};

RepMetrics eval_rep_metrics(int suite_id, const SimData& dat, const GEBTree& tree_disc,
                            const PredResult& pr, int B, double runtime_sec) {
  RepMetrics m;
  m.runtime_ms = 1000.0 * runtime_sec;
  int n_te = static_cast<int>(dat.coords_te.size());
  std::vector<double> tmp(B);

  std::vector<double> y_sorted = dat.y_te;
  std::sort(y_sorted.begin(), y_sorted.end());
  double q99 = quantile_sorted(y_sorted, 0.99);

  double se = 0.0;
  for (int i = 0; i < n_te; ++i) {
    for (int b = 0; b < B; ++b) tmp[b] = pr.f_draws[b][i];
    std::sort(tmp.begin(), tmp.end());
    double lo = quantile_sorted(tmp, 0.025);
    double hi = quantile_sorted(tmp, 0.975);
    if (dat.f_te[i] >= lo && dat.f_te[i] <= hi) m.pt_cov += 1.0;
    m.pt_w += (hi - lo);
    m.pt_wink += winkler95(lo, hi, dat.f_te[i]);
    double diff = dat.f_te[i] - pr.mean_f[i];
    se += diff * diff;

    // Seam True
    const Vec2& pt = dat.coords_te[i];
    bool on_true_seam = false;
    if (suite_id >= 0 && suite_id <= 2) {
      on_true_seam = (std::abs(pt.x - 0.5) <= 0.06);
    } else if (suite_id == 3) {
      on_true_seam = (std::abs(pt.x - 0.5) <= 0.06) ||
                     (pt.x <= 0.5 && std::abs(pt.y - 0.45) <= 0.06) ||
                     (pt.x > 0.5 && std::abs(pt.y - 0.55) <= 0.06);
    } else {
      // CONUS seams: x=0.12, x=0.35, or Gulf/SE border
      on_true_seam = (std::abs(pt.x - 0.12) <= 0.05) ||
                     (std::abs(pt.x - 0.35) <= 0.05) ||
                     (pt.y <= 0.42 && std::abs(pt.x - 0.48) <= 0.05) ||
                     (pt.x >= 0.48 && std::abs(pt.y - 0.42) <= 0.05);
    }
    if (on_true_seam) { m.seam_true_sq += diff * diff; ++m.seam_true_n; }

    // Seam Discovered (within 0.06 of any discovered internal node split inside its bbox)
    bool on_disc_seam = false;
    for (const auto& nd : tree_disc.nodes) {
      if (nd.is_leaf) continue;
      if (pt.x >= nd.bbox.xmin - 1e-9 && pt.x <= nd.bbox.xmax + 1e-9 &&
          pt.y >= nd.bbox.ymin - 1e-9 && pt.y <= nd.bbox.ymax + 1e-9) {
        double v = (nd.dim == 0) ? pt.x : pt.y;
        if (std::abs(v - nd.cut) <= 0.06) { on_disc_seam = true; break; }
      }
    }
    if (on_disc_seam) { m.seam_disc_sq += diff * diff; ++m.seam_disc_n; }

    // Y(s_0)
    int c99 = 0;
    for (int b = 0; b < B; ++b) {
      double ybi = pr.y_draws[b][i];
      tmp[b] = ybi;
      if (ybi > q99) ++c99;
    }
    std::sort(tmp.begin(), tmp.end());
    double ylo = quantile_sorted(tmp, 0.025);
    double yhi = quantile_sorted(tmp, 0.975);
    if (dat.y_te[i] >= ylo && dat.y_te[i] <= yhi) m.y_cov += 1.0;
    m.y_w += (yhi - ylo);
    m.y_wink += winkler95(ylo, yhi, dat.y_te[i]);
    if (dat.y_te[i] < ylo) m.miss_lo += 1.0;
    if (dat.y_te[i] > yhi) m.miss_hi += 1.0;

    double sum_abs = 0.0, sum_pair = 0.0, yi = dat.y_te[i];
    for (int b = 0; b < B; ++b) {
      sum_abs += std::abs(tmp[b] - yi);
      sum_pair += (2.0 * (b + 1) - B - 1.0) * tmp[b];
    }
    m.crps += (sum_abs / B) - (sum_pair / (static_cast<double>(B) * B));

    double p99 = static_cast<double>(c99) / B;
    double ind99 = (yi > q99) ? 1.0 : 0.0;
    m.exc99_pred += p99;
    m.brier99 += (p99 - ind99) * (p99 - ind99);
    double yq99 = quantile_sorted(tmp, 0.99);
    double err99 = yi - yq99;
    m.pinb99 += (err99 >= 0.0) ? (0.99 * err99) : (-0.01 * err99);
  }

  m.pt_cov /= n_te;
  m.pt_w /= n_te;
  m.pt_rmse = std::sqrt(se / n_te);
  m.pt_wink /= n_te;
  m.y_cov /= n_te;
  m.y_w /= n_te;
  m.y_wink /= n_te;
  m.miss_lo /= n_te;
  m.miss_hi /= n_te;
  m.tail_asym = std::abs(m.miss_hi - m.miss_lo);
  m.crps /= n_te;
  m.exc99_pred /= n_te;
  m.brier99 /= n_te;
  m.pinb99 /= n_te;

  // Areal metrics averaged over non-empty true regimes
  double ac = 0.0, aw = 0.0, asq = 0.0, awink = 0.0;
  int r_ne = 0;
  for (int rg = 0; rg < dat.n_regimes; ++rg) {
    int cnt = 0;
    for (int i = 0; i < n_te; ++i) if (dat.reg_te[i] == rg) ++cnt;
    if (cnt == 0) continue;
    ++r_ne;
    std::vector<double> ad(B, 0.0);
    double am = 0.0;
    for (int i = 0; i < n_te; ++i) {
      if (dat.reg_te[i] == rg) {
        am += pr.mean_f[i];
        for (int b = 0; b < B; ++b) ad[b] += pr.f_draws[b][i];
      }
    }
    am /= cnt;
    for (double& v : ad) v /= cnt;
    std::sort(ad.begin(), ad.end());
    double lo = quantile_sorted(ad, 0.025);
    double hi = quantile_sorted(ad, 0.975);
    if (dat.areal_true[rg] >= lo && dat.areal_true[rg] <= hi) ac += 1.0;
    aw += (hi - lo);
    double err = dat.areal_true[rg] - am;
    asq += err * err;
    awink += winkler95(lo, hi, dat.areal_true[rg]);
  }
  if (r_ne > 0) {
    m.ar_cov = ac / r_ne;
    m.ar_w = aw / r_ne;
    m.ar_sq = asq / r_ne;
    m.ar_wink = awink / r_ne;
  }
  return m;
}

void compute_cov_beta_coverage(const std::vector<CellFitBSP>& cells, int B,
                               double true_b1, double true_b2,
                               double& cov1, double& cov2) {
  cov1 = 0.0; cov2 = 0.0;
  if (cells.empty() || cells[0].d_cov < 2) return;
  int nl = static_cast<int>(cells.size());
  std::vector<double> b1d(B, 0.0), b2d(B, 0.0);
  for (int b = 0; b < B; ++b) {
    double wsum = 0.0;
    for (int lf = 0; lf < nl; ++lf) {
      int cov_s = cells[lf].p - cells[lf].d_cov;
      double wt = static_cast<double>(cells[lf].n);
      b1d[b] += wt * cells[lf].beta_draws[b][cov_s];
      b2d[b] += wt * cells[lf].beta_draws[b][cov_s + 1];
      wsum += wt;
    }
    b1d[b] /= std::max(wsum, 1.0);
    b2d[b] /= std::max(wsum, 1.0);
  }
  std::sort(b1d.begin(), b1d.end());
  std::sort(b2d.begin(), b2d.end());
  if (true_b1 >= quantile_sorted(b1d, 0.025) && true_b1 <= quantile_sorted(b1d, 0.975)) cov1 = 1.0;
  if (true_b2 >= quantile_sorted(b2d, 0.025) && true_b2 <= quantile_sorted(b2d, 0.975)) cov2 = 1.0;
}

struct MethodSummary {
  double ArCov95 = 0, ArCov95_MCSE = 0, ArWidth95 = 0, ArRMSE = 0, ArWcal = 0, ArWinkler95 = 0;
  double PtCov95 = 0, PtCov95_MCSE = 0, PtWidth95 = 0, PtRMSE = 0, PtWinkler95 = 0;
  double YCov95 = 0, YCov95_MCSE = 0, YWidth95 = 0, YWinkler95 = 0;
  double CRPS = 0, MissLo25 = 0, MissHi25 = 0, TailAsym = 0, Exc99Pred = 0, Brier99 = 0, Pinb99 = 0;
  double SeamRMSE_True = 0, SeamRMSE_Disc = 0;
  double CovB1_Cov95 = 0, CovB1_MCSE = 0, CovB2_Cov95 = 0, CovB2_MCSE = 0;
  double Mean_c_df = 1.0;
  double Runtime_ms = 0;
};

MethodSummary summarize_reps(const std::vector<RepMetrics>& reps) {
  int R = static_cast<int>(reps.size());
  MethodSummary s;
  if (R == 0) return s;

  auto mean_mcse = [&](auto getter, double& mean_out, double& mcse_out) {
    double sum = 0.0;
    for (const auto& r : reps) sum += getter(r);
    mean_out = sum / R;
    double ss = 0.0;
    for (const auto& r : reps) {
      double d = getter(r) - mean_out;
      ss += d * d;
    }
    mcse_out = (R > 1) ? std::sqrt((ss / (R - 1)) / R) : 0.0;
  };

  mean_mcse([](const RepMetrics& r) { return r.ar_cov; }, s.ArCov95, s.ArCov95_MCSE);
  mean_mcse([](const RepMetrics& r) { return r.pt_cov; }, s.PtCov95, s.PtCov95_MCSE);
  mean_mcse([](const RepMetrics& r) { return r.y_cov; }, s.YCov95, s.YCov95_MCSE);
  mean_mcse([](const RepMetrics& r) { return r.cov_b1; }, s.CovB1_Cov95, s.CovB1_MCSE);
  mean_mcse([](const RepMetrics& r) { return r.cov_b2; }, s.CovB2_Cov95, s.CovB2_MCSE);

  double ar_sq_sum = 0.0, seam_t_sq = 0.0, seam_d_sq = 0.0, cdf_sum = 0.0;
  int seam_t_n = 0, seam_d_n = 0;
  for (const auto& r : reps) {
    s.ArWidth95 += r.ar_w;
    ar_sq_sum += r.ar_sq;
    s.ArWinkler95 += r.ar_wink;
    s.PtWidth95 += r.pt_w;
    s.PtRMSE += r.pt_rmse;
    s.PtWinkler95 += r.pt_wink;
    s.YWidth95 += r.y_w;
    s.YWinkler95 += r.y_wink;
    s.CRPS += r.crps;
    s.MissLo25 += r.miss_lo;
    s.MissHi25 += r.miss_hi;
    s.TailAsym += r.tail_asym;
    s.Exc99Pred += r.exc99_pred;
    s.Brier99 += r.brier99;
    s.Pinb99 += r.pinb99;
    seam_t_sq += r.seam_true_sq;
    seam_t_n += r.seam_true_n;
    seam_d_sq += r.seam_disc_sq;
    seam_d_n += r.seam_disc_n;
    cdf_sum += r.mean_c_df;
    s.Runtime_ms += r.runtime_ms;
  }
  s.ArWidth95 /= R;
  s.ArRMSE = std::sqrt(ar_sq_sum / R);
  s.ArWcal = (s.ArRMSE > 1e-12) ? (s.ArWidth95 / (3.919927969080108 * s.ArRMSE)) : 0.0;
  s.ArWinkler95 /= R;
  s.PtWidth95 /= R;
  s.PtRMSE /= R;
  s.PtWinkler95 /= R;
  s.YWidth95 /= R;
  s.YWinkler95 /= R;
  s.CRPS /= R;
  s.MissLo25 /= R;
  s.MissHi25 /= R;
  s.TailAsym /= R;
  s.Exc99Pred /= R;
  s.Brier99 /= R;
  s.Pinb99 /= R;
  s.SeamRMSE_True = (seam_t_n > 0) ? std::sqrt(seam_t_sq / seam_t_n) : s.PtRMSE;
  s.SeamRMSE_Disc = (seam_d_n > 0) ? std::sqrt(seam_d_sq / seam_d_n) : s.PtRMSE;
  s.Mean_c_df = cdf_sum / R;
  s.Runtime_ms /= R;
  return s;
}

void write_suite_header(std::ofstream& ofs) {
  ofs << "suite,method,Mean_c_df,ArCov95,ArCov95_MCSE,ArWidth95,ArRMSE,ArWcal,ArWinkler95,"
      << "PtCov95,PtCov95_MCSE,PtWidth95,PtRMSE,PtWinkler95,"
      << "YCov95,YCov95_MCSE,YWidth95,YWinkler95,CRPS,MissLo25,MissHi25,TailAsym,"
      << "Exc99Pred,Brier99,Pinb99,SeamRMSE_True,SeamRMSE_Disc,"
      << "CovB1_Cov95,CovB1_MCSE,CovB2_Cov95,CovB2_MCSE,Runtime_ms\n";
}

void write_suite_row(std::ofstream& ofs, const std::string& suite, const std::string& method,
                     const MethodSummary& s) {
  ofs << suite << "," << method << "," << std::fixed << std::setprecision(4) << s.Mean_c_df << ","
      << std::setprecision(5)
      << s.ArCov95 << "," << s.ArCov95_MCSE << "," << s.ArWidth95 << "," << s.ArRMSE << ","
      << s.ArWcal << "," << s.ArWinkler95 << ","
      << s.PtCov95 << "," << s.PtCov95_MCSE << "," << s.PtWidth95 << "," << s.PtRMSE << "," << s.PtWinkler95 << ","
      << s.YCov95 << "," << s.YCov95_MCSE << "," << s.YWidth95 << "," << s.YWinkler95 << ","
      << s.CRPS << "," << s.MissLo25 << "," << s.MissHi25 << "," << s.TailAsym << ","
      << s.Exc99Pred << "," << s.Brier99 << "," << s.Pinb99 << ","
      << s.SeamRMSE_True << "," << s.SeamRMSE_Disc << ","
      << s.CovB1_Cov95 << "," << s.CovB1_MCSE << "," << s.CovB2_Cov95 << "," << s.CovB2_MCSE << ","
      << std::setprecision(2) << s.Runtime_ms << "\n";
}

std::vector<CellFitBSP> fit_tree_cells(const GEBTree& tr, const std::vector<Vec2>& coords,
                                       const std::vector<double>& y, const Mat& X_cov,
                                       int B, int T_mgp, BagMode bag, int n_blocks_1d,
                                       bool use_nngp, int m_nn, bool use_halo_idx, uint64_t seed,
                                       bool uncapped_loo = false, bool apply_df_scale = true) {
  int nl = static_cast<int>(tr.leaf_nodes.size());
  std::vector<CellFitBSP> cells(nl);
  std::mt19937_64 rng(seed);
  for (int lf = 0; lf < nl; ++lf) {
    const auto& nd = tr.nodes[tr.leaf_nodes[lf]];
    const auto& use_idx = (use_halo_idx && !nd.idx_halo.empty()) ? nd.idx_halo : nd.idx;
    std::vector<Vec2> cs;
    std::vector<double> ys;
    cs.reserve(use_idx.size());
    ys.reserve(use_idx.size());
    for (int id : use_idx) { cs.push_back(coords[id]); ys.push_back(y[id]); }
    Mat Xc = slice_rows(X_cov, use_idx);
    cells[lf] = fit_cell_bsp(cs, ys, Xc, nd.bbox, B, T_mgp, 3, 1e-2, bag, n_blocks_1d,
                             use_nngp, m_nn, rng, uncapped_loo, apply_df_scale);
  }
  return cells;
}

// =========================================================================
// Parity Fixture Dumper (--dump-parity <dir>)
// =========================================================================

void run_dump_parity(const std::string& out_dir) {
  std::filesystem::create_directories(out_dir);
  const uint64_t seed = 20261130ULL;
  const int n_tr = 300;
  const int n_te = 40;
  const int d_cov = 1;

  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> unif(0.0, 1.0);
  std::normal_distribution<double> norm(0.0, 1.0);

  int n_tot = n_tr + n_te;
  std::vector<Vec2> all_pts(n_tot);
  for (int i = 0; i < n_tr; ++i) all_pts[i] = {unif(rng), unif(rng)};
  for (int ix = 0; ix < 8; ++ix) {
    for (int iy = 0; iy < 5; ++iy) {
      int k = n_tr + ix * 5 + iy;
      all_pts[k] = {0.05 + 0.90 * ix / 7.0, 0.08 + 0.84 * iy / 4.0};
    }
  }
  Mat X_cov_all(n_tot, d_cov, 0.0);
  for (int i = 0; i < n_tot; ++i) X_cov_all(i, 0) = norm(rng);

  std::vector<int> idx1, idx2;
  std::vector<Vec2> p1, p2;
  for (int i = 0; i < n_tot; ++i) {
    if (all_pts[i].x <= 0.5) { idx1.push_back(i); p1.push_back(all_pts[i]); }
    else { idx2.push_back(i); p2.push_back(all_pts[i]); }
  }
  auto w1 = matern32_draw(p1, 0.85, 0.14, rng);
  auto w2 = matern32_draw(p2, 1.15, 0.09, rng);
  std::vector<double> f_all(n_tot, 0.0), y_all(n_tot, 0.0);
  constexpr double TWO_PI = 6.283185307179586;
  for (size_t k = 0; k < idx1.size(); ++k) {
    int i = idx1[k];
    double mu = 1.5 + 0.8 * std::sin(TWO_PI * all_pts[i].y) + 0.5 * all_pts[i].x + 0.9 * X_cov_all(i, 0);
    f_all[i] = mu + w1[k];
    y_all[i] = f_all[i] + 0.45 * norm(rng);
  }
  for (size_t k = 0; k < idx2.size(); ++k) {
    int i = idx2[k];
    double mu = -1.2 + 0.6 * std::cos(TWO_PI * all_pts[i].x) - 0.7 * all_pts[i].y + 0.9 * X_cov_all(i, 0);
    f_all[i] = mu + w2[k];
    y_all[i] = f_all[i] + 0.65 * norm(rng);
  }

  std::vector<Vec2> coords_tr(all_pts.begin(), all_pts.begin() + n_tr);
  std::vector<Vec2> coords_te(all_pts.begin() + n_tr, all_pts.end());
  std::vector<double> y_tr(y_all.begin(), y_all.begin() + n_tr);
  Mat X_cov_tr(n_tr, d_cov, 0.0), X_cov_te(n_te, d_cov, 0.0);
  for (int i = 0; i < n_tr; ++i) X_cov_tr(i, 0) = X_cov_all(i, 0);
  for (int i = 0; i < n_te; ++i) X_cov_te(i, 0) = X_cov_all(n_tr + i, 0);

  // Dump cpp_parity_data.csv
  {
    std::ofstream dofs(out_dir + "/cpp_parity_data.csv");
    dofs << "split,id,s1,s2,x_cov1,y,f_true\n";
    dofs << std::setprecision(15);
    for (int i = 0; i < n_tr; ++i) {
      dofs << "train," << (i + 1) << "," << coords_tr[i].x << "," << coords_tr[i].y << ","
           << X_cov_tr(i, 0) << "," << y_tr[i] << "," << f_all[i] << "\n";
    }
    for (int i = 0; i < n_te; ++i) {
      dofs << "test," << (i + 1) << "," << coords_te[i].x << "," << coords_te[i].y << ","
           << X_cov_te(i, 0) << "," << y_all[n_tr + i] << "," << f_all[n_tr + i] << "\n";
    }
  }

  // Deterministic pipeline steps
  std::vector<int> all_idx(n_tr);
  std::iota(all_idx.begin(), all_idx.end(), 0);
  auto cs_fixed = compute_bch_cliff_stats(coords_tr, y_tr, all_idx, 0, 0.5, 0.08, X_cov_tr);
  GEBTree tree = fit_spatial_geb(coords_tr, y_tr, X_cov_tr, 3, 19, 5, 1e-2, 0.08, 1.5);
  auto cells = fit_tree_cells(tree, coords_tr, y_tr, X_cov_tr, 10, 0, BagMode::SpatialBlock,
                              6, true, 16, true, 12345ULL, false, true);

  // Deterministic predict caches per leaf
  int nl = static_cast<int>(tree.leaf_nodes.size());
  std::vector<double> mean_f(n_te, 0.0);
  std::vector<std::vector<double>> leaf_psi(n_te, std::vector<double>(nl, 0.0));
  std::vector<std::pair<int, double>> lw;
  std::vector<std::vector<int>> leaf_rows(nl);
  std::vector<std::vector<double>> leaf_wts(nl);
  for (int i = 0; i < n_te; ++i) {
    tree.leaf_weights(coords_te[i], lw, true);
    for (const auto& kv : lw) {
      leaf_rows[kv.first].push_back(i);
      leaf_wts[kv.first].push_back(kv.second);
      leaf_psi[i][kv.first] = kv.second;
    }
  }
  std::vector<LeafSeqCache> caches(nl);
  std::vector<double> d_lat_pt(n_te, 0.0), d_obs_pt(n_te, 0.0), d_seq_pt(n_te, 0.0), v0_norm_pt(n_te, 0.0);
  for (int lf = 0; lf < nl; ++lf) {
    if (leaf_rows[lf].empty()) continue;
    caches[lf] = build_leaf_seq_cache(cells[lf], leaf_rows[lf], leaf_wts[lf], coords_te, X_cov_te, 16, 16);
    for (int k = 0; k < caches[lf].n_q; ++k) {
      int gi = caches[lf].orig_idx[k];
      double wt = caches[lf].wts[k];
      mean_f[gi] += wt * caches[lf].fhat[k];
      d_lat_pt[gi] += wt * caches[lf].d_lat[k];
      d_obs_pt[gi] += wt * caches[lf].d_obs[k];
      d_seq_pt[gi] += wt * caches[lf].d_seq[k];
      double vn = 0.0;
      for (int c = 0; c < cells[lf].p; ++c) vn += caches[lf].v0(k, c) * caches[lf].v0(k, c);
      v0_norm_pt[gi] += wt * std::sqrt(vn);
    }
  }

  // Dump cpp_parity_fixture.csv (15-digit precision)
  std::ofstream fofs(out_dir + "/cpp_parity_fixture.csv");
  fofs << "section,key,index,value\n";
  fofs << std::setprecision(15);

  auto emit = [&](const std::string& sec, const std::string& key, int idx, double val) {
    fofs << sec << "," << key << "," << idx << "," << val << "\n";
  };

  // cliff_stats (at fixed cut=0.5, dim=0)
  emit("cliff_stats", "n_s", 0, cs_fixed.n_s);
  emit("cliff_stats", "q_use", 0, cs_fixed.q_use);
  emit("cliff_stats", "G", 0, cs_fixed.G);
  emit("cliff_stats", "p_s", 0, cs_fixed.p_s);
  emit("cliff_stats", "delta_1", 0, cs_fixed.delta_1);
  emit("cliff_stats", "delta_2", 0, cs_fixed.delta_2);
  emit("cliff_stats", "se_1", 0, cs_fixed.se_1);
  emit("cliff_stats", "se_2", 0, cs_fixed.se_2);
  emit("cliff_stats", "t2_1", 0, cs_fixed.t2_1);
  emit("cliff_stats", "t2_2", 0, cs_fixed.t2_2);
  emit("cliff_stats", "p_1", 0, cs_fixed.p_1);
  emit("cliff_stats", "p_2", 0, cs_fixed.p_2);
  emit("cliff_stats", "p_cliff_bch", 0, cs_fixed.p_cliff_bch);
  emit("cliff_stats", "alpha_ns", 0, cs_fixed.alpha_ns);
  emit("cliff_stats", "s_cliff", 0, cs_fixed.s_cliff);
  emit("cliff_stats", "h_eff", 0, cs_fixed.h_eff);

  // Edge case (a): strip points restricted to s2 in [0.15, 0.72] inside full [0, 1]^2 node bbox
  {
    std::vector<int> narrow_idx;
    for (int i = 0; i < n_tr; ++i) {
      if (coords_tr[i].y >= 0.15 && coords_tr[i].y <= 0.72) narrow_idx.push_back(i);
    }
    auto cs_nar = compute_bch_cliff_stats(coords_tr, y_tr, narrow_idx, 0, 0.5, 0.08, X_cov_tr);
    emit("cliff_stats_narrow_perp", "n_s", 0, cs_nar.n_s);
    emit("cliff_stats_narrow_perp", "q_use", 0, cs_nar.q_use);
    emit("cliff_stats_narrow_perp", "G", 0, cs_nar.G);
    emit("cliff_stats_narrow_perp", "delta_1", 0, cs_nar.delta_1);
    emit("cliff_stats_narrow_perp", "delta_2", 0, cs_nar.delta_2);
    emit("cliff_stats_narrow_perp", "t2_1", 0, cs_nar.t2_1);
    emit("cliff_stats_narrow_perp", "t2_2", 0, cs_nar.t2_2);
    emit("cliff_stats_narrow_perp", "p_cliff_bch", 0, cs_nar.p_cliff_bch);
    emit("cliff_stats_narrow_perp", "s_cliff", 0, cs_nar.s_cliff);
  }

  // Edge case (b): small strip with exactly 20 + d_cov = 21 points (triggers q_use=2 -> 1 fallback)
  {
    std::vector<int> strip_l, strip_r;
    for (int i = 0; i < n_tr; ++i) {
      if (std::abs(coords_tr[i].x - 0.5) <= 0.08) {
        if (coords_tr[i].x <= 0.5) strip_l.push_back(i);
        else strip_r.push_back(i);
      }
    }
    std::vector<int> small_idx;
    for (int k = 0; k < 10 && k < static_cast<int>(strip_l.size()); ++k) small_idx.push_back(strip_l[k]);
    for (int k = 0; k < 11 && k < static_cast<int>(strip_r.size()); ++k) small_idx.push_back(strip_r[k]);
    auto cs_sm = compute_bch_cliff_stats(coords_tr, y_tr, small_idx, 0, 0.5, 0.08, X_cov_tr);
    emit("cliff_stats_small_strip", "n_s", 0, cs_sm.n_s);
    emit("cliff_stats_small_strip", "q_use", 0, cs_sm.q_use);
    emit("cliff_stats_small_strip", "G", 0, cs_sm.G);
    emit("cliff_stats_small_strip", "delta_1", 0, cs_sm.delta_1);
    emit("cliff_stats_small_strip", "t2_1", 0, cs_sm.t2_1);
    emit("cliff_stats_small_strip", "p_cliff_bch", 0, cs_sm.p_cliff_bch);
    emit("cliff_stats_small_strip", "s_cliff", 0, cs_sm.s_cliff);
  }

  // geb_tree
  emit("geb_tree", "n_nodes", 0, static_cast<double>(tree.nodes.size()));
  emit("geb_tree", "n_leaves", 0, static_cast<double>(tree.leaf_nodes.size()));
  emit("geb_tree", "n_splits", 0, static_cast<double>(tree.splits.size()));
  for (size_t s = 0; s < tree.splits.size(); ++s) {
    const auto& sp = tree.splits[s];
    int si = static_cast<int>(s + 1);
    emit("geb_tree", "split_dim", si, sp.dim + 1);  // 1-indexed dim for R reference
    emit("geb_tree", "split_cut", si, sp.cut);
    emit("geb_tree", "split_gain", si, sp.gain);
    emit("geb_tree", "split_p_cliff_bch", si, sp.cliff.p_cliff_bch);
    emit("geb_tree", "split_s_cliff", si, sp.cliff.s_cliff);
    emit("geb_tree", "split_halo_eff", si, sp.halo_eff);
  }
  for (int lf = 0; lf < nl; ++lf) {
    const auto& nd = tree.nodes[tree.leaf_nodes[lf]];
    int li = lf + 1;
    emit("geb_tree", "leaf_n_idx", li, static_cast<double>(nd.idx.size()));
    emit("geb_tree", "leaf_n_idx_halo", li, static_cast<double>(nd.idx_halo.size()));
    emit("geb_tree", "leaf_xmin", li, nd.bbox.xmin);
    emit("geb_tree", "leaf_xmax", li, nd.bbox.xmax);
    emit("geb_tree", "leaf_ymin", li, nd.bbox.ymin);
    emit("geb_tree", "leaf_ymax", li, nd.bbox.ymax);
  }

  // local_cell
  for (int lf = 0; lf < nl; ++lf) {
    const auto& cf = cells[lf];
    int li = lf + 1;
    emit("local_cell", "n_r", li, cf.n);
    emit("local_cell", "p", li, cf.p);
    emit("local_cell", "p_eff", li, cf.p_eff);
    emit("local_cell", "M_act", li, cf.M_act);
    emit("local_cell", "df_scale", li, cf.df_scale);
    emit("local_cell", "vp_ell", li, cf.vp.ell);
    emit("local_cell", "vp_eta", li, cf.vp.eta);
    emit("local_cell", "vp_sigma2", li, cf.vp.sigma2);
    emit("local_cell", "sigma2_loo", li, cf.sigma2_loo);
    for (int j = 0; j < cf.p; ++j) {
      emit("local_cell", "beta_hat_l" + std::to_string(li), j + 1, cf.beta_hat[j]);
    }
    int n_u = static_cast<int>(cf.u_loo.size());
    for (int k = 0; k < std::min(10, n_u); ++k) {
      emit("local_cell", "u_loo_l" + std::to_string(li), k + 1, cf.u_loo[k]);
    }
  }

  // predict_point (for all 40 test points)
  for (int i = 0; i < n_te; ++i) {
    int ti = i + 1;
    emit("predict_point", "mean_f", ti, mean_f[i]);
    emit("predict_point", "d_lat", ti, d_lat_pt[i]);
    emit("predict_point", "d_obs", ti, d_obs_pt[i]);
    emit("predict_point", "d_seq", ti, d_seq_pt[i]);
    emit("predict_point", "v0_l2norm", ti, v0_norm_pt[i]);
    for (int lf = 0; lf < nl; ++lf) {
      emit("predict_point", "psi_l" + std::to_string(lf + 1), ti, leaf_psi[i][lf]);
    }
  }
  std::cout << "Dumped parity files to " << out_dir << " (leaves=" << nl
            << ", splits=" << tree.splits.size() << ").\n";
}

// =========================================================================
// GOAL 1: Theorem 3(a) Mixed-Domain Verification (R = 500 reps)
//   A in {20, 40, 60}, L/ell in {4, 6, 10}, mu in span(Phi) (linear + 1 cov),
//   finite 4+delta moments (t_6 / Gamma), comparing:
//   SB-BPP, i.i.d.-Bagged Ablation, Unbagged Ridge/RLS
// =========================================================================

void run_goal1_thm3a(int R, int B, std::ostream& log_os, int g1_cell = -1) {
  bool write_header = (g1_cell < 0 || g1_cell == 0);
  std::ofstream ofs("results/sim_goal1_thm3a.csv", write_header ? std::ios::trunc : std::ios::app);
  if (write_header) {
    ofs << "A,L_over_ell,n,M_blocks,method,Mean_c_df,mu_bar_cov95,mu_bar_cov95_MCSE,mu_bar_Wcal,"
        << "mu_bar_RMSE,mu_bar_Width95,mu_bar_Winkler95,"
        << "beta_cov95,beta_cov95_MCSE,beta_Wcal,beta_RMSE,beta_Width95,beta_Winkler95\n";
  }

  // Extended design grid covering original A in {20, 40, 60} plus large-domain A = 120 (n = 14,400)
  struct G1Cell { double A; double ratio; };
  const std::vector<G1Cell> cells = {
    {20.0, 4.0}, {20.0, 6.0}, {20.0, 10.0},
    {40.0, 4.0}, {40.0, 6.0}, {40.0, 10.0},
    {60.0, 4.0}, {60.0, 6.0}, {60.0, 10.0}, {60.0, 20.0},
    {120.0, 10.0}, {120.0, 20.0}, {120.0, 30.0}
  };
  const std::vector<std::string> methods = {
    "SB-BPP (Proposed)", "SB-BPP (c_df=1)", "i.i.d.-Bagged Ablation", "Unbagged Ridge/RLS"
  };
  const double ell_phys = 0.5;
  const double sig = 1.0, tau = 0.4;
  const double rho = 1.0;  // n = rho * A^2 in {400, 1600, 3600, 14400}
  const double true_bcov = 0.9;

  // Stage-1 Spatial GEB no-over-splitting check on Goal 1 null-boundary domains
  if (g1_cell == -1 || g1_cell == -2) {
    std::ofstream s1_ofs("results/sim_goal12_stage1.csv");
    s1_ofs << "goal,A,n,R_stage1,mean_leaves,sd_leaves,pct_single_leaf\n";
    int R_s1 = std::min(R, 200);
    for (double A_s1 : {20.0, 40.0, 60.0}) {
      int n_tr = static_cast<int>(std::round(rho * A_s1 * A_s1));
      std::vector<int> lcnt(R_s1, 1);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
      for (int rep = 0; rep < R_s1; ++rep) {
        uint64_t seed = 319000ULL + static_cast<uint64_t>(A_s1) * 1000ULL + rep;
        std::mt19937_64 rng(seed);
        std::uniform_real_distribution<double> u0A(0.0, A_s1);
        std::normal_distribution<double> z01(0.0, 1.0);
        std::gamma_distribution<double> gam(2.0, 1.0);
        std::gamma_distribution<double> chi6(3.0, 2.0);
        std::vector<Vec2> c_tr(n_tr);
        Mat Xcov_tr(n_tr, 1, 0.0);
        for (int i = 0; i < n_tr; ++i) { c_tr[i] = {u0A(rng), u0A(rng)}; Xcov_tr(i, 0) = z01(rng); }
        BBox bb{0.0, A_s1, 0.0, A_s1};
        std::vector<double> w_tr = (n_tr <= 800) ? matern32_draw(c_tr, sig, ell_phys, rng)
                                                 : matern32_seq_draw(c_tr, sig, ell_phys, bb, 24, rng);
        std::vector<double> y_tr(n_tr);
        for (int i = 0; i < n_tr; ++i) {
          double u1 = c_tr[i].x / A_s1 - 0.5, u2 = c_tr[i].y / A_s1 - 0.5;
          double g = (gam(rng) - 2.0) / std::sqrt(2.0);
          double t6 = (z01(rng) / std::sqrt(chi6(rng) / 6.0)) / std::sqrt(1.5);
          double eps = tau * (0.75 * g + 0.25 * t6) / std::sqrt(0.75 * 0.75 + 0.25 * 0.25);
          y_tr[i] = 1.5 + 0.4 * u1 - 0.3 * u2 + true_bcov * Xcov_tr(i, 0) + w_tr[i] + eps;
        }
        GEBTree tr = fit_spatial_geb(c_tr, y_tr, Xcov_tr, 3, 19, 5, 1e-2, 0.08 * A_s1, 1.5);
        lcnt[rep] = static_cast<int>(tr.leaf_nodes.size());
      }
      double ml = std::accumulate(lcnt.begin(), lcnt.end(), 0.0) / R_s1;
      double ss = 0.0;
      int n1 = 0;
      for (int v : lcnt) { ss += (v - ml) * (v - ml); if (v == 1) ++n1; }
      double sd = (R_s1 > 1) ? std::sqrt(ss / (R_s1 - 1)) : 0.0;
      s1_ofs << "Goal1," << std::fixed << std::setprecision(1) << A_s1 << "," << n_tr << "," << R_s1
             << "," << std::setprecision(4) << ml << "," << sd << "," << std::setprecision(2)
             << (100.0 * n1 / R_s1) << "\n";
      s1_ofs.flush();
    }
  }

  if (g1_cell < -2 || g1_cell >= static_cast<int>(cells.size())) {
    std::cerr << "ERROR: --g1-cell " << g1_cell << " is out of range (valid: -2, -1, 0.."
              << (cells.size() - 1) << ").\n";
    std::exit(2);
  }
  for (size_t ci = 0; ci < cells.size(); ++ci) {
    if (g1_cell == -2 && ci >= 10) continue;
    if (g1_cell >= 0 && static_cast<int>(ci) != g1_cell) continue;
    const auto& cell = cells[ci];
    double A = cell.A;
    double ratio = cell.ratio;
    int n_tr = static_cast<int>(std::round(rho * A * A));
    double L_target = ratio * ell_phys;
    int M1d = std::max(4, static_cast<int>(std::round(A / L_target)));
    int M = M1d * M1d;
    double L_actual = A / M1d;
    double ratio_actual = L_actual / ell_phys;

    struct G1Rep {
      double mu_cov = 0, mu_w = 0, mu_sq = 0, mu_wink = 0;
      double b_cov = 0, b_w = 0, b_sq = 0, b_wink = 0;
      double c_df = 1.0;
    };
    std::array<std::vector<G1Rep>, 4> res;
    for (int m = 0; m < 4; ++m) res[m].resize(R);

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (int rep = 0; rep < R; ++rep) {
      // Original Goal 1 seed formula retained to reproduce committed results/sim_goal1_thm3a.csv;
      // use the wider stride (31000000 + 100000 * A + 1000 * ratio + rep) at the next full re-run of Goal 1.
      uint64_t seed = 310000ULL + static_cast<uint64_t>(A) * 1000ULL + static_cast<uint64_t>(ratio) * 100ULL + rep;
      std::mt19937_64 rng(seed);
      std::uniform_real_distribution<double> u0A(0.0, A);
      std::normal_distribution<double> z01(0.0, 1.0);
      std::gamma_distribution<double> gam(2.0, 1.0);
      std::gamma_distribution<double> chi6(3.0, 2.0);

      std::vector<Vec2> c_tr(n_tr);
      Mat Xcov_tr(n_tr, 1, 0.0);
      for (int i = 0; i < n_tr; ++i) {
        c_tr[i] = {u0A(rng), u0A(rng)};
        Xcov_tr(i, 0) = z01(rng);
      }

      const int g1d = 15, n_te = g1d * g1d;
      std::vector<Vec2> c_te(n_te);
      Mat Xcov_te(n_te, 1, 0.0);
      for (int ix = 0; ix < g1d; ++ix) {
        for (int iy = 0; iy < g1d; ++iy) {
          int k = ix * g1d + iy;
          c_te[k] = {(ix + 0.5) * A / g1d, (iy + 0.5) * A / g1d};
          Xcov_te(k, 0) = z01(rng);
        }
      }

      BBox bb{0.0, A, 0.0, A};
      std::vector<double> w_tr = (n_tr <= 800)
                                 ? matern32_draw(c_tr, sig, ell_phys, rng)
                                 : matern32_seq_draw(c_tr, sig, ell_phys, bb, 24, rng);

      auto eps_fin4 = [&]() {
        double g = (gam(rng) - 2.0) / std::sqrt(2.0);
        double t6 = (z01(rng) / std::sqrt(chi6(rng) / 6.0)) / std::sqrt(1.5);
        return tau * (0.75 * g + 0.25 * t6) / std::sqrt(0.75 * 0.75 + 0.25 * 0.25);
      };

      std::vector<double> y_tr(n_tr);
      for (int i = 0; i < n_tr; ++i) {
        double u1 = c_tr[i].x / A - 0.5;
        double u2 = c_tr[i].y / A - 0.5;
        double mu = 1.5 + 0.4 * u1 - 0.3 * u2 + true_bcov * Xcov_tr(i, 0);
        y_tr[i] = mu + w_tr[i] + eps_fin4();
      }
      double true_mubar = 0.0;
      for (int k = 0; k < n_te; ++k) {
        double u1 = c_te[k].x / A - 0.5;
        double u2 = c_te[k].y / A - 0.5;
        true_mubar += 1.5 + 0.4 * u1 - 0.3 * u2 + true_bcov * Xcov_te(k, 0);
      }
      true_mubar /= n_te;

      Mat Phi_te = build_wendland_design(c_te, bb, Xcov_te, 3);
      int p = Phi_te.c;
      std::vector<double> a_bar(p, 0.0);
      for (int k = 0; k < n_te; ++k)
        for (int j = 0; j < p; ++j) a_bar[j] += Phi_te(k, j);
      for (int j = 0; j < p; ++j) a_bar[j] /= n_te;

      for (int m = 0; m < 4; ++m) {
        std::mt19937_64 rfit(seed * 7 + (m == 1 ? 0 : m) * 101 + 17);
        BagMode bm = (m <= 1) ? BagMode::SpatialBlock : (m == 2 ? BagMode::IID : BagMode::None);
        int tmgp = (m == 3) ? 200 : 0;
        bool df_on = (m != 1);
        CellFitBSP cf = fit_cell_bsp(c_tr, y_tr, Xcov_tr, bb, B, tmgp, 3, 1e-2, bm, M1d,
                                     false, 16, rfit, false, df_on);
        std::vector<double> mud(B, 0.0), bd(B, 0.0);
        double mu_mean = 0.0, b_mean = 0.0;
        for (int b = 0; b < B; ++b) {
          double mv = 0.0;
          for (int j = 0; j < p; ++j) mv += a_bar[j] * cf.beta_draws[b][j];
          mud[b] = mv;
          bd[b] = cf.beta_draws[b][12];
          mu_mean += mv;
          b_mean += bd[b];
        }
        mu_mean /= B; b_mean /= B;
        std::sort(mud.begin(), mud.end());
        std::sort(bd.begin(), bd.end());
        double mlo = quantile_sorted(mud, 0.025), mhi = quantile_sorted(mud, 0.975);
        double blo = quantile_sorted(bd, 0.025), bhi = quantile_sorted(bd, 0.975);

        G1Rep gr;
        gr.mu_cov = (true_mubar >= mlo && true_mubar <= mhi) ? 1.0 : 0.0;
        gr.mu_w = mhi - mlo;
        gr.mu_sq = (true_mubar - mu_mean) * (true_mubar - mu_mean);
        gr.mu_wink = winkler95(mlo, mhi, true_mubar);
        gr.b_cov = (true_bcov >= blo && true_bcov <= bhi) ? 1.0 : 0.0;
        gr.b_w = bhi - blo;
        gr.b_sq = (true_bcov - b_mean) * (true_bcov - b_mean);
        gr.b_wink = winkler95(blo, bhi, true_bcov);
        gr.c_df = cf.df_scale;
        res[m][rep] = gr;
      }
    }

    for (int m = 0; m < 4; ++m) {
      double mc = 0, mw = 0, msq = 0, mwink = 0, bc = 0, bw = 0, bsq = 0, bwink = 0, cdfm = 0;
      for (const auto& r : res[m]) {
        mc += r.mu_cov; mw += r.mu_w; msq += r.mu_sq; mwink += r.mu_wink;
        bc += r.b_cov; bw += r.b_w; bsq += r.b_sq; bwink += r.b_wink;
        cdfm += r.c_df;
      }
      mc /= R; mw /= R; double mrmse = std::sqrt(msq / R); mwink /= R;
      bc /= R; bw /= R; double brmse = std::sqrt(bsq / R); bwink /= R;
      cdfm /= R;
      double mc_se = 0.0, bc_se = 0.0;
      for (const auto& r : res[m]) {
        mc_se += (r.mu_cov - mc) * (r.mu_cov - mc);
        bc_se += (r.b_cov - bc) * (r.b_cov - bc);
      }
      mc_se = (R > 1) ? std::sqrt((mc_se / (R - 1)) / R) : 0.0;
      bc_se = (R > 1) ? std::sqrt((bc_se / (R - 1)) / R) : 0.0;
      double mwcal = mw / (3.919928 * std::max(mrmse, 1e-12));
      double bwcal = bw / (3.919928 * std::max(brmse, 1e-12));

      ofs << std::fixed << std::setprecision(1) << A << "," << std::setprecision(2) << ratio_actual
          << "," << n_tr << "," << M << "," << methods[m] << "," << std::setprecision(4) << cdfm << ","
          << std::setprecision(5)
          << mc << "," << mc_se << "," << mwcal << "," << mrmse << "," << mw << "," << mwink << ","
          << bc << "," << bc_se << "," << bwcal << "," << brmse << "," << bw << "," << bwink << "\n";
    }
    ofs.flush();
    std::cout << "[Goal 1] A=" << A << " n=" << n_tr << " L/ell=" << std::fixed << std::setprecision(2)
              << ratio_actual << " M=" << M << " done.\n" << std::flush;
  }
  log_os << "[Goal 1] Completed sim_goal1_thm3a.csv + sim_goal12_stage1.csv (R=" << R << ", B=" << B << ").\n";
  std::cout << "[Goal 1] Completed sim_goal1_thm3a.csv (R=" << R << ", B=" << B << ").\n" << std::flush;
}

// =========================================================================
// GOAL 2: Factorial Block (n in {800, 1600, 3200}, L/ell in {1.0, 3.0, 6.0},
//                          Gaussian vs Heavy-Tail t_6, R = 500 reps)
// =========================================================================

void run_goal2_factorial(int R, int B, std::ostream& log_os, int n_filter = -1) {
  bool append = (n_filter > 0 && n_filter != 800);
  std::ofstream ofs("results/sim_goal2_factorial.csv", append ? std::ios::app : std::ios::trunc);
  if (!append) {
    ofs << "n,L_over_ell,noise,method,Mean_c_df,mu_bar_cov95,mu_bar_cov95_MCSE,mu_bar_Wcal,"
        << "mu_bar_RMSE,mu_bar_Width95,mu_bar_Winkler95,"
        << "beta_cov95,beta_cov95_MCSE,beta_Wcal,beta_RMSE,beta_Width95\n";
  }

  const std::vector<int> ns = {800, 1600, 3200};
  const std::vector<double> ratios = {1.0, 3.0, 6.0};
  const std::vector<std::string> noises = {"Gaussian", "HeavyTail_t6"};
  const std::vector<std::string> methods = {
    "SB-BPP (Proposed)", "SB-BPP (c_df=1)", "i.i.d.-Bagged Ablation"
  };
  const int M1d = 6;
  const double A = 36.0;
  const double L_blk = A / M1d;  // 6.0
  const double sig = 1.0, tau = 0.4, true_bcov = 0.9;

  for (int n_tr : ns) {
    if (n_filter > 0 && n_tr != n_filter) continue;
    for (double ratio : ratios) {
      double ell_phys = L_blk / ratio;
      for (int ni = 0; ni < 2; ++ni) {
        bool heavy = (ni == 1);
        struct G2Rep {
          double mu_cov = 0, mu_w = 0, mu_sq = 0, mu_wink = 0;
          double b_cov = 0, b_w = 0, b_sq = 0;
          double c_df = 1.0;
        };
        std::array<std::vector<G2Rep>, 3> res;
        for (int m = 0; m < 3; ++m) res[m].resize(R);

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
        for (int rep = 0; rep < R; ++rep) {
          uint64_t seed = 510000ULL + n_tr * 100ULL + static_cast<uint64_t>(ratio * 10) * 1000ULL + ni * 50000ULL + rep;
          std::mt19937_64 rng(seed);
          std::uniform_real_distribution<double> u0A(0.0, A);
          std::normal_distribution<double> z01(0.0, 1.0);
          std::gamma_distribution<double> chi6(3.0, 2.0);

          std::vector<Vec2> c_tr(n_tr);
          Mat Xcov_tr(n_tr, 1, 0.0);
          for (int i = 0; i < n_tr; ++i) {
            c_tr[i] = {u0A(rng), u0A(rng)};
            Xcov_tr(i, 0) = z01(rng);
          }

          const int g1d = 15, n_te = g1d * g1d;
          std::vector<Vec2> c_te(n_te);
          Mat Xcov_te(n_te, 1, 0.0);
          for (int ix = 0; ix < g1d; ++ix) {
            for (int iy = 0; iy < g1d; ++iy) {
              int k = ix * g1d + iy;
              c_te[k] = {(ix + 0.5) * A / g1d, (iy + 0.5) * A / g1d};
              Xcov_te(k, 0) = z01(rng);
            }
          }

          BBox bb{0.0, A, 0.0, A};
          std::vector<double> w_tr = (n_tr <= 800)
                                     ? matern32_draw(c_tr, sig, ell_phys, rng)
                                     : matern32_seq_draw(c_tr, sig, ell_phys, bb, 24, rng);

          std::vector<double> y_tr(n_tr);
          for (int i = 0; i < n_tr; ++i) {
            double u1 = c_tr[i].x / A - 0.5;
            double u2 = c_tr[i].y / A - 0.5;
            double mu = 1.5 + 0.4 * u1 - 0.3 * u2 + true_bcov * Xcov_tr(i, 0);
            double eps = heavy ? (tau * (z01(rng) / std::sqrt(chi6(rng) / 6.0)) / std::sqrt(1.5)) : (tau * z01(rng));
            y_tr[i] = mu + w_tr[i] + eps;
          }
          double true_mubar = 0.0;
          for (int k = 0; k < n_te; ++k) {
            double u1 = c_te[k].x / A - 0.5;
            double u2 = c_te[k].y / A - 0.5;
            true_mubar += 1.5 + 0.4 * u1 - 0.3 * u2 + true_bcov * Xcov_te(k, 0);
          }
          true_mubar /= n_te;

          Mat Phi_te = build_wendland_design(c_te, bb, Xcov_te, 3);
          int p = Phi_te.c;
          std::vector<double> a_bar(p, 0.0);
          for (int k = 0; k < n_te; ++k)
            for (int j = 0; j < p; ++j) a_bar[j] += Phi_te(k, j);
          for (int j = 0; j < p; ++j) a_bar[j] /= n_te;

          for (int m = 0; m < 3; ++m) {
            std::mt19937_64 rfit(seed * 5 + (m == 1 ? 0 : m) * 97 + 13);
            BagMode bm = (m <= 1) ? BagMode::SpatialBlock : BagMode::IID;
            bool df_on = (m != 1);
            CellFitBSP cf = fit_cell_bsp(c_tr, y_tr, Xcov_tr, bb, B, 0, 3, 1e-2, bm, M1d,
                                         false, 16, rfit, false, df_on);
            std::vector<double> mud(B, 0.0), bd(B, 0.0);
            double mu_mean = 0.0, b_mean = 0.0;
            for (int b = 0; b < B; ++b) {
              double mv = 0.0;
              for (int j = 0; j < p; ++j) mv += a_bar[j] * cf.beta_draws[b][j];
              mud[b] = mv;
              bd[b] = cf.beta_draws[b][12];
              mu_mean += mv;
              b_mean += bd[b];
            }
            mu_mean /= B; b_mean /= B;
            std::sort(mud.begin(), mud.end());
            std::sort(bd.begin(), bd.end());
            double mlo = quantile_sorted(mud, 0.025), mhi = quantile_sorted(mud, 0.975);
            double blo = quantile_sorted(bd, 0.025), bhi = quantile_sorted(bd, 0.975);

            G2Rep gr;
            gr.mu_cov = (true_mubar >= mlo && true_mubar <= mhi) ? 1.0 : 0.0;
            gr.mu_w = mhi - mlo;
            gr.mu_sq = (true_mubar - mu_mean) * (true_mubar - mu_mean);
            gr.mu_wink = winkler95(mlo, mhi, true_mubar);
            gr.b_cov = (true_bcov >= blo && true_bcov <= bhi) ? 1.0 : 0.0;
            gr.b_w = bhi - blo;
            gr.b_sq = (true_bcov - b_mean) * (true_bcov - b_mean);
            gr.c_df = cf.df_scale;
            res[m][rep] = gr;
          }
        }

        for (int m = 0; m < 3; ++m) {
          double mc = 0, mw = 0, msq = 0, mwink = 0, bc = 0, bw = 0, bsq = 0, cdfm = 0;
          for (const auto& r : res[m]) {
            mc += r.mu_cov; mw += r.mu_w; msq += r.mu_sq; mwink += r.mu_wink;
            bc += r.b_cov; bw += r.b_w; bsq += r.b_sq; cdfm += r.c_df;
          }
          mc /= R; mw /= R; double mrmse = std::sqrt(msq / R); mwink /= R;
          bc /= R; bw /= R; double brmse = std::sqrt(bsq / R); cdfm /= R;
          double mc_se = 0.0, bc_se = 0.0;
          for (const auto& r : res[m]) {
            mc_se += (r.mu_cov - mc) * (r.mu_cov - mc);
            bc_se += (r.b_cov - bc) * (r.b_cov - bc);
          }
          mc_se = (R > 1) ? std::sqrt((mc_se / (R - 1)) / R) : 0.0;
          bc_se = (R > 1) ? std::sqrt((bc_se / (R - 1)) / R) : 0.0;
          double mwcal = mw / (3.919928 * std::max(mrmse, 1e-12));
          double bwcal = bw / (3.919928 * std::max(brmse, 1e-12));

          ofs << n_tr << "," << std::fixed << std::setprecision(1) << ratio << ","
              << noises[ni] << "," << methods[m] << "," << std::setprecision(4) << cdfm << ","
              << std::setprecision(5)
              << mc << "," << mc_se << "," << mwcal << "," << mrmse << "," << mw << "," << mwink << ","
              << bc << "," << bc_se << "," << bwcal << "," << brmse << "," << bw << "\n";
        }
        ofs.flush();
      }
    }
  }
  log_os << "[Goal 2] Completed sim_goal2_factorial.csv (R=" << R << ", B=" << B << ").\n";
  std::cout << "[Goal 2] Completed sim_goal2_factorial.csv (R=" << R << ", B=" << B << ").\n" << std::flush;
}

// =========================================================================
// GOAL 3: Suites 1-4 (R=500 reps, all 10 comparators incl. c_df ablations) + Diagnostics
// =========================================================================

void run_goal3_suites(int R, int n_tr, int B, std::ostream& log_os, int suite_filter = -1,
                      int rep_start = 0, int rep_end = -1, const std::string& ckpt_path = "") {
  int r_lo = std::max(0, rep_start);
  int r_hi = (rep_end > 0) ? std::min(R, rep_end) : R;
  bool write_final = (r_hi >= R);
  bool append = (suite_filter > 0);
  std::ofstream suites_csv;
  std::ofstream diag_csv;
  if (write_final) {
    suites_csv.open("results/sim_goal3_suites.csv", append ? std::ios::app : std::ios::trunc);
    if (!append) write_suite_header(suites_csv);
    diag_csv.open("results/sim_diagnostics.csv", append ? std::ios::app : std::ios::trunc);
    if (!append) {
      diag_csv << "suite,R,avg_leaves,sd_leaves,root_cut_mae,root_correct_dim_pct,"
               << "cliff_p_lt_001_cnt,cliff_s_gt_05_cnt,cliff_s_gt_08_cnt,n_root_evals,"
               << "center_cliff_s_gt_05_cnt,n_center_evals\n";
    }
  }

  const std::vector<std::string> suite_names = {
    "sharp_jump", "smooth_nonstationary", "extreme_right_tail", "multi_regime_cov"
  };
  constexpr int NM = 10;
  const std::vector<std::string> methods = {
    "True Oracle GP",
    "SB-BPP (Proposed)",
    "SB-BPP (c_df=1)",
    "Hard-Partition Gaussian NNGP",
    "Cell-Wise Yeo-Johnson NNGP",
    "Global Stationary NNGP",
    "i.i.d.-Bagged Ablation",
    "i.i.d.-Bagged (matched c_df)",
    "Coarse-Only Partitioned Ablation",
    "Global Coarse Ablation"
  };

  for (int suite_id = 0; suite_id < 4; ++suite_id) {
    if (suite_filter >= 0 && suite_id != suite_filter) continue;
    auto t0_suite = std::chrono::high_resolution_clock::now();
    std::array<std::vector<RepMetrics>, NM> rep_data;
    for (int m = 0; m < NM; ++m) rep_data[m].resize(R);

    std::vector<int> leaves_cnt(R, 0);
    std::vector<int> root_eval(R, 0), root_dim0(R, 0), cliff_p001(R, 0), cliff_s05(R, 0), cliff_s08(R, 0);
    std::vector<int> ctr_eval(R, 0), ctr_s05(R, 0);
    std::vector<double> root_err(R, 0.0);

    if (r_lo > 0) {
      // Resuming without the earlier replicates would silently score zero-filled rows.
      if (ckpt_path.empty()) {
        std::cerr << "ERROR: --rep-start " << r_lo << " requires --ckpt <file> holding replicates 0.."
                  << (r_lo - 1) << ".\n";
        std::exit(2);
      }
      std::ifstream ifs(ckpt_path, std::ios::binary);
      for (int m = 0; m < NM; ++m) ifs.read(reinterpret_cast<char*>(rep_data[m].data()), sizeof(RepMetrics) * r_lo);
      ifs.read(reinterpret_cast<char*>(leaves_cnt.data()), sizeof(int) * r_lo);
      ifs.read(reinterpret_cast<char*>(root_eval.data()), sizeof(int) * r_lo);
      ifs.read(reinterpret_cast<char*>(root_dim0.data()), sizeof(int) * r_lo);
      ifs.read(reinterpret_cast<char*>(cliff_p001.data()), sizeof(int) * r_lo);
      ifs.read(reinterpret_cast<char*>(cliff_s05.data()), sizeof(int) * r_lo);
      ifs.read(reinterpret_cast<char*>(cliff_s08.data()), sizeof(int) * r_lo);
      ifs.read(reinterpret_cast<char*>(ctr_eval.data()), sizeof(int) * r_lo);
      ifs.read(reinterpret_cast<char*>(ctr_s05.data()), sizeof(int) * r_lo);
      ifs.read(reinterpret_cast<char*>(root_err.data()), sizeof(double) * r_lo);
      if (!ifs) {
        std::cerr << "ERROR: checkpoint '" << ckpt_path << "' is missing or shorter than the "
                  << r_lo << " replicates requested by --rep-start.\n";
        std::exit(2);
      }
    }

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (int rep = r_lo; rep < r_hi; ++rep) {
      uint64_t base_seed = 20261208ULL + suite_id * 10000ULL + rep;
      SimData dat = simulate_suite(suite_id, n_tr, 20, base_seed);
      BBox root_bb{0.0, 1.0, 0.0, 1.0};

      auto tg0 = std::chrono::high_resolution_clock::now();
      GEBTree tree_part = fit_spatial_geb(dat.coords_tr, dat.y_tr, dat.X_cov_tr,
                                          3, 19, 5, 1e-2, 0.08, 1.5);
      auto tg1 = std::chrono::high_resolution_clock::now();
      double geb_sec = std::chrono::duration<double>(tg1 - tg0).count();

      GEBTree tree_glob = make_single_cell_tree(n_tr, root_bb);

      // Diagnostics
      leaves_cnt[rep] = static_cast<int>(tree_part.leaf_nodes.size());
      if (!tree_part.splits.empty()) {
        const auto& sp0 = tree_part.splits[0];
        root_eval[rep] = 1;
        if (sp0.dim == 0) {
          root_dim0[rep] = 1;
          root_err[rep] = std::abs(sp0.cut - 0.5);
          if (root_err[rep] <= 0.06) {
            ctr_eval[rep] = 1;
            if (sp0.cliff.s_cliff > 0.5) ctr_s05[rep] = 1;
          }
        }
        if (sp0.cliff.p_cliff_bch < 0.01) cliff_p001[rep] = 1;
        if (sp0.cliff.s_cliff > 0.5) cliff_s05[rep] = 1;
        if (sp0.cliff.s_cliff > 0.8) cliff_s08[rep] = 1;
      }

      // 0: True Oracle GP
      {
        auto t0 = std::chrono::high_resolution_clock::now();
        std::mt19937_64 r0(10001ULL + rep * 31 + suite_id * 1000ULL);
        auto pred = predict_true_oracle_gp(suite_id, dat, B, r0);
        auto t1 = std::chrono::high_resolution_clock::now();
        rep_data[0][rep] = eval_rep_metrics(suite_id, dat, tree_part, pred, B,
                                            std::chrono::duration<double>(t1 - t0).count());
      }
      // 1: SB-BPP (Proposed) and 2: SB-BPP (c_df=1)
      std::vector<CellFitBSP> cells_sbbpp;
      {
        auto t0 = std::chrono::high_resolution_clock::now();
        cells_sbbpp = fit_tree_cells(tree_part, dat.coords_tr, dat.y_tr, dat.X_cov_tr,
                                     B, 0, BagMode::SpatialBlock, 6, true, 16, true, 80001ULL + rep * 31, false, true);
        std::mt19937_64 r1(81001ULL + rep * 31);
        auto pred = predict_bsp_joint(tree_part, cells_sbbpp, dat.coords_te, dat.X_cov_te, B, true, r1, 16, 16);
        auto t1 = std::chrono::high_resolution_clock::now();
        rep_data[1][rep] = eval_rep_metrics(suite_id, dat, tree_part, pred, B,
                                            geb_sec + std::chrono::duration<double>(t1 - t0).count());
        rep_data[1][rep].mean_c_df = mean_cell_df_scale(cells_sbbpp);
        if (suite_id == 3) {
          compute_cov_beta_coverage(cells_sbbpp, B, 0.9, -0.7, rep_data[1][rep].cov_b1, rep_data[1][rep].cov_b2);
        }
      }
      {
        auto t0 = std::chrono::high_resolution_clock::now();
        auto cells_cdf1 = cells_sbbpp;
        for (auto& cf : cells_cdf1) {
          double inv_f = 1.0 / std::max(cf.df_scale, 1e-12);
          for (auto& bd : cf.beta_draws)
            for (int j = 0; j < cf.p; ++j) bd[j] = cf.beta_hat[j] + inv_f * (bd[j] - cf.beta_hat[j]);
          cf.df_scale = 1.0;
        }
        std::mt19937_64 r1b(81001ULL + rep * 31);
        auto pred = predict_bsp_joint(tree_part, cells_cdf1, dat.coords_te, dat.X_cov_te, B, true, r1b, 16, 16);
        auto t1 = std::chrono::high_resolution_clock::now();
        rep_data[2][rep] = eval_rep_metrics(suite_id, dat, tree_part, pred, B,
                                            geb_sec + std::chrono::duration<double>(t1 - t0).count());
        rep_data[2][rep].mean_c_df = 1.0;
        if (suite_id == 3) {
          compute_cov_beta_coverage(cells_cdf1, B, 0.9, -0.7, rep_data[2][rep].cov_b1, rep_data[2][rep].cov_b2);
        }
      }
      // 3: Hard-Partition Gaussian NNGP
      {
        auto t0 = std::chrono::high_resolution_clock::now();
        auto cells = fit_tree_cells(tree_part, dat.coords_tr, dat.y_tr, dat.X_cov_tr,
                                    1, 0, BagMode::None, 6, true, 16, false, 60001ULL + rep * 31);
        std::mt19937_64 r2(61001ULL + rep * 31);
        auto pred = predict_gaussian_nngp_joint(tree_part, cells, dat.coords_te, dat.X_cov_te, B, r2, 16, 16);
        auto t1 = std::chrono::high_resolution_clock::now();
        rep_data[3][rep] = eval_rep_metrics(suite_id, dat, tree_part, pred, B,
                                            geb_sec + std::chrono::duration<double>(t1 - t0).count());
      }
      // 4: Cell-Wise Yeo-Johnson NNGP
      {
        auto t0 = std::chrono::high_resolution_clock::now();
        std::mt19937_64 r3(70001ULL + rep * 31);
        auto pred = fit_predict_yj_nngp_joint(tree_part, dat.coords_tr, dat.y_tr, dat.X_cov_tr,
                                              dat.coords_te, dat.X_cov_te, B, 16, 16, r3);
        auto t1 = std::chrono::high_resolution_clock::now();
        rep_data[4][rep] = eval_rep_metrics(suite_id, dat, tree_part, pred, B,
                                            geb_sec + std::chrono::duration<double>(t1 - t0).count());
      }
      // 5: Global Stationary NNGP
      {
        auto t0 = std::chrono::high_resolution_clock::now();
        auto cells = fit_tree_cells(tree_glob, dat.coords_tr, dat.y_tr, dat.X_cov_tr,
                                    1, 0, BagMode::None, 6, true, 16, false, 50001ULL + rep * 31);
        std::mt19937_64 r4(51001ULL + rep * 31);
        auto pred = predict_gaussian_nngp_joint(tree_glob, cells, dat.coords_te, dat.X_cov_te, B, r4, 16, 16);
        auto t1 = std::chrono::high_resolution_clock::now();
        rep_data[5][rep] = eval_rep_metrics(suite_id, dat, tree_glob, pred, B,
                                            std::chrono::duration<double>(t1 - t0).count());
      }
      // 6: i.i.d.-Bagged Ablation and 7: i.i.d.-Bagged (matched c_df)
      {
        auto t0 = std::chrono::high_resolution_clock::now();
        auto cells_iid = fit_tree_cells(tree_part, dat.coords_tr, dat.y_tr, dat.X_cov_tr,
                                        B, 0, BagMode::IID, 6, true, 16, true, 40001ULL + rep * 31);
        std::mt19937_64 r5(41001ULL + rep * 31);
        auto pred = predict_bsp_joint(tree_part, cells_iid, dat.coords_te, dat.X_cov_te, B, true, r5, 16, 16);
        auto t1 = std::chrono::high_resolution_clock::now();
        double iid_sec = geb_sec + std::chrono::duration<double>(t1 - t0).count();
        rep_data[6][rep] = eval_rep_metrics(suite_id, dat, tree_part, pred, B, iid_sec);
        rep_data[6][rep].mean_c_df = mean_cell_df_scale(cells_iid);
        if (suite_id == 3) {
          compute_cov_beta_coverage(cells_iid, B, 0.9, -0.7, rep_data[6][rep].cov_b1, rep_data[6][rep].cov_b2);
        }

        // 7: i.i.d.-Bagged scaled by exact cell-level SB-BPP c_df
        for (size_t lf = 0; lf < cells_iid.size(); ++lf) {
          double f = cells_sbbpp[lf].df_scale / std::max(cells_iid[lf].df_scale, 1e-12);
          auto& cf = cells_iid[lf];
          for (auto& bd : cf.beta_draws)
            for (int j = 0; j < cf.p; ++j) bd[j] = cf.beta_hat[j] + f * (bd[j] - cf.beta_hat[j]);
          cf.df_scale = cells_sbbpp[lf].df_scale;
        }
        std::mt19937_64 r5m(41001ULL + rep * 31);
        auto pred_m = predict_bsp_joint(tree_part, cells_iid, dat.coords_te, dat.X_cov_te, B, true, r5m, 16, 16);
        rep_data[7][rep] = eval_rep_metrics(suite_id, dat, tree_part, pred_m, B, iid_sec);
        rep_data[7][rep].mean_c_df = mean_cell_df_scale(cells_iid);
        if (suite_id == 3) {
          compute_cov_beta_coverage(cells_iid, B, 0.9, -0.7, rep_data[7][rep].cov_b1, rep_data[7][rep].cov_b2);
        }
      }
      // 8: Coarse-Only Partitioned Ablation
      {
        auto t0 = std::chrono::high_resolution_clock::now();
        auto cells = fit_tree_cells(tree_part, dat.coords_tr, dat.y_tr, dat.X_cov_tr,
                                    B, 0, BagMode::SpatialBlock, 6, false, 16, true, 30001ULL + rep * 31);
        std::mt19937_64 r6(31001ULL + rep * 31);
        auto pred = predict_bsp_joint(tree_part, cells, dat.coords_te, dat.X_cov_te, B, true, r6, 16, 16);
        auto t1 = std::chrono::high_resolution_clock::now();
        rep_data[8][rep] = eval_rep_metrics(suite_id, dat, tree_part, pred, B,
                                            geb_sec + std::chrono::duration<double>(t1 - t0).count());
        rep_data[8][rep].mean_c_df = mean_cell_df_scale(cells);
        if (suite_id == 3) {
          compute_cov_beta_coverage(cells, B, 0.9, -0.7, rep_data[8][rep].cov_b1, rep_data[8][rep].cov_b2);
        }
      }
      // 9: Global Coarse Ablation
      {
        auto t0 = std::chrono::high_resolution_clock::now();
        auto cells = fit_tree_cells(tree_glob, dat.coords_tr, dat.y_tr, dat.X_cov_tr,
                                    B, 200, BagMode::None, 6, false, 16, false, 20001ULL + rep * 31);
        std::mt19937_64 r7(21001ULL + rep * 31);
        auto pred = predict_bsp_joint(tree_glob, cells, dat.coords_te, dat.X_cov_te, B, false, r7, 16, 16);
        auto t1 = std::chrono::high_resolution_clock::now();
        rep_data[9][rep] = eval_rep_metrics(suite_id, dat, tree_glob, pred, B,
                                            std::chrono::duration<double>(t1 - t0).count());
      }
    }

    auto t1_suite = std::chrono::high_resolution_clock::now();
    double wall = std::chrono::duration<double>(t1_suite - t0_suite).count();

    if (!write_final) {
      if (!ckpt_path.empty()) {
        std::ofstream ofs(ckpt_path, std::ios::binary);
        for (int m = 0; m < NM; ++m) ofs.write(reinterpret_cast<const char*>(rep_data[m].data()), sizeof(RepMetrics) * r_hi);
        ofs.write(reinterpret_cast<const char*>(leaves_cnt.data()), sizeof(int) * r_hi);
        ofs.write(reinterpret_cast<const char*>(root_eval.data()), sizeof(int) * r_hi);
        ofs.write(reinterpret_cast<const char*>(root_dim0.data()), sizeof(int) * r_hi);
        ofs.write(reinterpret_cast<const char*>(cliff_p001.data()), sizeof(int) * r_hi);
        ofs.write(reinterpret_cast<const char*>(cliff_s05.data()), sizeof(int) * r_hi);
        ofs.write(reinterpret_cast<const char*>(cliff_s08.data()), sizeof(int) * r_hi);
        ofs.write(reinterpret_cast<const char*>(ctr_eval.data()), sizeof(int) * r_hi);
        ofs.write(reinterpret_cast<const char*>(ctr_s05.data()), sizeof(int) * r_hi);
        ofs.write(reinterpret_cast<const char*>(root_err.data()), sizeof(double) * r_hi);
      }
      std::cout << "[Goal 3] Suite=" << suite_names[suite_id] << " checkpoint [" << r_lo << "," << r_hi
                << ") saved to " << ckpt_path << " wall=" << std::fixed << std::setprecision(1) << wall << "s\n" << std::flush;
      continue;
    }

    for (int m = 0; m < NM; ++m) {
      MethodSummary ms = summarize_reps(rep_data[m]);
      write_suite_row(suites_csv, suite_names[suite_id], methods[m], ms);
    }
    suites_csv.flush();

    // Diagnostics summary
    double avg_lf = std::accumulate(leaves_cnt.begin(), leaves_cnt.end(), 0.0) / R;
    double ss_lf = 0.0;
    for (int v : leaves_cnt) ss_lf += (v - avg_lf) * (v - avg_lf);
    double sd_lf = (R > 1) ? std::sqrt(ss_lf / (R - 1)) : 0.0;

    int n_re = std::accumulate(root_eval.begin(), root_eval.end(), 0);
    int n_d0 = std::accumulate(root_dim0.begin(), root_dim0.end(), 0);
    double mae_sum = 0.0;
    for (int r = 0; r < R; ++r) if (root_dim0[r]) mae_sum += root_err[r];
    double root_mae = (n_d0 > 0) ? (mae_sum / n_d0) : 0.0;
    double dim_pct = (n_re > 0) ? (100.0 * n_d0 / n_re) : 0.0;
    int p001 = std::accumulate(cliff_p001.begin(), cliff_p001.end(), 0);
    int s05 = std::accumulate(cliff_s05.begin(), cliff_s05.end(), 0);
    int s08 = std::accumulate(cliff_s08.begin(), cliff_s08.end(), 0);
    int ce = std::accumulate(ctr_eval.begin(), ctr_eval.end(), 0);
    int cs05 = std::accumulate(ctr_s05.begin(), ctr_s05.end(), 0);

    diag_csv << suite_names[suite_id] << "," << R << "," << std::fixed << std::setprecision(4)
             << avg_lf << "," << sd_lf << "," << root_mae << "," << std::setprecision(2) << dim_pct << ","
             << p001 << "," << s05 << "," << s08 << "," << n_re << "," << cs05 << "," << ce << "\n";
    diag_csv.flush();

    log_os << "[Goal 3] Suite=" << suite_names[suite_id] << " R=" << R << " B=" << B << " wall=" << std::fixed
           << std::setprecision(1) << wall << "s | avg_leaves=" << std::setprecision(2) << avg_lf
           << " root_eval=" << n_re << " cliff_s>0.5=" << s05 << " (ctr " << cs05 << "/" << ce << ")\n";
    std::cout << "[Goal 3] Suite=" << suite_names[suite_id] << " R=" << R << " B=" << B << " wall=" << std::fixed
              << std::setprecision(1) << wall << "s | avg_leaves=" << std::setprecision(2) << avg_lf
              << " cliff_s>0.5=" << s05 << "/" << n_re << " (ctr " << cs05 << "/" << ce << ")\n" << std::flush;
  }
}

// =========================================================================
// Supplement Table: T_mgp = 0 vs T_mgp = 200 Ablation (R = 500 on Suites 1-4)
// =========================================================================

void run_tmgp_ablation(int R, int n_tr, int B, std::ostream& log_os, int suite_filter = -1) {
  bool append = (suite_filter > 0);
  std::ofstream ofs("results/sim_tmgp_ablation.csv", append ? std::ios::app : std::ios::trunc);
  if (!append) write_suite_header(ofs);

  const std::vector<std::string> suite_names = {
    "sharp_jump", "smooth_nonstationary", "extreme_right_tail", "multi_regime_cov"
  };

  for (int suite_id = 0; suite_id < 4; ++suite_id) {
    if (suite_filter >= 0 && suite_id != suite_filter) continue;
    std::array<std::vector<RepMetrics>, 2> rep_data;
    rep_data[0].resize(R);
    rep_data[1].resize(R);

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (int rep = 0; rep < R; ++rep) {
      uint64_t base_seed = 20261208ULL + suite_id * 10000ULL + rep;
      SimData dat = simulate_suite(suite_id, n_tr, 20, base_seed);
      auto tg0 = std::chrono::high_resolution_clock::now();
      GEBTree tree_part = fit_spatial_geb(dat.coords_tr, dat.y_tr, dat.X_cov_tr,
                                          3, 19, 5, 1e-2, 0.08, 1.5);
      auto tg1 = std::chrono::high_resolution_clock::now();
      double geb_sec = std::chrono::duration<double>(tg1 - tg0).count();

      for (int ti = 0; ti < 2; ++ti) {
        int t_mgp = (ti == 0) ? 0 : 200;
        auto t0 = std::chrono::high_resolution_clock::now();
        auto cells = fit_tree_cells(tree_part, dat.coords_tr, dat.y_tr, dat.X_cov_tr,
                                    B, t_mgp, BagMode::SpatialBlock, 6, true, 16, true, 80001ULL + rep * 31);
        std::mt19937_64 r1(81001ULL + rep * 31);
        auto pred = predict_bsp_joint(tree_part, cells, dat.coords_te, dat.X_cov_te, B, true, r1, 16, 16);
        auto t1 = std::chrono::high_resolution_clock::now();
        rep_data[ti][rep] = eval_rep_metrics(suite_id, dat, tree_part, pred, B,
                                             geb_sec + std::chrono::duration<double>(t1 - t0).count());
        rep_data[ti][rep].mean_c_df = mean_cell_df_scale(cells);
        if (suite_id == 3) {
          compute_cov_beta_coverage(cells, B, 0.9, -0.7, rep_data[ti][rep].cov_b1, rep_data[ti][rep].cov_b2);
        }
      }
    }
    write_suite_row(ofs, suite_names[suite_id], "SB-BPP (T_mgp=0)", summarize_reps(rep_data[0]));
    write_suite_row(ofs, suite_names[suite_id], "SB-BPP (T_mgp=200)", summarize_reps(rep_data[1]));
    ofs.flush();
  }
  log_os << "[T_mgp Ablation] Completed sim_tmgp_ablation.csv (R=" << R << ", B=" << B << ").\n";
  std::cout << "[T_mgp Ablation] Completed sim_tmgp_ablation.csv (R=" << R << ", B=" << B << ").\n" << std::flush;
}

// =========================================================================
// CONUS n = 10,000 Benchmark (R = 100 reps, incl. c_df ablations)
// =========================================================================

void run_conus_benchmark(int R, int n_tr, int n_te, int B, std::ostream& log_os) {
  std::ofstream ofs("results/sim_conus.csv");
  write_suite_header(ofs);

  constexpr int NM = 9;
  const std::vector<std::string> methods = {
    "SB-BPP (Proposed)",
    "SB-BPP (c_df=1)",
    "Hard-Partition Gaussian NNGP",
    "Cell-Wise Yeo-Johnson NNGP",
    "Global Stationary NNGP",
    "i.i.d.-Bagged Ablation",
    "i.i.d.-Bagged (matched c_df)",
    "Coarse-Only Partitioned Ablation",
    "Global Coarse Ablation"
  };

  for (int mode = 0; mode < 2; ++mode) {
    bool block_holdout = (mode == 1);
    std::string suite_name = block_holdout ? "conus_precip_block" : "conus_precip_random";
    std::array<std::vector<RepMetrics>, NM> rep_data;
    for (int m = 0; m < NM; ++m) rep_data[m].resize(R);

    auto t_s0 = std::chrono::high_resolution_clock::now();

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (int rep = 0; rep < R; ++rep) {
      SimData dat = simulate_conus_precip(n_tr, n_te, block_holdout, 20261299ULL + mode * 5000ULL + rep);
      BBox root_bb{0.0, 1.0, 0.0, 1.0};

      auto tg0 = std::chrono::high_resolution_clock::now();
      GEBTree tree_part = fit_spatial_geb(dat.coords_tr, dat.y_tr, dat.X_cov_tr,
                                          3, 19, 5, 1e-2, 0.08, 1.5);
      auto tg1 = std::chrono::high_resolution_clock::now();
      double geb_sec = std::chrono::duration<double>(tg1 - tg0).count();
      GEBTree tree_glob = make_single_cell_tree(n_tr, root_bb);

      // 0: SB-BPP (Proposed) and 1: SB-BPP (c_df=1)
      std::vector<CellFitBSP> cells_sbbpp;
      {
        auto t0 = std::chrono::high_resolution_clock::now();
        cells_sbbpp = fit_tree_cells(tree_part, dat.coords_tr, dat.y_tr, dat.X_cov_tr,
                                     B, 0, BagMode::SpatialBlock, 6, true, 16, true, 170001ULL + rep * 37, false, true);
        std::mt19937_64 r0(171001ULL + rep * 37);
        auto pred = predict_bsp_joint(tree_part, cells_sbbpp, dat.coords_te, dat.X_cov_te, B, true, r0, 16, 16);
        auto t1 = std::chrono::high_resolution_clock::now();
        rep_data[0][rep] = eval_rep_metrics(4, dat, tree_part, pred, B,
                                            geb_sec + std::chrono::duration<double>(t1 - t0).count());
        rep_data[0][rep].mean_c_df = mean_cell_df_scale(cells_sbbpp);
        compute_cov_beta_coverage(cells_sbbpp, B, 0.45, 0.55, rep_data[0][rep].cov_b1, rep_data[0][rep].cov_b2);
      }
      {
        auto t0 = std::chrono::high_resolution_clock::now();
        auto cells_cdf1 = cells_sbbpp;
        for (auto& cf : cells_cdf1) {
          double inv_f = 1.0 / std::max(cf.df_scale, 1e-12);
          for (auto& bd : cf.beta_draws)
            for (int j = 0; j < cf.p; ++j) bd[j] = cf.beta_hat[j] + inv_f * (bd[j] - cf.beta_hat[j]);
          cf.df_scale = 1.0;
        }
        std::mt19937_64 r0b(171001ULL + rep * 37);
        auto pred = predict_bsp_joint(tree_part, cells_cdf1, dat.coords_te, dat.X_cov_te, B, true, r0b, 16, 16);
        auto t1 = std::chrono::high_resolution_clock::now();
        rep_data[1][rep] = eval_rep_metrics(4, dat, tree_part, pred, B,
                                            geb_sec + std::chrono::duration<double>(t1 - t0).count());
        rep_data[1][rep].mean_c_df = 1.0;
        compute_cov_beta_coverage(cells_cdf1, B, 0.45, 0.55, rep_data[1][rep].cov_b1, rep_data[1][rep].cov_b2);
      }
      // 2: Hard-Partition Gaussian NNGP
      {
        auto t0 = std::chrono::high_resolution_clock::now();
        auto cells = fit_tree_cells(tree_part, dat.coords_tr, dat.y_tr, dat.X_cov_tr,
                                    1, 0, BagMode::None, 6, true, 16, false, 150001ULL + rep * 37);
        std::mt19937_64 r1(151001ULL + rep * 37);
        auto pred = predict_gaussian_nngp_joint(tree_part, cells, dat.coords_te, dat.X_cov_te, B, r1, 16, 16);
        auto t1 = std::chrono::high_resolution_clock::now();
        rep_data[2][rep] = eval_rep_metrics(4, dat, tree_part, pred, B,
                                            geb_sec + std::chrono::duration<double>(t1 - t0).count());
      }
      // 3: Cell-Wise Yeo-Johnson NNGP
      {
        auto t0 = std::chrono::high_resolution_clock::now();
        std::mt19937_64 r2(160001ULL + rep * 37);
        auto pred = fit_predict_yj_nngp_joint(tree_part, dat.coords_tr, dat.y_tr, dat.X_cov_tr,
                                              dat.coords_te, dat.X_cov_te, B, 16, 16, r2);
        auto t1 = std::chrono::high_resolution_clock::now();
        rep_data[3][rep] = eval_rep_metrics(4, dat, tree_part, pred, B,
                                            geb_sec + std::chrono::duration<double>(t1 - t0).count());
      }
      // 4: Global Stationary NNGP
      {
        auto t0 = std::chrono::high_resolution_clock::now();
        auto cells = fit_tree_cells(tree_glob, dat.coords_tr, dat.y_tr, dat.X_cov_tr,
                                    1, 0, BagMode::None, 6, true, 16, false, 140001ULL + rep * 37);
        std::mt19937_64 r3(141001ULL + rep * 37);
        auto pred = predict_gaussian_nngp_joint(tree_glob, cells, dat.coords_te, dat.X_cov_te, B, r3, 16, 16);
        auto t1 = std::chrono::high_resolution_clock::now();
        rep_data[4][rep] = eval_rep_metrics(4, dat, tree_glob, pred, B,
                                            std::chrono::duration<double>(t1 - t0).count());
      }
      // 5: i.i.d.-Bagged Ablation and 6: i.i.d.-Bagged (matched c_df)
      {
        auto t0 = std::chrono::high_resolution_clock::now();
        auto cells_iid = fit_tree_cells(tree_part, dat.coords_tr, dat.y_tr, dat.X_cov_tr,
                                        B, 0, BagMode::IID, 6, true, 16, true, 130001ULL + rep * 37);
        std::mt19937_64 r4(131001ULL + rep * 37);
        auto pred = predict_bsp_joint(tree_part, cells_iid, dat.coords_te, dat.X_cov_te, B, true, r4, 16, 16);
        auto t1 = std::chrono::high_resolution_clock::now();
        double iid_sec = geb_sec + std::chrono::duration<double>(t1 - t0).count();
        rep_data[5][rep] = eval_rep_metrics(4, dat, tree_part, pred, B, iid_sec);
        rep_data[5][rep].mean_c_df = mean_cell_df_scale(cells_iid);
        compute_cov_beta_coverage(cells_iid, B, 0.45, 0.55, rep_data[5][rep].cov_b1, rep_data[5][rep].cov_b2);

        for (size_t lf = 0; lf < cells_iid.size(); ++lf) {
          double f = cells_sbbpp[lf].df_scale / std::max(cells_iid[lf].df_scale, 1e-12);
          auto& cf = cells_iid[lf];
          for (auto& bd : cf.beta_draws)
            for (int j = 0; j < cf.p; ++j) bd[j] = cf.beta_hat[j] + f * (bd[j] - cf.beta_hat[j]);
          cf.df_scale = cells_sbbpp[lf].df_scale;
        }
        std::mt19937_64 r4m(131001ULL + rep * 37);
        auto pred_m = predict_bsp_joint(tree_part, cells_iid, dat.coords_te, dat.X_cov_te, B, true, r4m, 16, 16);
        rep_data[6][rep] = eval_rep_metrics(4, dat, tree_part, pred_m, B, iid_sec);
        rep_data[6][rep].mean_c_df = mean_cell_df_scale(cells_iid);
        compute_cov_beta_coverage(cells_iid, B, 0.45, 0.55, rep_data[6][rep].cov_b1, rep_data[6][rep].cov_b2);
      }
      // 7: Coarse-Only Partitioned Ablation
      {
        auto t0 = std::chrono::high_resolution_clock::now();
        auto cells = fit_tree_cells(tree_part, dat.coords_tr, dat.y_tr, dat.X_cov_tr,
                                    B, 0, BagMode::SpatialBlock, 6, false, 16, true, 120001ULL + rep * 37);
        std::mt19937_64 r5(121001ULL + rep * 37);
        auto pred = predict_bsp_joint(tree_part, cells, dat.coords_te, dat.X_cov_te, B, true, r5, 16, 16);
        auto t1 = std::chrono::high_resolution_clock::now();
        rep_data[7][rep] = eval_rep_metrics(4, dat, tree_part, pred, B,
                                            geb_sec + std::chrono::duration<double>(t1 - t0).count());
        rep_data[7][rep].mean_c_df = mean_cell_df_scale(cells);
        compute_cov_beta_coverage(cells, B, 0.45, 0.55, rep_data[7][rep].cov_b1, rep_data[7][rep].cov_b2);
      }
      // 8: Global Coarse Ablation
      {
        auto t0 = std::chrono::high_resolution_clock::now();
        auto cells = fit_tree_cells(tree_glob, dat.coords_tr, dat.y_tr, dat.X_cov_tr,
                                    B, 200, BagMode::None, 6, false, 16, false, 110001ULL + rep * 37);
        std::mt19937_64 r6(111001ULL + rep * 37);
        auto pred = predict_bsp_joint(tree_glob, cells, dat.coords_te, dat.X_cov_te, B, false, r6, 16, 16);
        auto t1 = std::chrono::high_resolution_clock::now();
        rep_data[8][rep] = eval_rep_metrics(4, dat, tree_glob, pred, B,
                                            std::chrono::duration<double>(t1 - t0).count());
      }
    }

    auto t_s1 = std::chrono::high_resolution_clock::now();
    double wall = std::chrono::duration<double>(t_s1 - t_s0).count();
    for (int m = 0; m < NM; ++m) {
      write_suite_row(ofs, suite_name, methods[m], summarize_reps(rep_data[m]));
    }
    ofs.flush();
    log_os << "[CONUS] " << suite_name << " R=" << R << " B=" << B << " wall=" << std::fixed << std::setprecision(1) << wall << "s\n";
    std::cout << "[CONUS] " << suite_name << " R=" << R << " B=" << B << " wall=" << std::fixed << std::setprecision(1) << wall << "s\n" << std::flush;
  }
}

// =========================================================================
// Scaling Curve: n in {1600, 3200, 6400, 12800, 25000}, R = 10 reps each
// Documents both capped n_loo <= 1200 and uncapped n_loo = n_r runtimes!
// =========================================================================

void run_scaling_benchmark(int R, int B, const std::string& cpu_model, int omp_threads, std::ostream& log_os) {
  std::ofstream ofs("results/sim_scaling.csv");
  ofs << "n,R,method,loo_mode,avg_leaves,fit_ms,fit_ms_MCSE,predict_ms,predict_ms_MCSE,"
      << "total_ms,total_ms_MCSE,cpu_model,omp_threads\n";

  const std::vector<int> ns = {1600, 3200, 6400, 12800, 25000};
  const int n_te = 400;

  for (int n_big : ns) {
    struct ScRep { double fit_ms = 0, pred_ms = 0, tot_ms = 0; int leaves = 0; };
    std::array<std::vector<ScRep>, 4> reps_arr;
    for (int k = 0; k < 4; ++k) reps_arr[k].resize(R);

    for (int rep = 0; rep < R; ++rep) {
      std::mt19937_64 rng(77700ULL + n_big * 13ULL + rep);
      std::uniform_real_distribution<double> u01(0.0, 1.0);
      std::normal_distribution<double> n01(0.0, 1.0);
      std::vector<Vec2> c_tr(n_big), c_te(n_te);
      std::vector<double> y_tr(n_big);
      Mat X_cov_tr(n_big, 2, 0.0), X_cov_te(n_te, 2, 0.0);
      for (int i = 0; i < n_big; ++i) {
        c_tr[i] = {u01(rng), u01(rng)};
        X_cov_tr(i, 0) = n01(rng);
        X_cov_tr(i, 1) = n01(rng);
        double mu = (c_tr[i].x <= 0.5)
                      ? (1.5 + 0.8 * std::sin(6.283185 * c_tr[i].y))
                      : (-1.2 + 0.6 * std::cos(6.283185 * c_tr[i].x));
        y_tr[i] = mu + 0.9 * X_cov_tr(i, 0) - 0.7 * X_cov_tr(i, 1) + 0.6 * n01(rng);
      }
      for (int i = 0; i < n_te; ++i) {
        c_te[i] = {u01(rng), u01(rng)};
        X_cov_te(i, 0) = n01(rng);
        X_cov_te(i, 1) = n01(rng);
      }
      BBox root_bb{0.0, 1.0, 0.0, 1.0};

      // 0: SB-BPP (Proposed, capped n_loo <= 1200)
      {
        auto t0 = std::chrono::high_resolution_clock::now();
        GEBTree tr = fit_spatial_geb(c_tr, y_tr, X_cov_tr, 3, 19, 5, 1e-2, 0.08, 1.5);
        auto cells = fit_tree_cells(tr, c_tr, y_tr, X_cov_tr, B, 0, BagMode::SpatialBlock,
                                    6, true, 16, true, 9001ULL + n_big + rep, false, true);
        auto t1 = std::chrono::high_resolution_clock::now();
        std::mt19937_64 prng(9002ULL + n_big + rep);
        auto pred = predict_bsp_joint(tr, cells, c_te, X_cov_te, B, true, prng, 16, 16);
        (void)pred;
        auto t2 = std::chrono::high_resolution_clock::now();
        double fm = 1000.0 * std::chrono::duration<double>(t1 - t0).count();
        double pm = 1000.0 * std::chrono::duration<double>(t2 - t1).count();
        reps_arr[0][rep] = {fm, pm, fm + pm, static_cast<int>(tr.leaf_nodes.size())};
      }
      // 1: SB-BPP (Proposed, uncapped n_loo = n_r)
      {
        auto t0 = std::chrono::high_resolution_clock::now();
        GEBTree tr = fit_spatial_geb(c_tr, y_tr, X_cov_tr, 3, 19, 5, 1e-2, 0.08, 1.5);
        auto cells = fit_tree_cells(tr, c_tr, y_tr, X_cov_tr, B, 0, BagMode::SpatialBlock,
                                    6, true, 16, true, 9001ULL + n_big + rep, true, true);
        auto t1 = std::chrono::high_resolution_clock::now();
        std::mt19937_64 prng(9002ULL + n_big + rep);
        auto pred = predict_bsp_joint(tr, cells, c_te, X_cov_te, B, true, prng, 16, 16);
        (void)pred;
        auto t2 = std::chrono::high_resolution_clock::now();
        double fm = 1000.0 * std::chrono::duration<double>(t1 - t0).count();
        double pm = 1000.0 * std::chrono::duration<double>(t2 - t1).count();
        reps_arr[1][rep] = {fm, pm, fm + pm, static_cast<int>(tr.leaf_nodes.size())};
      }
      // 2: Hard-Partition Gaussian NNGP
      {
        auto t0 = std::chrono::high_resolution_clock::now();
        GEBTree tr = fit_spatial_geb(c_tr, y_tr, X_cov_tr, 3, 19, 5, 1e-2, 0.08, 1.5);
        auto cells = fit_tree_cells(tr, c_tr, y_tr, X_cov_tr, 1, 0, BagMode::None,
                                    6, true, 16, false, 9101ULL + n_big + rep, false, true);
        auto t1 = std::chrono::high_resolution_clock::now();
        std::mt19937_64 prng(9102ULL + n_big + rep);
        auto pred = predict_gaussian_nngp_joint(tr, cells, c_te, X_cov_te, B, prng, 16, 16);
        (void)pred;
        auto t2 = std::chrono::high_resolution_clock::now();
        double fm = 1000.0 * std::chrono::duration<double>(t1 - t0).count();
        double pm = 1000.0 * std::chrono::duration<double>(t2 - t1).count();
        reps_arr[2][rep] = {fm, pm, fm + pm, static_cast<int>(tr.leaf_nodes.size())};
      }
      // 3: Global Stationary NNGP
      {
        auto t0 = std::chrono::high_resolution_clock::now();
        GEBTree tr = make_single_cell_tree(n_big, root_bb);
        auto cells = fit_tree_cells(tr, c_tr, y_tr, X_cov_tr, 1, 0, BagMode::None,
                                    6, true, 16, false, 9201ULL + n_big + rep, false, true);
        auto t1 = std::chrono::high_resolution_clock::now();
        std::mt19937_64 prng(9202ULL + n_big + rep);
        auto pred = predict_gaussian_nngp_joint(tr, cells, c_te, X_cov_te, B, prng, 16, 16);
        (void)pred;
        auto t2 = std::chrono::high_resolution_clock::now();
        double fm = 1000.0 * std::chrono::duration<double>(t1 - t0).count();
        double pm = 1000.0 * std::chrono::duration<double>(t2 - t1).count();
        reps_arr[3][rep] = {fm, pm, fm + pm, 1};
      }
    }

    const std::string mnames[4] = {
      "SB-BPP (Proposed)", "SB-BPP (Proposed)", "Hard-Partition Gaussian NNGP", "Global Stationary NNGP"
    };
    const std::string lmodes[4] = {
      "capped_1200", "uncapped_nr", "none", "none"
    };
    for (int k = 0; k < 4; ++k) {
      double fm = 0, pm = 0, tm = 0, lf = 0;
      for (const auto& r : reps_arr[k]) { fm += r.fit_ms; pm += r.pred_ms; tm += r.tot_ms; lf += r.leaves; }
      fm /= R; pm /= R; tm /= R; lf /= R;
      double fse = 0, pse = 0, tse = 0;
      for (const auto& r : reps_arr[k]) {
        fse += (r.fit_ms - fm) * (r.fit_ms - fm);
        pse += (r.pred_ms - pm) * (r.pred_ms - pm);
        tse += (r.tot_ms - tm) * (r.tot_ms - tm);
      }
      fse = (R > 1) ? std::sqrt((fse / (R - 1)) / R) : 0.0;
      pse = (R > 1) ? std::sqrt((pse / (R - 1)) / R) : 0.0;
      tse = (R > 1) ? std::sqrt((tse / (R - 1)) / R) : 0.0;

      ofs << n_big << "," << R << "," << mnames[k] << "," << lmodes[k] << ","
          << std::fixed << std::setprecision(2) << lf << ","
          << fm << "," << fse << "," << pm << "," << pse << "," << tm << "," << tse << ","
          << "\"" << cpu_model << "\"," << omp_threads << "\n";
    }
    ofs.flush();
    log_os << "[Scaling] n=" << n_big << " (R=" << R << ", B=" << B << ") done.\n";
    std::cout << "[Scaling] n=" << n_big << " (R=" << R << ", B=" << B << ") done.\n" << std::flush;
  }
}

std::string detect_cpu_model() {
  std::ifstream cpuinfo("/proc/cpuinfo");
  std::string line;
  while (std::getline(cpuinfo, line)) {
    if (line.rfind("model name", 0) == 0) {
      auto pos = line.find(':');
      if (pos != std::string::npos) {
        std::string val = line.substr(pos + 1);
        size_t first = val.find_first_not_of(" \t");
        return (first != std::string::npos) ? val.substr(first) : val;
      }
    }
  }
  return "Unknown CPU";
}

// Export exact C++17 synthetic CONUS replicate datasets for CRAN R baselines
void run_export_conus_datasets(const std::string& export_dir, int R, int n_tr, int n_te) {
  std::filesystem::create_directories(export_dir);
  for (int mode = 0; mode < 2; ++mode) {
    bool block_holdout = (mode == 1);
    for (int rep = 0; rep < R; ++rep) {
      uint64_t seed = 20261299ULL + static_cast<uint64_t>(mode) * 5000ULL + static_cast<uint64_t>(rep);
      SimData dat = simulate_conus_precip(n_tr, n_te, block_holdout, seed);
      std::string prefix = export_dir + "/conus_m" + std::to_string(mode) + "_rep" + std::to_string(rep + 1);
      {
        std::ofstream tr_ofs(prefix + "_train.csv");
        tr_ofs << "s1,s2,elev,coast_prox,f_true,y_obs,regime\n" << std::setprecision(15);
        for (int i = 0; i < n_tr; ++i) {
          tr_ofs << dat.coords_tr[i].x << "," << dat.coords_tr[i].y << ","
                 << dat.X_cov_tr(i, 0) << "," << dat.X_cov_tr(i, 1) << ","
                 << dat.f_tr[i] << "," << dat.y_tr[i] << "," << (dat.reg_tr[i] + 1) << "\n";
        }
      }
      {
        std::ofstream te_ofs(prefix + "_test.csv");
        te_ofs << "s1,s2,elev,coast_prox,f_true,y_obs,regime\n" << std::setprecision(15);
        for (int i = 0; i < n_te; ++i) {
          te_ofs << dat.coords_te[i].x << "," << dat.coords_te[i].y << ","
                 << dat.X_cov_te(i, 0) << "," << dat.X_cov_te(i, 1) << ","
                 << dat.f_te[i] << "," << dat.y_te[i] << "," << (dat.reg_te[i] + 1) << "\n";
        }
      }
    }
  }
  std::cout << "Exported " << (2 * R) << " exact C++17 CONUS datasets (n_tr=" << n_tr
            << ", n_te=" << n_te << ") to " << export_dir << ".\n" << std::flush;
}

// One-replicate synthetic CONUS spatial map export (n_tr = 10,000, 40x40 grid, seed = 20261299)
void run_export_conus_map(int B = 399, uint64_t seed = 20261299ULL) {
  std::filesystem::create_directories("results");
  const int n_tr = 10000;
  const int g = 40;
  const int n_te = g * g;
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> unif(0.0, 1.0);
  std::normal_distribution<double> norm(0.0, 1.0);

  std::vector<Vec2> coords_tr(n_tr), coords_te(n_te);
  for (int i = 0; i < n_tr; ++i) coords_tr[i] = {unif(rng), unif(rng)};
  for (int ix = 0; ix < g; ++ix) {
    for (int iy = 0; iy < g; ++iy) {
      double gx = 0.015 + (0.97 / (g - 1)) * ix;
      double gy = 0.015 + (0.97 / (g - 1)) * iy;
      coords_te[ix * g + iy] = {gx, gy};
    }
  }

  int n_tot = n_tr + n_te;
  std::vector<Vec2> all_pts;
  all_pts.reserve(n_tot);
  all_pts.insert(all_pts.end(), coords_tr.begin(), coords_tr.end());
  all_pts.insert(all_pts.end(), coords_te.begin(), coords_te.end());

  std::array<std::vector<int>, 4> ridx;
  std::array<std::vector<Vec2>, 4> rpts;
  std::vector<int> reg_all(n_tot, 0);
  for (int i = 0; i < n_tot; ++i) {
    double x = all_pts[i].x, y = all_pts[i].y;
    int r = 0;
    if (x <= 0.12) r = 0;
    else if (x <= 0.35) r = 1;
    else if (x > 0.48 && y < 0.42) r = 3;
    else r = 2;
    reg_all[i] = r;
    ridx[r].push_back(i);
    rpts[r].push_back(all_pts[i]);
  }

  const double sig_r[4] = {0.95, 0.65, 0.85, 1.25};
  const double ell_r[4] = {0.08, 0.12, 0.15, 0.09};
  const double tau_r[4] = {0.75, 0.45, 0.65, 1.05};
  BBox unit_bb{0.0, 1.0, 0.0, 1.0};

  std::vector<double> w_all(n_tot, 0.0);
  for (int r = 0; r < 4; ++r) {
    auto wr = matern32_seq_draw(rpts[r], sig_r[r], ell_r[r], unit_bb, 24, rng);
    for (size_t k = 0; k < ridx[r].size(); ++k) w_all[ridx[r][k]] = wr[k];
  }

  const double sln = 0.85;
  const double mu_ln = std::exp(0.5 * sln * sln);
  const double sd_ln = std::sqrt((std::exp(sln * sln) - 1.0) * std::exp(sln * sln));
  const double alpha_par = 3.4;
  const double mu_par = 1.0 / (alpha_par - 1.0);
  const double sd_par = std::sqrt(alpha_par / ((alpha_par - 1.0) * (alpha_par - 1.0) * (alpha_par - 2.0)));
  auto extreme_eps = [&](double tau) {
    double u = unif(rng);
    double z;
    if (u < 0.88) z = (std::exp(sln * norm(rng)) - mu_ln) / sd_ln;
    else z = ((std::pow(std::max(unif(rng), 1e-12), -1.0 / alpha_par) - 1.0) - mu_par) / sd_par;
    return tau * z;
  };

  Mat X_cov_tr(n_tr, 2, 0.0), X_cov_te(n_te, 2, 0.0);
  std::vector<double> f_tr(n_tr), y_tr(n_tr), f_te(n_te), y_te(n_te);
  constexpr double TWO_PI = 6.283185307179586;

  for (int i = 0; i < n_tot; ++i) {
    double x = all_pts[i].x, y = all_pts[i].y;
    double elev = 1.3 * std::exp(-((x - 0.11) * (x - 0.11)) / 0.0025)
                + 1.8 * std::exp(-((x - 0.34) * (x - 0.34)) / 0.0060)
                + 0.6 * std::exp(-((x - 0.78) * (x - 0.78) + (y - 0.45) * (y - 0.45)) / 0.025)
                + 0.35 * norm(rng) - 0.6;
    double d_coast = std::min({x, 1.0 - x, y});
    double coast_prox = std::exp(-d_coast / 0.15) - 0.35 + 0.25 * norm(rng);
    int r = reg_all[i];
    double mu = 0.0;
    if (r == 0) mu = 1.65 + 0.55 * std::sin(TWO_PI * y) - 0.4 * x;
    else if (r == 1) mu = -1.15 + 0.35 * std::cos(TWO_PI * y) + 0.5 * (x - 0.22);
    else if (r == 3) mu = 1.45 + 0.55 * std::sin(TWO_PI * x) - 0.6 * y;
    else mu = -0.10 + 0.40 * std::cos(TWO_PI * x) + 0.35 * std::sin(TWO_PI * y);
    double fi = mu + 0.45 * elev + 0.55 * coast_prox + w_all[i];
    double yi = fi + extreme_eps(tau_r[r]);
    if (i < n_tr) {
      X_cov_tr(i, 0) = elev; X_cov_tr(i, 1) = coast_prox;
      f_tr[i] = fi; y_tr[i] = yi;
    } else {
      int j = i - n_tr;
      X_cov_te(j, 0) = elev; X_cov_te(j, 1) = coast_prox;
      f_te[j] = fi; y_te[j] = yi;
    }
  }

  GEBTree tree_part = fit_spatial_geb(coords_tr, y_tr, X_cov_tr,
                                      3, 19, 5, 1e-2, 0.08, 1.5);
  auto cells_sbbpp = fit_tree_cells(tree_part, coords_tr, y_tr, X_cov_tr,
                                    B, 0, BagMode::SpatialBlock, 6, true, 16, true, 170001ULL, false, true);
  std::mt19937_64 prng(171001ULL);
  auto pred = predict_bsp_joint(tree_part, cells_sbbpp, coords_te, X_cov_te, B, true, prng, 16, 16);

  std::vector<double> y_tr_sorted = y_tr;
  std::sort(y_tr_sorted.begin(), y_tr_sorted.end());
  double thr95 = quantile_sorted(y_tr_sorted, 0.95);

  std::ofstream map_ofs("results/sim_conus_map.csv");
  map_ofs << "s1,s2,true_f,pred_f,y_obs,exc95_prob,leaf_id\n";
  map_ofs << std::fixed << std::setprecision(5);
  for (int i = 0; i < n_te; ++i) {
    int c95 = 0;
    for (int b = 0; b < B; ++b) if (pred.y_draws[b][i] > thr95) ++c95;
    map_ofs << coords_te[i].x << "," << coords_te[i].y << ","
            << f_te[i] << "," << pred.mean_f[i] << "," << y_te[i] << ","
            << (static_cast<double>(c95) / B) << "," << tree_part.assign(coords_te[i]) << "\n";
  }

  // Record node depths via BFS from root (node 0)
  std::vector<int> depth(tree_part.nodes.size(), 0);
  if (!tree_part.nodes.empty()) {
    std::vector<int> q = {0};
    for (size_t qi = 0; qi < q.size(); ++qi) {
      int u = q[qi];
      if (!tree_part.nodes[u].is_leaf) {
        if (tree_part.nodes[u].left >= 0) {
          depth[tree_part.nodes[u].left] = depth[u] + 1;
          q.push_back(tree_part.nodes[u].left);
        }
        if (tree_part.nodes[u].right >= 0) {
          depth[tree_part.nodes[u].right] = depth[u] + 1;
          q.push_back(tree_part.nodes[u].right);
        }
      }
    }
  }

  std::ofstream sp_ofs("results/sim_conus_splits.csv");
  sp_ofs << "split_idx,depth,dim,cut,gain,p_cliff_bch,s_cliff,halo_eff,xmin,xmax,ymin,ymax\n";
  sp_ofs << std::fixed << std::setprecision(5);
  int sidx = 0;
  for (size_t nid = 0; nid < tree_part.nodes.size(); ++nid) {
    const auto& nd = tree_part.nodes[nid];
    if (!nd.is_leaf) {
      sp_ofs << sidx++ << "," << depth[nid] << "," << nd.dim << "," << nd.cut << ","
             << nd.gain << "," << nd.cliff.p_cliff_bch << "," << nd.cliff.s_cliff << ","
             << nd.halo_eff << "," << nd.bbox.xmin << "," << nd.bbox.xmax << ","
             << nd.bbox.ymin << "," << nd.bbox.ymax << "\n";
    }
  }
  std::cout << "Exported CONUS map (results/sim_conus_map.csv, " << n_te
            << " grid pts) and " << sidx
            << " fitted Spatial-GEB splits (results/sim_conus_splits.csv, seed="
            << seed << ", n_tr=" << n_tr << ", B=" << B << ").\n" << std::flush;
}

}  // namespace bsp2

int main(int argc, char** argv) {
  using namespace bsp2;
  std::string dump_dir;
  std::string export_conus_dir;
  bool export_conus_map = false;
  std::string only = "all";
  int reps_override = -1;
  int B_override = -1;
  int suite_filter = -1;
  int n_filter = -1;
  int g1_cell = -1;
  int rep_start = 0;
  int rep_end = -1;
  std::string ckpt_path;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--dump-parity" && i + 1 < argc) {
      dump_dir = argv[++i];
    } else if (arg == "--export-conus-dir" && i + 1 < argc) {
      export_conus_dir = argv[++i];
    } else if (arg == "--export-conus-map") {
      export_conus_map = true;
    } else if (arg == "--only" && i + 1 < argc) {
      only = argv[++i];
    } else if (arg == "--reps-test" && i + 1 < argc) {
      reps_override = std::stoi(argv[++i]);
    } else if (arg == "--B" && i + 1 < argc) {
      B_override = std::stoi(argv[++i]);
    } else if (arg == "--suite-id" && i + 1 < argc) {
      suite_filter = std::stoi(argv[++i]);
    } else if (arg == "--n-val" && i + 1 < argc) {
      n_filter = std::stoi(argv[++i]);
    } else if (arg == "--g1-cell" && i + 1 < argc) {
      g1_cell = std::stoi(argv[++i]);
    } else if (arg == "--rep-start" && i + 1 < argc) {
      rep_start = std::stoi(argv[++i]);
    } else if (arg == "--rep-end" && i + 1 < argc) {
      rep_end = std::stoi(argv[++i]);
    } else if (arg == "--ckpt" && i + 1 < argc) {
      ckpt_path = argv[++i];
    } else {
      std::cerr << "ERROR: unknown option or missing value: '" << arg << "'.\n";
      return 2;
    }
  }
  {
    static const char* const kOnly[] = {"all", "goal1", "goal2", "goal3", "tmgp", "conus", "scaling"};
    bool only_ok = false;
    for (const char* v : kOnly) only_ok = only_ok || (only == v);
    if (!only_ok) {
      std::cerr << "ERROR: --only '" << only << "' is not one of all, goal1, goal2, goal3, tmgp, conus, scaling.\n";
      return 2;
    }
  }

  if (!dump_dir.empty()) {
    run_dump_parity(dump_dir);
    return 0;
  }

  if (!export_conus_dir.empty()) {
    int R_exp = (reps_override > 0) ? reps_override : 20;
    run_export_conus_datasets(export_conus_dir, R_exp, 10000, 2000);
    return 0;
  }

  if (export_conus_map) {
    int B_map = (B_override > 0) ? B_override : 399;
    run_export_conus_map(B_map, 20261299ULL);
    return 0;
  }

  std::filesystem::create_directories("results");
  std::ofstream log_os("results/sim_run.log", (only == "all" ? std::ios::trunc : std::ios::app));
  std::string cpu_model = detect_cpu_model();
  int omp_threads = 1;
#ifdef _OPENMP
  omp_threads = omp_get_max_threads();
#endif

  auto t_all0 = std::chrono::high_resolution_clock::now();
  log_os << "========================================================================\n"
         << "SB-BPP ADEMP Benchmark Suite (Weibull type-6 quantiles)\n"
         << "CPU: " << cpu_model << " | OpenMP threads: " << omp_threads << "\n"
         << "only=" << only << " | reps_override=" << reps_override
         << " | B_override=" << B_override
         << " | suite_id=" << suite_filter << " | n_val=" << n_filter
         << " | g1_cell=" << g1_cell << "\n"
         << "========================================================================\n";
  std::cout << "SB-BPP ADEMP Benchmark Suite | CPU: " << cpu_model
            << " | OpenMP threads: " << omp_threads << "\n" << std::flush;

  int R_g1 = (reps_override > 0) ? reps_override : 500;
  int R_g2 = (reps_override > 0) ? reps_override : 500;
  int R_g3 = (reps_override > 0) ? reps_override : 500;
  int R_tm = (reps_override > 0) ? reps_override : 500;
  int R_co = (reps_override > 0) ? reps_override : 100;
  int R_sc = (reps_override > 0) ? std::min(reps_override, 10) : 10;

  // B=999 for Goals 1-2 (order stats 25, 975 -> exact 95.00% coverage)
  // B=399 for Suites 1-4, T_mgp, CONUS, Scaling (order stats 10, 390, 396 -> exact 95.00% & 1.00%)
  int B_g12 = (B_override > 0) ? B_override : 999;
  int B_main = (B_override > 0) ? B_override : 399;

  if (only == "all" || only == "goal1") run_goal1_thm3a(R_g1, B_g12, log_os, g1_cell);
  if (only == "all" || only == "goal2") run_goal2_factorial(R_g2, B_g12, log_os, n_filter);
  if (only == "all" || only == "goal3") run_goal3_suites(R_g3, 1600, B_main, log_os, suite_filter, rep_start, rep_end, ckpt_path);
  if (only == "all" || only == "tmgp") run_tmgp_ablation(R_tm, 1600, B_main, log_os, suite_filter);
  if (only == "all" || only == "conus") run_conus_benchmark(R_co, 10000, 2000, B_main, log_os);
  if (only == "all" || only == "scaling") run_scaling_benchmark(R_sc, B_main, cpu_model, omp_threads, log_os);

  auto t_all1 = std::chrono::high_resolution_clock::now();
  double tot_wall = std::chrono::duration<double>(t_all1 - t_all0).count();
  log_os << "Total wall time: " << std::fixed << std::setprecision(1) << tot_wall << " s.\n";
  std::cout << "Total wall time: " << std::fixed << std::setprecision(1) << tot_wall << " s.\n" << std::flush;
  return 0;
}
