// High-Performance OpenMP C++17 Projected L-BFGS (m=30) Solver for Erdos Minimum Overlap (C_1b).
// Supports BOTH:
//   - Mode 0: Exact-t-Elimination Augmented Lagrangian (zero smoothing bias, outer dual updates)
//   - Mode 1: Smooth LogSumExp Annealing (continuous tau schedule, zero stage reset)
// Uses 2x-faster Packed Real-to-Complex FFT (precomputed ONE_HAT + cached gradient = 4 FFTs/iter),
// Bertsekas reduced-subspace two-loop L-BFGS (m=30) on capped simplex {f in [0,1]^N : sum f = N/2},
// and supports double (fast) OR 80-bit long double (-DUSE_LDOUBLE, 19-digit precision).
//
// Compile:
//   g++ -std=c++17 -O3 -march=native -fopenmp -Wall -Wextra tao1b_lbfgs.cpp -o tao1b_lbfgs.exe
//   g++ -std=c++17 -O3 -march=native -fopenmp -DUSE_LDOUBLE -Wall -Wextra tao1b_lbfgs.cpp -o tao1b_lbfgs_ld.exe

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#include <omp.h>

using namespace std;

#ifdef USE_LDOUBLE
using Real = long double;
static constexpr Real PI_VAL = 3.141592653589793238462643383279502884L;
#else
using Real = double;
static constexpr Real PI_VAL = 3.141592653589793238462643383279502884;
#endif

struct Cpx { Real re, im; };
static inline Cpx c_add(Cpx a, Cpx b) { return {a.re + b.re, a.im + b.im}; }
static inline Cpx c_sub(Cpx a, Cpx b) { return {a.re - b.re, a.im - b.im}; }
static inline Cpx c_mul(Cpx a, Cpx b) { return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re}; }
static inline Cpx c_conj(Cpx a) { return {a.re, -a.im}; }

struct RealFFTPlan {
    size_t L, M;
    vector<size_t> rev;
    vector<Cpx> tw_c_fwd, tw_c_inv, tw_r_fwd, tw_r_inv;

    explicit RealFFTPlan(size_t L_) : L(L_), M(L_ / 2), rev(M),
                                      tw_c_fwd(M / 2), tw_c_inv(M / 2),
                                      tw_r_fwd(M / 2 + 1), tw_r_inv(M / 2 + 1) {
        int logM = 0;
        while ((size_t(1) << logM) < M) ++logM;
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < M; ++i) {
            size_t r = 0, x = i;
            for (int b = 0; b < logM; ++b) { r = (r << 1) | (x & 1); x >>= 1; }
            rev[i] = r;
        }
        #pragma omp parallel for schedule(static)
        for (size_t k = 0; k < M / 2; ++k) {
            Real ang = -Real(2.0) * PI_VAL * (Real)k / (Real)M;
            Real c = cos(ang), s = sin(ang);
            tw_c_fwd[k] = {c, s}; tw_c_inv[k] = {c, -s};
        }
        #pragma omp parallel for schedule(static)
        for (size_t k = 0; k <= M / 2; ++k) {
            Real ang = -Real(2.0) * PI_VAL * (Real)k / (Real)L;
            Real c = cos(ang), s = sin(ang);
            tw_r_fwd[k] = {c, s}; tw_r_inv[k] = {c, -s};
        }
    }

    void cfft(vector<Cpx>& a, bool inverse) const {
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < M; ++i) {
            size_t j = rev[i];
            if (i < j) swap(a[i], a[j]);
        }
        const auto& tw = inverse ? tw_c_inv : tw_c_fwd;
        for (size_t len = 2; len <= M; len <<= 1) {
            size_t half = len >> 1, step = M / len, blocks = M / len;
            if (blocks >= 32) {
                #pragma omp parallel for schedule(static)
                for (size_t b = 0; b < blocks; ++b) {
                    size_t i = b * len;
                    for (size_t j = 0; j < half; ++j) {
                        Cpx u = a[i + j], v = c_mul(a[i + j + half], tw[j * step]);
                        a[i + j] = c_add(u, v); a[i + j + half] = c_sub(u, v);
                    }
                }
            } else {
                for (size_t b = 0; b < blocks; ++b) {
                    size_t i = b * len;
                    #pragma omp parallel for schedule(static)
                    for (size_t j = 0; j < half; ++j) {
                        Cpx u = a[i + j], v = c_mul(a[i + j + half], tw[j * step]);
                        a[i + j] = c_add(u, v); a[i + j + half] = c_sub(u, v);
                    }
                }
            }
        }
        if (inverse) {
            Real invM = Real(1.0) / (Real)M;
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < M; ++i) { a[i].re *= invM; a[i].im *= invM; }
        }
    }

    void rfft(const vector<Real>& x, vector<Cpx>& X, vector<Cpx>& tmp) const {
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < M; ++i) tmp[i] = {x[2 * i], x[2 * i + 1]};
        cfft(tmp, false);
        X[0] = {tmp[0].re + tmp[0].im, Real(0.0)};
        X[M] = {tmp[0].re - tmp[0].im, Real(0.0)};
        #pragma omp parallel for schedule(static)
        for (size_t k = 1; k <= M / 2; ++k) {
            Cpx z1 = tmp[k], z2 = c_conj(tmp[M - k]);
            Cpx even = {Real(0.5) * (z1.re + z2.re), Real(0.5) * (z1.im + z2.im)};
            Cpx odd  = {Real(0.5) * (z1.im - z2.im), Real(-0.5) * (z1.re - z2.re)};
            Cpx w_odd = c_mul(tw_r_fwd[k], odd);
            X[k] = c_add(even, w_odd);
            X[M - k] = c_conj(c_sub(even, w_odd));
        }
    }

    void irfft(const vector<Cpx>& X, vector<Real>& x, vector<Cpx>& tmp) const {
        tmp[0] = {Real(0.5) * (X[0].re + X[M].re), Real(0.5) * (X[0].re - X[M].re)};
        #pragma omp parallel for schedule(static)
        for (size_t k = 1; k <= M / 2; ++k) {
            Cpx xk = X[k], xmk = c_conj(X[M - k]);
            Cpx even = {Real(0.5) * (xk.re + xmk.re), Real(0.5) * (xk.im + xmk.im)};
            Cpx w_diff = c_mul(tw_r_inv[k], c_sub(xk, xmk));
            Cpx odd = {Real(0.5) * w_diff.re, Real(0.5) * w_diff.im};
            Cpx i_odd = {-odd.im, odd.re};
            tmp[k] = c_add(even, i_odd);
            tmp[M - k] = c_conj(c_sub(even, i_odd));
        }
        cfft(tmp, true);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < M; ++i) { x[2 * i] = tmp[i].re; x[2 * i + 1] = tmp[i].im; }
    }
};

void project_capped_simplex(vector<Real>& x) {
    const size_t n = x.size();
    const Real target = Real(0.5) * (Real)n;
    Real lo = Real(1e100), hi = Real(-1e100);
    #pragma omp parallel for reduction(min:lo) reduction(max:hi) schedule(static)
    for (size_t i = 0; i < n; ++i) {
        Real v = x[i];
        if (v - Real(1.0) < lo) lo = v - Real(1.0);
        if (v > hi) hi = v;
    }
    // Exact Kahan-compensated capped-simplex projection (zero parallel summation drift!)
    const int iters = (sizeof(Real) > 8) ? 74 : 58;
    for (int it = 0; it < iters; ++it) {
        Real mid = Real(0.5) * (lo + hi);
        int nt = omp_get_max_threads();
        vector<Real> psum(nt, Real(0.0));
        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            Real sum = Real(0.0), comp = Real(0.0);
            #pragma omp for schedule(static)
            for (size_t i = 0; i < n; ++i) {
                Real c = x[i] - mid;
                if (c < Real(0.0)) c = Real(0.0); else if (c > Real(1.0)) c = Real(1.0);
                Real y = c - comp;
                Real t = sum + y;
                comp = (t - sum) - y;
                sum = t;
            }
            psum[tid] = sum;
        }
        Real s = Real(0.0), comp = Real(0.0);
        for (int t = 0; t < nt; ++t) { Real y = psum[t] - comp; Real tt = s + y; comp = (tt - s) - y; s = tt; }
        if (s > target) lo = mid; else hi = mid;
    }
    Real lam = Real(0.5) * (lo + hi);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        Real c = x[i] - lam;
        if (c < Real(0.0)) c = Real(0.0); else if (c > Real(1.0)) c = Real(1.0);
        x[i] = c;
    }
}

struct Workspace {
    size_t n, L, M;
    RealFFTPlan fft;
    vector<Real> rbuf, corr, w_buf, lam;
    vector<Cpx> ONE_HAT, F, G, W, ctmp;
    Real lam_sq_sum = Real(0.0);

    static size_t next_pow2(size_t x) { size_t p = 1; while (p < x) p <<= 1; return p; }
    explicit Workspace(size_t n_) : n(n_), L(next_pow2(2 * n_)), M(L / 2), fft(L),
                                    rbuf(L, Real(0.0)), corr(L, Real(0.0)), w_buf(L, Real(0.0)), lam(L, Real(0.0)),
                                    ONE_HAT(M + 1), F(M + 1), G(M + 1), W(M + 1), ctmp(M) {
        for (size_t i = 0; i < n; ++i) rbuf[i] = Real(1.0);
        fft.rfft(rbuf, ONE_HAT, ctmp);
    }

    void compute_grad_from_cache(vector<Real>& grad) {
        const Real scale = Real(2.0) / (Real)n;
        fft.rfft(w_buf, W, ctmp);
        #pragma omp parallel for schedule(static)
        for (size_t k = 0; k <= M; ++k) {
            W[k] = c_sub(c_mul(c_conj(W[k]), G[k]), c_mul(W[k], F[k]));
        }
        fft.irfft(W, rbuf, ctmp);
        grad.resize(n);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i) grad[i] = scale * rbuf[i];
    }

    void eval_corr(const vector<Real>& f, Real& true_max) {
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < L; ++i) rbuf[i] = (i < n) ? f[i] : Real(0.0);
        fft.rfft(rbuf, F, ctmp);
        #pragma omp parallel for schedule(static)
        for (size_t k = 0; k <= M; ++k) {
            G[k] = c_sub(ONE_HAT[k], F[k]);
            W[k] = c_mul(c_conj(F[k]), G[k]);
        }
        fft.irfft(W, corr, ctmp);
        const Real scale = Real(2.0) / (Real)n;
        const size_t pad_lo = n, pad_hi = L - n;
        Real tmax = Real(-1.0);
        #pragma omp parallel for reduction(max:tmax) schedule(static)
        for (size_t r = 0; r < L; ++r) {
            if (r >= pad_lo && r <= pad_hi) continue;
            Real val = scale * corr[r];
            corr[r] = val;
            if (val > tmax) tmax = val;
        }
        true_max = tmax;
    }

    void eval_lse(const vector<Real>& f, Real tau, Real& true_max, Real& obj_val, vector<Real>* grad) {
        eval_corr(f, true_max);
        const size_t pad_lo = n, pad_hi = L - n;
        const Real inv_tau = Real(1.0) / tau;
        Real sum_exp = Real(0.0);
        #pragma omp parallel for reduction(+:sum_exp) schedule(static)
        for (size_t r = 0; r < L; ++r) {
            if (r >= pad_lo && r <= pad_hi) { w_buf[r] = Real(0.0); continue; }
            Real z = (corr[r] - true_max) * inv_tau;
            Real e = (z > Real(-700.0)) ? exp(z) : Real(0.0);
            w_buf[r] = e;
            sum_exp += e;
        }
        obj_val = true_max + tau * log(sum_exp);
        Real inv_s = Real(1.0) / sum_exp;
        #pragma omp parallel for schedule(static)
        for (size_t r = 0; r < L; ++r) w_buf[r] *= inv_s;
        if (grad) compute_grad_from_cache(*grad);
    }

    void eval_al(const vector<Real>& f, Real rho, Real& true_max, Real& t_star, Real& phi_val,
                 vector<Real>* grad, bool update_lam) {
        eval_corr(f, true_max);
        const size_t pad_lo = n, pad_hi = L - n;
        const Real inv_rho = Real(1.0) / rho;
        Real s_max = Real(-1e100);
        #pragma omp parallel for reduction(max:s_max) schedule(static)
        for (size_t r = 0; r < L; ++r) {
            if (r >= pad_lo && r <= pad_hi) continue;
            Real sr = corr[r] + lam[r] * inv_rho;
            if (sr > s_max) s_max = sr;
        }
        Real lo = s_max - inv_rho, hi = s_max;
        const int b_iters = (sizeof(Real) > 8) ? 72 : 56;
        for (int it = 0; it < b_iters; ++it) {
            Real mid = Real(0.5) * (lo + hi), sm = Real(0.0);
            #pragma omp parallel for reduction(+:sm) schedule(static)
            for (size_t r = 0; r < L; ++r) {
                if (r >= pad_lo && r <= pad_hi) continue;
                Real v = lam[r] + rho * (corr[r] - mid);
                if (v > Real(0.0)) sm += v;
            }
            if (sm > Real(1.0)) lo = mid; else hi = mid;
        }
        t_star = Real(0.5) * (lo + hi);
        Real w_sq = Real(0.0), w_sum = Real(0.0);
        #pragma omp parallel for reduction(+:w_sq,w_sum) schedule(static)
        for (size_t r = 0; r < L; ++r) {
            if (r >= pad_lo && r <= pad_hi) { w_buf[r] = Real(0.0); continue; }
            Real v = lam[r] + rho * (corr[r] - t_star);
            if (v > Real(0.0)) { w_buf[r] = v; w_sq += v * v; w_sum += v; }
            else w_buf[r] = Real(0.0);
        }
        phi_val = t_star + Real(0.5) * inv_rho * (w_sq - lam_sq_sum);
        if (update_lam) {
            Real inv_ws = (w_sum > Real(0.0)) ? (Real(1.0) / w_sum) : Real(1.0);
            Real new_sq = Real(0.0);
            #pragma omp parallel for reduction(+:new_sq) schedule(static)
            for (size_t r = 0; r < L; ++r) { Real nl = w_buf[r] * inv_ws; lam[r] = nl; new_sq += nl * nl; }
            lam_sq_sum = new_sq;
        }
        if (grad) compute_grad_from_cache(*grad);
    }
};

// Bertsekas Projected Two-Loop L-BFGS on capped simplex [0,1]^N cap {sum = N/2}
struct ProjectedLBFGS {
    int max_m;
    deque<vector<Real>> S, Y;
    deque<Real> RHO;

    explicit ProjectedLBFGS(int m = 25) : max_m(m) {}
    void clear() { S.clear(); Y.clear(); RHO.clear(); }

    void push(const vector<Real>& s, const vector<Real>& y) {
        const size_t n = s.size();
        Real sy = Real(0.0), ss = Real(0.0), yy = Real(0.0);
        #pragma omp parallel for reduction(+:sy,ss,yy) schedule(static)
        for (size_t i = 0; i < n; ++i) { sy += s[i] * y[i]; ss += s[i] * s[i]; yy += y[i] * y[i]; }
        if (sy > Real(1e-14) * sqrt(ss * yy) && sy > Real(1e-36)) {
            if ((int)S.size() >= max_m) { S.pop_front(); Y.pop_front(); RHO.pop_front(); }
            S.push_back(s); Y.push_back(y); RHO.push_back(Real(1.0) / sy);
        }
    }

    // Compute projected quasi-Newton search direction d (so x + step*d descends)
    void direction(const vector<Real>& x, const vector<Real>& g, vector<Real>& d) {
        const size_t n = x.size();
        // Estimate mass multiplier mu on strictly interior coordinates
        Real mu_sum = Real(0.0);
        size_t int_cnt = 0;
        #pragma omp parallel for reduction(+:mu_sum,int_cnt) schedule(static)
        for (size_t i = 0; i < n; ++i) {
            if (x[i] > Real(1e-12) && x[i] < Real(1.0) - Real(1e-12)) { mu_sum += g[i]; ++int_cnt; }
        }
        Real mu = (int_cnt > 0) ? (mu_sum / (Real)int_cnt) : Real(0.0);

        // Identify free mask (non-binding coordinates) & reduced gradient q
        vector<uint8_t> free_mask(n, 1);
        vector<Real> q(n, Real(0.0));
        size_t free_cnt = 0;
        Real free_gsum = Real(0.0);
        #pragma omp parallel for reduction(+:free_cnt,free_gsum) schedule(static)
        for (size_t i = 0; i < n; ++i) {
            Real pg = g[i] - mu;
            if ((x[i] <= Real(1e-14) && pg > Real(0.0)) || (x[i] >= Real(1.0) - Real(1e-14) && pg < Real(0.0))) {
                free_mask[i] = 0;
                q[i] = Real(0.0);
            } else {
                free_mask[i] = 1;
                q[i] = pg;
                ++free_cnt;
                free_gsum += pg;
            }
        }
        if (free_cnt > 0) {
            Real shift = free_gsum / (Real)free_cnt;
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < n; ++i) if (free_mask[i]) q[i] -= shift;
        }

        const int m = (int)S.size();
        if (m == 0) {
            d.resize(n);
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < n; ++i) d[i] = -q[i];
            return;
        }

        vector<Real> alpha(m, Real(0.0)), rho_free(m, Real(0.0));
        int last_valid = -1;
        for (int j = 0; j < m; ++j) {
            Real sy = Real(0.0), ss = Real(0.0), yy = Real(0.0);
            const auto& sj = S[j];
            const auto& yj = Y[j];
            #pragma omp parallel for reduction(+:sy,ss,yy) schedule(static)
            for (size_t i = 0; i < n; ++i) {
                if (free_mask[i]) { sy += sj[i] * yj[i]; ss += sj[i] * sj[i]; yy += yj[i] * yj[i]; }
            }
            if (sy > Real(1e-12) * sqrt(ss * yy) && sy > Real(1e-36)) {
                rho_free[j] = Real(1.0) / sy;
                last_valid = j;
            }
        }
        if (last_valid < 0) {
            d.resize(n);
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < n; ++i) d[i] = -q[i];
            return;
        }

        for (int j = m - 1; j >= 0; --j) {
            if (rho_free[j] == Real(0.0)) continue;
            Real dot = Real(0.0);
            const auto& sj = S[j];
            const auto& yj = Y[j];
            #pragma omp parallel for reduction(+:dot) schedule(static)
            for (size_t i = 0; i < n; ++i) if (free_mask[i]) dot += sj[i] * q[i];
            Real a = rho_free[j] * dot;
            alpha[j] = a;
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < n; ++i) if (free_mask[i]) q[i] -= a * yj[i];
        }

        // Initial Hessian scaling gamma = (s^T y) / (y^T y) on last valid free pair
        Real sy_last = Real(1.0) / rho_free[last_valid];
        Real yy_last = Real(0.0);
        const auto& yl = Y[last_valid];
        #pragma omp parallel for reduction(+:yy_last) schedule(static)
        for (size_t i = 0; i < n; ++i) if (free_mask[i]) yy_last += yl[i] * yl[i];
        Real gamma = (yy_last > Real(1e-36)) ? (sy_last / yy_last) : Real(1.0);

        d.resize(n);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i) d[i] = free_mask[i] ? (gamma * q[i]) : Real(0.0);

        for (int j = 0; j < m; ++j) {
            if (rho_free[j] == Real(0.0)) continue;
            Real dot = Real(0.0);
            const auto& sj = S[j];
            const auto& yj = Y[j];
            #pragma omp parallel for reduction(+:dot) schedule(static)
            for (size_t i = 0; i < n; ++i) if (free_mask[i]) dot += yj[i] * d[i];
            Real beta = rho_free[j] * dot;
            Real coef = alpha[j] - beta;
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < n; ++i) if (free_mask[i]) d[i] += sj[i] * coef;
        }

        // Negate and zero-mean on free set; verify descent g^T d < 0
        Real dsum = Real(0.0);
        #pragma omp parallel for reduction(+:dsum) schedule(static)
        for (size_t i = 0; i < n; ++i) {
            if (free_mask[i]) { d[i] = -d[i]; dsum += d[i]; }
            else d[i] = Real(0.0);
        }
        if (free_cnt > 0) {
            Real dshift = dsum / (Real)free_cnt;
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < n; ++i) if (free_mask[i]) d[i] -= dshift;
        }

        Real gtd = Real(0.0);
        #pragma omp parallel for reduction(+:gtd) schedule(static)
        for (size_t i = 0; i < n; ++i) gtd += g[i] * d[i];
        if (gtd >= Real(0.0)) {
            clear();
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < n; ++i) d[i] = free_mask[i] ? -(g[i] - mu) : Real(0.0);
        }
    }
};

vector<Real> load_u64_bin(const string& path, uint64_t D, size_t downsample, size_t upsample) {
    ifstream in(path, ios::binary | ios::ate);
    if (!in) throw runtime_error("Cannot open " + path);
    size_t bytes = (size_t)in.tellg(); in.seekg(0);
    size_t n_in = bytes / sizeof(uint64_t);
    vector<uint64_t> q(n_in);
    in.read(reinterpret_cast<char*>(q.data()), bytes);
    vector<Real> f(n_in);
    Real invD = Real(1.0) / (Real)D;
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n_in; ++i) f[i] = (Real)q[i] * invD;
    if (downsample > 1) {
        size_t n_out = n_in / downsample;
        vector<Real> fc(n_out);
        Real invF = Real(1.0) / (Real)downsample;
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n_out; ++i) {
            Real sm = Real(0.0);
            for (size_t j = 0; j < downsample; ++j) sm += f[i * downsample + j];
            fc[i] = sm * invF;
        }
        f = move(fc);
    }
    if (upsample > 1) {
        size_t n_cur = f.size();
        vector<Real> fu(n_cur * upsample);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n_cur; ++i)
            for (size_t j = 0; j < upsample; ++j) fu[i * upsample + j] = f[i];
        f = move(fu);
    }
    project_capped_simplex(f);
    return f;
}

void save_u64_bin(const string& path, const vector<Real>& f, uint64_t D) {
    const size_t n = f.size();
    const unsigned __int128 target = (unsigned __int128)(n / 2) * (unsigned __int128)D;
    vector<uint64_t> q(n);
    vector<pair<double, uint32_t>> rem(n);
    unsigned __int128 cur_sum = 0;
    for (size_t i = 0; i < n; ++i) {
        Real clamped = max(Real(0.0), min(Real(1.0), f[i]));
        Real scaled = clamped * (Real)D;
        uint64_t fl = (uint64_t)floor(scaled);
        if (fl > D) fl = D;
        q[i] = fl; cur_sum += fl; rem[i] = {(double)(scaled - (Real)fl), (uint32_t)i};
    }
    if (cur_sum < target) {
        uint64_t diff = (uint64_t)(target - cur_sum);
        if (diff > n) {
            size_t n_free = 0;
            for (size_t i = 0; i < n; ++i) if (q[i] > 1000 && q[i] < D - 1000) ++n_free;
            uint64_t add = diff / n_free;
            for (size_t i = 0; i < n; ++i) if (q[i] > 1000 && q[i] < D - 1000) { q[i] += add; diff -= add; }
        }
        sort(rem.begin(), rem.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        for (size_t k = 0; k < n && diff > 0; ++k) if (q[rem[k].second] < D) { q[rem[k].second]++; diff--; }
    } else if (cur_sum > target) {
        uint64_t diff = (uint64_t)(cur_sum - target);
        if (diff > n) {
            size_t n_free = 0;
            for (size_t i = 0; i < n; ++i) if (q[i] > 1000 && q[i] < D - 1000) ++n_free;
            uint64_t sub = diff / n_free;
            for (size_t i = 0; i < n; ++i) if (q[i] > 1000 && q[i] < D - 1000) { q[i] -= sub; diff -= sub; }
        }
        sort(rem.begin(), rem.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        for (size_t k = 0; k < n && diff > 0; ++k) if (q[rem[k].second] > 0) { q[rem[k].second]--; diff--; }
    }
    ofstream out(path, ios::binary);
    out.write(reinterpret_cast<const char*>(q.data()), n * sizeof(uint64_t));
}

int main(int argc, char** argv) try {
    if (argc < 5) {
        cerr << "Usage: tao1b_lbfgs IN.bin OUT.bin DOWNSAMPLE UPSAMPLE [MODE=0(AL)|1(LSE)] [PARAM=1e6|1e-9] [STAGES=20] [ITERS=40] [M=25]\n";
        return 2;
    }
    string in_path = argv[1], out_path = argv[2];
    size_t down = stoull(argv[3]), up = stoull(argv[4]);
    int mode = argc >= 6 ? stoi(argv[5]) : 0;
    Real param = argc >= 7 ? (Real)stod(argv[6]) : (mode == 0 ? Real(1e6) : Real(1e-9));
    int stages = argc >= 8 ? stoi(argv[7]) : 20;
    int iters = argc >= 9 ? stoi(argv[8]) : 40;
    int hist_m = argc >= 10 ? stoi(argv[9]) : 25;

    const uint64_t D = 1000000000000000000ULL;
    const Real RECORD = Real(0.380855628332931703L);
    const Real ls_eps = (sizeof(Real) > 8) ? Real(1e-19L) : Real(2e-16);

    auto t0 = chrono::steady_clock::now();
    auto x = load_u64_bin(in_path, D, down, up);
    const size_t n = x.size();
    Workspace ws(n);

    Real tm0, ts0 = Real(0.0), obj0;
    vector<Real> g(n), d(n), xn(n), s_vec(n), y_vec(n);
    if (mode == 0) ws.eval_al(x, max(param, Real(1e7)), tm0, ts0, obj0, &g, true);
    else ws.eval_lse(x, param, tm0, obj0, &g);

    Real best_tm = tm0;
    vector<Real> best_x = x;
    cerr << "[start-lbfgs] sizeof(Real)=" << sizeof(Real) << " threads=" << omp_get_max_threads()
         << " N=" << n << " L=" << ws.L << " mode=" << (mode ? "LSE" : "AL")
         << " init_max=" << fixed << setprecision(18) << tm0
         << " (vs_rec=" << scientific << setprecision(3) << (double)(tm0 - RECORD) << ")"
         << " param=" << (double)param << " m=" << hist_m << fixed << "\n";

    ProjectedLBFGS lbfgs(hist_m);
    Real prev_viol = Real(1e100);

    for (int st = 1; st <= stages; ++st) {
        lbfgs.clear();
        Real tm, ts = Real(0.0), obj;
        if (mode == 0) ws.eval_al(x, param, tm, ts, obj, &g, false);
        else ws.eval_lse(x, param, tm, obj, &g);

        int acc = 0;
        Real last_step = Real(0.0);
        for (int it = 1; it <= iters; ++it) {
            lbfgs.direction(x, g, d);

            Real step = (lbfgs.S.empty()) ? Real(1e-2) : Real(1.0);
            if (lbfgs.S.empty()) {
                Real dmax = Real(0.0);
                #pragma omp parallel for reduction(max:dmax) schedule(static)
                for (size_t i = 0; i < n; ++i) dmax = max(dmax, fabs(d[i]));
                Real target_move = (mode == 1 && param < Real(1e-15)) ? Real(1e-11) : Real(1e-5);
                if (dmax > Real(0.0)) step = min(Real(1e4), target_move / dmax);
            }

            bool ok = false;
            Real tmn = Real(0.0), tsn = Real(0.0), objn = Real(0.0);
            for (int ls = 0; ls < 30; ++ls) {
                #pragma omp parallel for schedule(static)
                for (size_t i = 0; i < n; ++i) xn[i] = x[i] + step * d[i];
                project_capped_simplex(xn);

                Real gtd = Real(0.0);
                #pragma omp parallel for reduction(+:gtd) schedule(static)
                for (size_t i = 0; i < n; ++i) gtd += g[i] * (xn[i] - x[i]);

                if (mode == 0) ws.eval_al(xn, param, tmn, tsn, objn, nullptr, false);
                else ws.eval_lse(xn, param, tmn, objn, nullptr);

                if (objn <= obj + Real(1e-4) * gtd + ls_eps) {
                    ok = true;
                    break;
                }
                step *= Real(0.4);
                if (step < Real(1e-16)) break;
            }
            if (!ok) {
                if (!lbfgs.S.empty()) { lbfgs.clear(); continue; }
                break;
            }

            ++acc;
            last_step = step;
            vector<Real> g_new(n);
            ws.compute_grad_from_cache(g_new);

            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < n; ++i) { s_vec[i] = xn[i] - x[i]; y_vec[i] = g_new[i] - g[i]; }
            lbfgs.push(s_vec, y_vec);

            x = xn;
            g = move(g_new);
            tm = tmn; ts = tsn; obj = objn;

            if (tm < best_tm) {
                best_tm = tm;
                best_x = x;
                if (best_tm < RECORD) {
                    cerr << "  *** NEW WORLD RECORD (st=" << st << " it=" << it << "): "
                         << fixed << setprecision(19) << best_tm
                         << " (delta=" << scientific << setprecision(3) << (double)(best_tm - RECORD) << ") ***\n";
                }
            }
        }

        Real viol = Real(0.0);
        if (mode == 0) {
            ws.eval_al(x, param, tm, ts, obj, nullptr, true);
            viol = tm - ts;
            if (tm < best_tm) { best_tm = tm; best_x = x; }
        } else {
            viol = obj - tm; // LSE smoothing gap tau * log(sum_exp)
        }

        double sec = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
        cerr << "[st " << setw(2) << st << " t=" << fixed << setprecision(1) << setw(6) << sec << "s"
             << " acc=" << setw(2) << acc << " stp=" << scientific << setprecision(1) << (double)last_step
             << "] cur=" << fixed << setprecision(18) << tm
             << " best=" << best_tm
             << " (vs_rec=" << scientific << setprecision(3) << (double)(best_tm - RECORD) << ")"
             << " viol=" << (double)viol << " p=" << (double)param << fixed << "\n";

        if (best_tm < tm0) save_u64_bin(out_path, best_x, D);
        save_u64_bin(out_path + ".ckpt", x, D);

        if (mode == 0) {
            if (viol > Real(0.75) * prev_viol && viol > Real(1e-16) && param < Real(1e12)) param *= Real(1.5);
            prev_viol = viol;
        } else {
            param *= Real(0.35);
            if (param < Real(1e-18)) param = Real(1e-18);
        }
    }
    if (best_tm < tm0) save_u64_bin(out_path, best_x, D);
    cerr << "[done] N=" << n << " best=" << fixed << setprecision(19) << best_tm
         << " (vs_rec=" << scientific << setprecision(3) << (double)(best_tm - RECORD) << ")\n";
    return 0;
} catch (const exception& e) {
    cerr << "ERROR: " << e.what() << "\n";
    return 1;
}
