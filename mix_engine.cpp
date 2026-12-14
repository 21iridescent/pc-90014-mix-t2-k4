// mix_engine.cpp — Ultra-fast Apple Accelerate real-2D FFT (vDSP_fft2d_zriptD) forward
// + exact discrete reverse-mode adjoint for PC-90014 (MIX-T2-K4).
// Compile on macOS ARM64:
//   clang++ -std=c++17 -O3 -ffast-math -mcpu=native -dynamiclib -framework Accelerate mix_engine.cpp -o libmix.dylib

#include <Accelerate/Accelerate.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

constexpr int K_MAX = 4;
constexpr int N_MODES = 40;
constexpr int N_SLABS = 100;
constexpr double T_FINAL = 10.0;
constexpr double KAPPA = 1e-3;

struct Mode {
    int p;
    int q;
};

struct MixEngine {
    int log2M;
    int M;
    int half;    // M / 2
    int R;       // half + 1 (rfft2 columns: kx = 0 .. half)
    int N2;      // M * M
    int NS;      // M * R (rfft2 spectral array size)
    int Nc;
    int substeps;
    int p_order;
    FFTSetupD fft_setup;

    std::vector<Mode> modes;
    std::vector<double> kx_s;      // size NS
    std::vector<double> ky_s;      // size NS
    std::vector<double> k2_s;      // size NS
    std::vector<double> k2inv_s;   // size NS
    std::vector<double> w_s;       // rfft2 Parseval weights (1 on kx=0,half; 2 on interior)
    std::vector<uint8_t> keep_s;   // size NS

    // vDSP scratch buffers (size M * half)
    std::vector<double> c_re, c_im;
    std::vector<double> tmp_re, tmp_im;

    // Velocity on M x M grid (for all slabs or current slab)
    std::vector<double> ug_all, vg_all; // N_SLABS * N2

    // Saved (fx, fy) on M x M grid during forward pass: N_SLABS * substeps * p_order * N2
    // At M=128, substeps=2, p=10: 100 * 2 * 10 * 16384 * 8 B = 262 MB (tiny on 16 GB Mac mini!)
    bool cache_all_slabs;
    std::vector<double> save_fx, save_fy;
    // Fallback slab checkpoints if cache_all_slabs == false (for M >= 256)
    std::vector<double> slab_th_re, slab_th_im;

    // Working spectral buffers (size NS)
    std::vector<double> cur_re, cur_im;
    std::vector<double> w_re, w_im;
    std::vector<double> acc_re, acc_im;
    std::vector<double> nxt_re, nxt_im;
    std::vector<double> lam_re, lam_im;
    std::vector<double> bar_re, bar_im;
    std::vector<double> s1_re, s1_im, s2_re, s2_im;

    // Working grid buffers (size N2)
    std::vector<double> g_fx, g_fy, g_adv, g_badv, g_gu, g_gv;

    MixEngine(int log2M_, int Nc_, int substeps_, int p_order_)
        : log2M(log2M_), M(1 << log2M_), half(1 << (log2M_ - 1)), R(half + 1),
          N2(M * M), NS(M * R), Nc(Nc_), substeps(substeps_), p_order(p_order_) {
        fft_setup = vDSP_create_fftsetupD(log2M, kFFTRadix2);
        for (int p = 0; p <= K_MAX; ++p) {
            for (int q = -K_MAX; q <= K_MAX; ++q) {
                if (p > 0 || q > 0) modes.push_back({p, q});
            }
        }

        kx_s.resize(NS);
        ky_s.resize(NS);
        k2_s.resize(NS);
        k2inv_s.resize(NS);
        w_s.resize(NS);
        keep_s.resize(NS);

        for (int iy = 0; iy < M; ++iy) {
            int ky = (iy < half) ? iy : (iy - M);
            for (int ix = 0; ix < R; ++ix) {
                int idx = iy * R + ix;
                // Zero derivative at Nyquist ix == half or iy == half for exact real-DFT consistency
                kx_s[idx] = (ix == half) ? 0.0 : double(ix);
                ky_s[idx] = (iy == half) ? 0.0 : double(ky);
                double k2 = double(ix * ix + ky * ky);
                k2_s[idx] = k2;
                k2inv_s[idx] = (k2 > 0.0) ? (1.0 / k2) : 0.0;
                w_s[idx] = (ix == 0 || ix == half) ? 1.0 : 2.0;
                keep_s[idx] = (ix <= Nc && std::abs(ky) <= Nc) ? 1 : 0;
            }
        }

        c_re.resize(M * half);
        c_im.resize(M * half);
        tmp_re.resize(M * half);
        tmp_im.resize(M * half);

        ug_all.resize(size_t(N_SLABS) * N2);
        vg_all.resize(size_t(N_SLABS) * N2);

        // Cache all slabs in RAM if <= 600 MB total (true for M=128 m=2..4; false for M>=256)
        size_t total_slots = size_t(N_SLABS) * substeps * p_order;
        size_t bytes_needed = total_slots * size_t(N2) * 2 * sizeof(double);
        cache_all_slabs = (bytes_needed <= 600ULL * 1024 * 1024);
        if (cache_all_slabs) {
            save_fx.resize(total_slots * N2);
            save_fy.resize(total_slots * N2);
        } else {
            size_t slab_slots = size_t(substeps) * p_order;
            save_fx.resize(slab_slots * N2);
            save_fy.resize(slab_slots * N2);
            slab_th_re.resize(size_t(N_SLABS) * NS);
            slab_th_im.resize(size_t(N_SLABS) * NS);
        }

        cur_re.resize(NS); cur_im.resize(NS);
        w_re.resize(NS); w_im.resize(NS);
        acc_re.resize(NS); acc_im.resize(NS);
        nxt_re.resize(NS); nxt_im.resize(NS);
        lam_re.resize(NS); lam_im.resize(NS);
        bar_re.resize(NS); bar_im.resize(NS);
        s1_re.resize(NS); s1_im.resize(NS);
        s2_re.resize(NS); s2_im.resize(NS);

        g_fx.resize(N2); g_fy.resize(N2);
        g_adv.resize(N2); g_badv.resize(N2);
        g_gu.resize(N2); g_gv.resize(N2);
    }

    ~MixEngine() {
        if (fft_setup) vDSP_destroy_fftsetupD(fft_setup);
    }

    // Real grid g[N2] -> rfft2 spectral (out_re, out_im)[NS] divided by scale_div (use N2 for to_spec, 1.0 for raw DFT)
    void rfft2_fwd(const double* g, double* out_re, double* out_im, double scale_mul) {
        // Pack even/odd x into c_re, c_im
        for (int i = 0; i < M * half; ++i) {
            c_re[i] = g[2 * i];
            c_im[i] = g[2 * i + 1];
        }
        DSPDoubleSplitComplex sc{c_re.data(), c_im.data()};
        DSPDoubleSplitComplex tmp{tmp_re.data(), tmp_im.data()};
        vDSP_fft2d_zriptD(fft_setup, &sc, 1, 0, &tmp, log2M, log2M, kFFTDirection_Forward);

        // vDSP_fft2d_zriptD forward has factor 2.0 relative to standard DFT
        const double scf = 0.5 * scale_mul;

        // Interior columns ix = 1 .. half - 1
        for (int iy = 0; iy < M; ++iy) {
            const int src_row = iy * half;
            const int dst_row = iy * R;
            for (int ix = 1; ix < half; ++ix) {
                out_re[dst_row + ix] = scf * c_re[src_row + ix];
                out_im[dst_row + ix] = scf * c_im[src_row + ix];
            }
        }
        // Packed column 0 (vDSP real-FFT layout on realp[*,0] for kx=0 and imagp[*,0] for kx=half):
        //   row 0 = DC (ky=0), row 1 = Nyq (ky=half), rows (2*ky, 2*ky+1) = (Re, Im) for ky=1..half-1.
        out_re[0] = scf * c_re[0];
        out_im[0] = 0.0;
        out_re[half * R] = scf * c_re[1 * half];
        out_im[half * R] = 0.0;
        out_re[half] = scf * c_im[0];
        out_im[half] = 0.0;
        out_re[half * R + half] = scf * c_im[1 * half];
        out_im[half * R + half] = 0.0;

        for (int ky = 1; ky < half; ++ky) {
            int nky = M - ky;
            double r0 = scf * c_re[(2 * ky) * half];
            double i0 = scf * c_re[(2 * ky + 1) * half];
            out_re[ky * R] = r0;
            out_im[ky * R] = i0;
            out_re[nky * R] = r0;
            out_im[nky * R] = -i0;

            double rh = scf * c_im[(2 * ky) * half];
            double ih = scf * c_im[(2 * ky + 1) * half];
            out_re[ky * R + half] = rh;
            out_im[ky * R + half] = ih;
            out_re[nky * R + half] = rh;
            out_im[nky * R + half] = -ih;
        }
    }

    // rfft2 spectral (in_re, in_im)[NS] -> real grid out[N2] computing sum_k in_k e^{+i k.x} (EXACT check.py to_grid!)
    void irfft2_inv(const double* in_re, const double* in_im, double* out) {
        // Interior columns ix = 1 .. half - 1
        for (int iy = 0; iy < M; ++iy) {
            const int dst_row = iy * half;
            const int src_row = iy * R;
            for (int ix = 1; ix < half; ++ix) {
                c_re[dst_row + ix] = in_re[src_row + ix];
                c_im[dst_row + ix] = in_im[src_row + ix];
            }
        }
        // Packed column 0 (vDSP real-FFT layout)
        c_re[0] = in_re[0];
        c_re[1 * half] = in_re[half * R];
        c_im[0] = in_re[half];
        c_im[1 * half] = in_re[half * R + half];
        for (int ky = 1; ky < half; ++ky) {
            c_re[(2 * ky) * half]     = in_re[ky * R];
            c_re[(2 * ky + 1) * half] = in_im[ky * R];
            c_im[(2 * ky) * half]     = in_re[ky * R + half];
            c_im[(2 * ky + 1) * half] = in_im[ky * R + half];
        }

        DSPDoubleSplitComplex sc{c_re.data(), c_im.data()};
        DSPDoubleSplitComplex tmp{tmp_re.data(), tmp_im.data()};
        vDSP_fft2d_zriptD(fft_setup, &sc, 1, 0, &tmp, log2M, log2M, kFFTDirection_Inverse);

        // vDSP Forward(g) = 2 * DFT(g), and Inverse(Forward(g)) = 2 * N2 * g
        // => Inverse(DFT(g)) = N2 * g = sum_k DFT(g)_k e^{+i k.x}!
        // So Inverse(in) is ALREADY sum_k in_k e^{+i k.x} with factor 1.0!!
        for (int i = 0; i < M * half; ++i) {
            out[2 * i]     = c_re[i];
            out[2 * i + 1] = c_im[i];
        }
    }

    void build_velocity(const double* ab, double* ug, double* vg) {
        std::fill(s1_re.begin(), s1_re.end(), 0.0);
        std::fill(s1_im.begin(), s1_im.end(), 0.0);
        std::fill(s2_re.begin(), s2_re.end(), 0.0);
        std::fill(s2_im.begin(), s2_im.end(), 0.0);
        // psi_hat(p,q) = (A - iB)/2, psi_hat(0,-q) = (A + iB)/2
        // u_hat = i * q * psi_hat = (q*B/2) + i*(q*A/2)
        // v_hat = -i * p * psi_hat = (-p*B/2) + i*(-p*A/2)
        for (int j = 0; j < N_MODES; ++j) {
            int p = modes[j].p;
            int q = modes[j].q;
            double A = ab[2 * j];
            double B = ab[2 * j + 1];
            int iy = q & (M - 1);
            int idx = iy * R + p;
            s1_re[idx] +=  0.5 * q * B;
            s1_im[idx] +=  0.5 * q * A;
            s2_re[idx] += -0.5 * p * B;
            s2_im[idx] += -0.5 * p * A;
            if (p == 0) {
                int niy = (-q) & (M - 1);
                int nidx = niy * R;
                s1_re[nidx] +=  0.5 * q * B;
                s1_im[nidx] += -0.5 * q * A;
                // p == 0 => v_hat = 0
            }
        }
        irfft2_inv(s1_re.data(), s1_im.data(), ug);
        irfft2_inv(s2_re.data(), s2_im.data(), vg);
    }

    // Apply out = scale_h * (-u . grad(in) + kappa * lap(in))
    void apply_L_scaled(const double* in_re, const double* in_im,
                        const double* ug, const double* vg,
                        double* out_re, double* out_im,
                        double scale_h,
                        double* fx_save, double* fy_save) {
        // s1 = i * kx * in, s2 = i * ky * in
        for (int i = 0; i < NS; ++i) {
            double r = in_re[i], im = in_im[i];
            double kx = kx_s[i], ky = ky_s[i];
            s1_re[i] = -kx * im;
            s1_im[i] =  kx * r;
            s2_re[i] = -ky * im;
            s2_im[i] =  ky * r;
        }
        double* fx_ptr = fx_save ? fx_save : g_fx.data();
        double* fy_ptr = fy_save ? fy_save : g_fy.data();
        irfft2_inv(s1_re.data(), s1_im.data(), fx_ptr);
        irfft2_inv(s2_re.data(), s2_im.data(), fy_ptr);

        for (int i = 0; i < N2; ++i) {
            g_adv[i] = ug[i] * fx_ptr[i] + vg[i] * fy_ptr[i];
        }
        rfft2_fwd(g_adv.data(), out_re, out_im, -scale_h / double(N2));

        const double c_dif = -scale_h * KAPPA;
        for (int i = 0; i < NS; ++i) {
            double dk = c_dif * k2_s[i];
            out_re[i] += dk * in_re[i];
            out_im[i] += dk * in_im[i];
        }
    }

    // Exact algebraic adjoint with respect to weighted rfft2 inner product:
    //   <a, b> = sum_{i=0..NS-1} w_s[i] * (a_re[i]*b_re[i] + a_im[i]*b_im[i])
    // Note: for any real grid field f, <a, to_spec(f)> = (1/N2) * sum_x irfft2(a)[x] * f[x],
    // AND for any real grid field h, sum_x h[x] * irfft2(b)[x] = <rfft2_raw(h), b>!!
    // Let's double check! Because w_s[i] accounts for conjugate pairs on interior kx,
    //   sum_x h[x] * (sum_k b_k e^{+i k.x}) = sum_k conj(DFT(h)_k) b_k = <DFT(h), b>!!
    void apply_LT_scaled(const double* bo_re, const double* bo_im,
                         const double* ug, const double* vg,
                         const double* fx_saved, const double* fy_saved,
                         double* bi_re, double* bi_im,
                         double scale_h) {
        irfft2_inv(bo_re, bo_im, g_badv.data());
        const double c_adv = -scale_h / double(N2);
        for (int i = 0; i < N2; ++i) {
            double badv = c_adv * g_badv[i];
            g_gu[i] += badv * fx_saved[i];
            g_gv[i] += badv * fy_saved[i];
            g_fx[i] = badv * ug[i];
            g_fy[i] = badv * vg[i];
        }
        rfft2_fwd(g_fx.data(), s1_re.data(), s1_im.data(), 1.0);
        rfft2_fwd(g_fy.data(), s2_re.data(), s2_im.data(), 1.0);

        const double c_dif = -scale_h * KAPPA;
        for (int i = 0; i < NS; ++i) {
            // Adjoint of (i*kx) is (-i*kx): (-i*kx)*(r + i*im) = (kx*im) + i*(-kx*r)
            double kx = kx_s[i], ky = ky_s[i];
            double dk = c_dif * k2_s[i];
            bi_re[i] = ( kx * s1_im[i] + ky * s2_im[i]) + dk * bo_re[i];
            bi_im[i] = (-kx * s1_re[i] - ky * s2_re[i]) + dk * bo_im[i];
        }
    }

    double forward_and_grad(const double* ab_all, double* grad_ab, bool need_grad) {
        const double h = (T_FINAL / double(N_SLABS)) / double(substeps);

        std::fill(cur_re.begin(), cur_re.end(), 0.0);
        std::fill(cur_im.begin(), cur_im.end(), 0.0);
        // theta(0) = sin(x) -> hat(ky=0, kx=1) = -0.5i
        cur_im[1] = -0.5;

        for (int s = 0; s < N_SLABS; ++s) {
            if (need_grad && !cache_all_slabs) {
                std::memcpy(slab_th_re.data() + size_t(s) * NS, cur_re.data(), NS * sizeof(double));
                std::memcpy(slab_th_im.data() + size_t(s) * NS, cur_im.data(), NS * sizeof(double));
            }
            double* ug = ug_all.data() + size_t(s) * N2;
            double* vg = vg_all.data() + size_t(s) * N2;
            build_velocity(ab_all + s * 2 * N_MODES, ug, vg);

            for (int step = 0; step < substeps; ++step) {
                std::memcpy(w_re.data(), cur_re.data(), NS * sizeof(double));
                std::memcpy(w_im.data(), cur_im.data(), NS * sizeof(double));
                std::memcpy(acc_re.data(), cur_re.data(), NS * sizeof(double));
                std::memcpy(acc_im.data(), cur_im.data(), NS * sizeof(double));
                for (int j = 1; j <= p_order; ++j) {
                    double* fxs = nullptr;
                    double* fys = nullptr;
                    if (need_grad && cache_all_slabs) {
                        size_t slot = ((size_t(s) * substeps + step) * p_order + (j - 1)) * N2;
                        fxs = save_fx.data() + slot;
                        fys = save_fy.data() + slot;
                    }
                    apply_L_scaled(w_re.data(), w_im.data(), ug, vg,
                                   nxt_re.data(), nxt_im.data(), h / double(j), fxs, fys);
                    w_re.swap(nxt_re);
                    w_im.swap(nxt_im);
                    for (int i = 0; i < NS; ++i) {
                        acc_re[i] += w_re[i];
                        acc_im[i] += w_im[i];
                    }
                }
                for (int i = 0; i < NS; ++i) {
                    if (keep_s[i]) {
                        cur_re[i] = acc_re[i];
                        cur_im[i] = acc_im[i];
                    } else {
                        cur_re[i] = 0.0;
                        cur_im[i] = 0.0;
                    }
                }
            }
        }

        // M = sqrt(2 * sum w_s * k2inv_s * |th|^2)
        double hm1_sq = 0.0;
        for (int i = 0; i < NS; ++i) {
            hm1_sq += w_s[i] * k2inv_s[i] * (cur_re[i] * cur_re[i] + cur_im[i] * cur_im[i]);
        }
        double M_val = std::sqrt(2.0 * hm1_sq);
        if (!need_grad) return M_val;

        // Under weighted inner product <lam, dth> = sum w_s * Re(conj(lam)*dth):
        // dM = (2 / M_val) * sum w_s * k2inv_s * Re(conj(th)*dth) => lam = (2 / M_val) * k2inv_s * th
        const double invM = (M_val > 0.0) ? (2.0 / M_val) : 0.0;
        for (int i = 0; i < NS; ++i) {
            double c = invM * k2inv_s[i];
            lam_re[i] = c * cur_re[i];
            lam_im[i] = c * cur_im[i];
        }

        for (int s = N_SLABS - 1; s >= 0; --s) {
            const double* ug = ug_all.data() + size_t(s) * N2;
            const double* vg = vg_all.data() + size_t(s) * N2;

            if (!cache_all_slabs) {
                std::memcpy(cur_re.data(), slab_th_re.data() + size_t(s) * NS, NS * sizeof(double));
                std::memcpy(cur_im.data(), slab_th_im.data() + size_t(s) * NS, NS * sizeof(double));
                for (int step = 0; step < substeps; ++step) {
                    std::memcpy(w_re.data(), cur_re.data(), NS * sizeof(double));
                    std::memcpy(w_im.data(), cur_im.data(), NS * sizeof(double));
                    std::memcpy(acc_re.data(), cur_re.data(), NS * sizeof(double));
                    std::memcpy(acc_im.data(), cur_im.data(), NS * sizeof(double));
                    for (int j = 1; j <= p_order; ++j) {
                        size_t slot = (size_t(step) * p_order + (j - 1)) * N2;
                        apply_L_scaled(w_re.data(), w_im.data(), ug, vg,
                                       nxt_re.data(), nxt_im.data(), h / double(j),
                                       save_fx.data() + slot, save_fy.data() + slot);
                        w_re.swap(nxt_re);
                        w_im.swap(nxt_im);
                        for (int i = 0; i < NS; ++i) {
                            acc_re[i] += w_re[i];
                            acc_im[i] += w_im[i];
                        }
                    }
                    for (int i = 0; i < NS; ++i) {
                        if (keep_s[i]) {
                            cur_re[i] = acc_re[i];
                            cur_im[i] = acc_im[i];
                        } else {
                            cur_re[i] = 0.0;
                            cur_im[i] = 0.0;
                        }
                    }
                }
            }

            std::fill(g_gu.begin(), g_gu.end(), 0.0);
            std::fill(g_gv.begin(), g_gv.end(), 0.0);

            for (int step = substeps - 1; step >= 0; --step) {
                for (int i = 0; i < NS; ++i) {
                    if (!keep_s[i]) {
                        lam_re[i] = 0.0;
                        lam_im[i] = 0.0;
                    }
                }
                std::memcpy(bar_re.data(), lam_re.data(), NS * sizeof(double));
                std::memcpy(bar_im.data(), lam_im.data(), NS * sizeof(double));
                for (int j = p_order; j >= 1; --j) {
                    size_t slot = cache_all_slabs
                        ? (((size_t(s) * substeps + step) * p_order + (j - 1)) * N2)
                        : ((size_t(step) * p_order + (j - 1)) * N2);
                    apply_LT_scaled(bar_re.data(), bar_im.data(), ug, vg,
                                    save_fx.data() + slot, save_fy.data() + slot,
                                    nxt_re.data(), nxt_im.data(), h / double(j));
                    for (int i = 0; i < NS; ++i) {
                        bar_re[i] = lam_re[i] + nxt_re[i];
                        bar_im[i] = lam_im[i] + nxt_im[i];
                    }
                }
                lam_re.swap(bar_re);
                lam_im.swap(bar_im);
            }

            rfft2_fwd(g_gu.data(), s1_re.data(), s1_im.data(), 1.0);
            rfft2_fwd(g_gv.data(), s2_re.data(), s2_im.data(), 1.0);

            double* g_s = grad_ab + s * 2 * N_MODES;
            for (int j = 0; j < N_MODES; ++j) {
                int p = modes[j].p;
                int q = modes[j].q;
                int idx = (q & (M - 1)) * R + p;
                g_s[2 * j]     = -(double(p) * s2_im[idx] - double(q) * s1_im[idx]);
                g_s[2 * j + 1] =  (double(q) * s1_re[idx] - double(p) * s2_re[idx]);
            }
        }
        return M_val;
    }
};

} // namespace

extern "C" {

void* mix_create(int log2M, int Nc, int substeps, int p_order) {
    return new MixEngine(log2M, Nc, substeps, p_order);
}

void mix_destroy(void* ptr) {
    delete static_cast<MixEngine*>(ptr);
}

double mix_eval(void* ptr, const double* ab_all) {
    return static_cast<MixEngine*>(ptr)->forward_and_grad(ab_all, nullptr, false);
}

double mix_eval_grad(void* ptr, const double* ab_all, double* grad_ab) {
    return static_cast<MixEngine*>(ptr)->forward_and_grad(ab_all, grad_ab, true);
}

} // extern "C"
