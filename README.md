# PC-90014 (`MIX-T2-K4`) — Certified Stirring Protocol Attaining `M_pinned = 0.00512338` (−22.73% vs `#393`) and Continuum Bound `M ≤ 0.005123373250`

**Author:** 李文韬 (Independent researcher)  
**Problem:** OpenRSI Physics Commons `PC-90014` (`#307`)  
**Licenses:** Code under Apache-2.0; protocol, paper, figures, and verification artifacts under CC BY 4.0 (see `LICENSE`).

---

## Summary of Certified Record

On the `MIX-T2-K4` optimal passive-scalar stirring benchmark ($\mathbb{T}^2 = [0, 2\pi)^2$, $\theta_0 = \sin x$, $T = 10$, $\kappa = 10^{-3}$, 100 slabs, $|p|, |q| \le 4$, unit slab-wise enstrophy budget), our frozen exact $Q = 2^{38}$ dyadic protocol [`submission/protocol.json`](submission/protocol.json) (SHA-256 `aa0d5d23d0b803b8cdad3b4be58918a557b89fdd1de4e03664da2660410571b0`) achieves:

- **Unmodified pinned `check.py` score:** **`M_pinned = 0.00512338`** (`M_cert = 0.005123372574692163`, `M_estimate = 0.0051233693952184986`, `L2_ratio_estimate = 0.146013`, `valid = true`, `slabs_rescaled = 0`, `slabs_refined = 0`, `new_record = true`).
- **Unmodified Denis Titov 128-bit integer continuum PDE bound (`K = 192`):** **`M ≤ 0.005123373250`** (terminal numerator `46147208998382`, defect numerator `34712289`, denominator `9007199254740992`; integer transcript SHA-256 `8ae441595a78d72bc40f92a16d640968de0e511259d63e9b533a81f5f77a6295`).
- **Improvement over prior records:**
  - **`−22.7258%`** below accepted record `#393` (`0.00663013`, criterion (a) cutoff `0.00662349` — beat by `227×` the `0.1%` threshold!).
  - **`−27.1719%`** below accepted record `#347` (`0.00703489`).
  - **`−32.8443%`** below proposer `#307` (`0.00762911`).

Constructed via **two-stage orthogonal reflection topological continuation** on `#393` (`ref_x` splice at slab 50 $\to$ `2,500` Riemannian L-BFGS iterations to `0.00528579`, followed by orthogonal `ref_y` splice at slab 30 $\to$ `1,800` iterations to `0.00512339`, then exact $Q = 2^{38}$ dyadic export). Criterion (a) is satisfied; the lower bound in (b) and two-sided determination in (c) remain open.

---

## Independent Reproduction of Score & 128-Bit Integer Certificate

In a clean checkout (Python 3, NumPy, and a C++17 compiler supporting `__int128`), run the unmodified upstream checkers at their pinned commits:

```bash
git clone https://github.com/xallace/physics-commons-p5.git proposer
git -C proposer checkout --detach 499cfb5c9d8282c2e0ecb1a679bb8f4900e22e66

git clone --filter=blob:none --sparse https://github.com/DTitovAI/physics-commons-research.git titov
git -C titov sparse-checkout set pc-90014
git -C titov checkout --detach 1122a566e4d4693174d47d2dbc25be7119aa4f8c

git clone https://github.com/misterjac/physics-commons-pc90014.git prior393
git -C prior393 checkout --detach 4ff473aa82460cb14c9823b8218b7c759877dfe7

# 1. Official checker self-tests (24 basic, 25 full including proposer record)
python3 -I -B proposer/tests/test_check.py
python3 -I -B proposer/tests/test_check.py --full

# 2. Reproduce accepted #393 baseline and certify our frozen protocol
python3 -I -B proposer/check.py prior393/submission/protocol.json
python3 -I -B proposer/check.py submission/protocol.json

# 3. Independent exact 128-bit integer continuum PDE upper bound (K = 192)
c++ -O3 -std=c++17 titov/pc-90014/residual.cpp -o residual
python3 -I -B titov/pc-90014/certify.py submission/protocol.json ./residual 192

# 4. Standalone zero-dependency audit + 5/5 adversarial negative controls + SHA-256 check
python3 -I -B verify_all.py
shasum -a 256 -c SHA256SUMS
```

---

## Repository Contents

- `submission/protocol.json` — Frozen exact $Q = 2^{38}$ dyadic 100-slab stirring protocol (SHA-256 `aa0d5d23d0b803b8cdad3b4be58918a557b89fdd1de4e03664da2660410571b0`).
- `check_output.txt` — Captured unmodified pinned `check.py` (`499cfb5c`) output (`M_pinned = 0.00512338`, `slabs_rescaled = 0`).
- `integer.txt` — Captured unmodified pinned Titov 128-bit integer verifier (`1122a566`, `K = 192`) output (`M ≤ 0.005123373250`).
- `verify_all.py` — Standalone zero-dependency audit checking exact dyadic JSON, exact integer enstrophy, SHA-256 transcript binding, ceiling recomputation, self-tests, `#393` reference, and `5/5` targeted negative controls.
- `verification.txt` — Captured output of `verify_all.py`.
- `mix_engine.cpp`, `opt_mix.py`, `export_dyadic.py` — Custom C++17 FFT/adjoint solver, Riemannian L-BFGS + reflection-splice driver, and exact $Q = 2^{38}$ dyadic exporter.
- `proof.md` — Technical paper markdown detailing the two-stage orthogonal reflection continuation and dual certification.
- `paper.pdf` — Typeset research report with embedded figures and verification tables.
- `report.html` — Interactive Chinese summary report (single-file H5).
- `figures/` — `fig1_record_and_decay.png`, `fig2_continuation_landscape.png`, `fig3_scalar_comparison.png`.
- `trace/` — `redacted_trace.md` (UTC-timestamped), `accepted-reference.txt`, `checker-selftest.txt`, `checker-fullselftest.txt`.
- `SHA256SUMS`, `LICENSE` — Integrity manifest and dual-license notice.
