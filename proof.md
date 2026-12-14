# Two-Stage Orthogonal Reflection Continuation Achieves `M_pinned = 0.00512338` (−22.73% vs Prior Record) and Certified Continuum Bound `M ≤ 0.005123373250` on MIX-T2-K4 (PC-90014)

**Author:** 李文韬 (Independent researcher)  
**Problem:** OpenRSI Physics Commons `PC-90014` (`#307`) — *Optimal stirring of a passive scalar on the 2D torus by a band-limited flow with an enstrophy budget (`MIX-T2-K4`)*

---

## 1. Benchmark Definition and Main Result

On the periodic square $\mathbb{T}^2 = [0, 2\pi)^2$, a mean-zero passive scalar $\theta(x, y, t)$ initialized at $\theta_0(x, y) = \sin(x)$ evolves over $t \in [0, T]$ ($T = 10$, diffusivity $\kappa = 10^{-3}$) under the advection–diffusion equation
$$\partial_t \theta + u \cdot \nabla \theta = \kappa \Delta \theta, \qquad u = (\partial_y \psi, -\partial_x \psi),$$
driven by a piecewise-constant stream function $\psi(x, y, t)$ across $100$ uniform time slabs of width $\Delta t = 0.1$, band-limited to wavevectors $(p, q) \in \{-4, \dots, 4\}^2 \setminus \{(0, 0)\}$ (40 independent conjugate-pair modes, $8{,}000$ scalar control parameters total), subject to the exact slab-wise enstrophy constraint
$$\frac{1}{(2\pi)^2}\int_{\mathbb{T}^2} |\nabla u(x, y, t)|^2 \, dx\, dy = \frac{1}{2}\sum_{(p, q) \in \Lambda^+} (p^2 + q^2)^2 \big(a_{p,q}^2 + b_{p,q}^2\big) \le 1,$$
where $\Lambda^+ = \{(p, q) \in \{-4, \dots, 4\}^2 : p > 0 \text{ or } (p = 0, q > 0)\}$ has $|\Lambda^+| = 40$. The performance objective is the normalized terminal homogeneous $H^{-1}$ mix-norm
$$M := \frac{\|\theta(\cdot, T)\|_{\dot{H}^{-1}}}{\|\theta_0\|_{\dot{H}^{-1}}}.$$

Our frozen $Q = 2^{38}$ dyadic protocol (`submission/protocol.json`, SHA-256 `aa0d5d23d0b803b8cdad3b4be58918a557b89fdd1de4e03664da2660410571b0`) achieves:

| Submission | Method | Pinned `check.py` `M_pinned` | Exact 128-bit Continuum Bound (`K=192`) | Improvement vs Prior |
|---|---|---:|---:|---:|
| `#307` (Walter Lehn, proposer) | Baseline protocol | `0.00762911` | — | baseline |
| `#347` (Denis Titov, accepted) | Adjoint L-BFGS + dyadic certification | `0.00703489` | `0.007034886357` | `−7.79%` vs `#307` |
| `#393` (Jacob Damböck, accepted) | Single $y$-reflection splice @ slab 75 | `0.00663013` | `0.006630126643` | `−5.75%` vs `#347` |
| **This work** | **Two-stage orthogonal reflection (`ref_x @ 50` $\to$ `ref_y @ 30`) + Riemannian L-BFGS** | **`0.00512338`** | **`0.005123373250`** | **`−22.73%` vs `#393`** (`−32.84%` vs `#307`) |

- **Criterion (a) margin:** Against `#393`'s accepted `0.00663013`, criterion (a) requires $M_{\text{pinned}} \le \lfloor 0.999 \times 0.00663013 \times 10^8 \rfloor / 10^8 = 0.00662349$. Our protocol beats this cutoff by **`227×` the required $0.1\%$ margin** (and simultaneously cuts the terminal $L^2$ ratio from `0.166655` to `0.146013`, a `−12.39%` reduction).
- **Zero repairs:** Every one of the $100$ slabs satisfies the exact integer enstrophy bound $E_s \le 2 Q^2$ (`max E / (2 Q^2) = 0.999999999944917`, `slabs_rescaled = 0`, `slabs_refined = 0`, `diverged = false`).

---

## 2. Two-Stage Orthogonal Multi-Reflection Topological Continuation

Direct gradient descent on the 8,000-dimensional product of 100 ellipsoids $\prod_{s=0}^{99} S^{79}$ becomes trapped in deep topological basins characterized by the sequence of saddle-folding directions of the scalar filaments. Prior submission `#393` discovered that splicing a single $y$-reflection $-\psi(x, -y)$ into the tail of `#347` around slab $75$ allowed the optimizer to jump into a strictly better basin (`0.007035 -> 0.006630`).

We investigated the full dihedral symmetry group of the torus stream-function space $\mathcal{D}_4$ acting as exact enstrophy-preserving involutions on $\Lambda^+$:
1. **$x$-reflection ($R_x$):** $\tilde{\psi}(x, y) = -\psi(-x, y)$, which reverses the sign of the horizontal shear while preserving the initial condition parity up to sign ($\sin(-x) = -\sin(x)$) and leaves every shell norm $(p^2 + q^2)^2$ invariant.
2. **$y$-reflection ($R_y$):** $\tilde{\psi}(x, y) = -\psi(x, -y)$, an orthogonal reflection reversing vertical folding parity.

Splicing a smooth logistic transition $w(s; s_0) = \big(1 + \exp(-(s - s_0)/2)\big)^{-1}$ between a converged protocol $\psi$ and its reflected image $R(\psi)$ temporarily breaks filament alignment (raising $M$ from `~0.0066` to `~0.12–0.13`) and lifts the trajectory over the topological energy barrier between distinct mixing basins. Crucially, we discovered that **composing two orthogonal reflection splices sequentially** unlocks a far deeper mixing basin inaccessible from any single reflection:

1. **Stage 1 (`b3_refx50`, $x$-reflection splice at slab $50$ on `#393`):** Starting from `#393` (`0.00663013`), splicing $R_x$ at midpoint slab $s_0 = 50$ raised initial $M$ to `0.132623`. Optimizing all $8{,}000$ control variables on the exact product-of-spheres manifold via Riemannian L-BFGS (`2,500` iterations in our custom C++17 pseudo-spectral FFT + exact discrete adjoint engine `mix_engine.cpp` / `opt_mix.py`) descended cleanly past `#307`, `#347`, and `#393` to **`M = 0.0052857911`** (`−20.28%` below `#393`).
2. **Stage 2 (`w3_b3_refy30`, orthogonal $y$-reflection splice at slab $30$ on Stage 1):** Taking the converged Stage-1 basin (`0.00528579`) and splicing the orthogonal $y$-reflection $R_y$ earlier at slab $s_0 = 30$ (initial jump `M = 0.120103`), followed by `1,800` Riemannian L-BFGS iterations (`|g| = 0.00026`), descended further into a deeper folding hierarchy reaching **`M = 0.0051233906`** at $M_{\text{grid}} = 128$ (`M_pinned = 0.00512338` at unmodified `fft_size = 480`). By contrast, splicing $R_y$ later at slab $70$ (`w3_b3_refy70`) landed in a shallower basin (`0.007426`), confirming that early-mid-time orthogonal re-folding ($s_0 \approx 30$ after $s_0 \approx 50$) drives the multi-scale cascade.

Physically, the pinned $H^{-1}(t)$ trajectory reveals why the two-stage protocol dominates: it accepts a minor $0.9\%$ delay over $t \in [0, 4]$ to align stretching manifolds, overtakes `#393` by $t = 5$ (`0.1764` vs `0.1789`), and achieves a **`3.10×` decay factor during the final unit $t \in [9, 10]$** (versus `2.64×` for `#393`), driving both $H^{-1}$ (`0.005123` vs `0.006630`) and $L^2$ (`0.1460` vs `0.1667`) strictly lower.

---

## 3. Exact $Q = 2^{38}$ Dyadic Export and Dual Independent Certification

To make the protocol simultaneously verifiable by **both** Walter Lehn's pinned floating-point checker (`xallace/physics-commons-p5@499cfb5c`) and Denis Titov's exact 128-bit integer continuum PDE certifier (`DTitovAI/physics-commons-research@1122a566`), `export_dyadic.py` rounds every control coefficient to an exact dyadic rational $a_{p,q}, b_{p,q} \in 2^{-38}\mathbb{Z}$ serialized in plain fixed-point decimal notation (guaranteeing `json.loads(raw) == json.loads(raw, parse_float=Fraction)`), zeros all lower-half entries, and enforces the exact integer inequality
$$\sum_{(p,q) \in \Lambda^+} (p^2 + q^2)^2 \big((2^{38} a_{p,q})^2 + (2^{38} b_{p,q})^2\big) \;\le\; 2 \cdot (2^{38})^2 = 151{,}115{,}727{,}451{,}828{,}646{,}838{,}272.$$

Both independent verifiers were executed **unmodified** at their pinned upstream commits:
1. **Unmodified Walter Lehn checker (`check.py`, `499cfb5c`):**
   - `valid: true`, `diverged: false`, `slabs_rescaled: 0`, `slabs_refined: 0`, `fft_size: 480`, `taylor_steps: 800`, `new_record: true`.
   - `M_estimate = 0.0051233693952184986`, `M_cert = 0.005123372574692163`, **`M_pinned = 0.00512338`**.
   - Official self-tests passed `24/24` basic and `25/25` full (reproducing proposer record `0.007629108369`).
   - Accepted `#393` reference reproduced identically (`M_pinned = 0.00663013`, `valid: true`, `slabs_rescaled: 0`).
2. **Unmodified Denis Titov exact 128-bit integer continuum verifier (`certify.py ./residual 192`, `1122a566`):**
   - `submission sha256`: `aa0d5d23d0b803b8cdad3b4be58918a557b89fdd1de4e03664da2660410571b0`.
   - `K = 192`, `steps = 800`, `order = 10`, `defects = 8800`.
   - `integer transcript sha256`: `8ae441595a78d72bc40f92a16d640968de0e511259d63e9b533a81f5f77a6295`.
   - Exact integer numerators: terminal `46147208998382`, defect sum `34712289`, denominator `2^53 = 9007199254740992`.
   - **Rigorous continuum PDE upper bound:** $M_{\text{continuum}} \le \mathbf{0.005123373250}$ (exact rational `20493493 / 4000000000`).
3. **Standalone zero-dependency audit (`verify_all.py`):** Independently checks all 100 slabs' exact integer enstrophy, dyadic JSON round-trip, SHA-256 transcript binding, exact ceiling recomputation, self-test archives, `#393` reference reproduction, and `5/5` targeted adversarial negative controls.

---

## 4. Honest Open Scope

This submission provides a certified feasible upper bound addressing **criterion (a)** (`−22.7258%` below the accepted record `#393`, with an independent 128-bit integer continuum PDE proof `M ≤ 0.005123373250`). The global minimum value, the certified lower bound requested in **criterion (b)**, and the two-sided determination in **criterion (c)** remain open.
