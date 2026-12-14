# Redacted Research Trajectory — PC-90014 (`MIX-T2-K4`)

All timestamps are in UTC. Machine-specific paths, hostnames, IP addresses, and personal identifiers have been redacted.

## Session Timeline

- **`2026-12-14T05:15:00Z` — Benchmark intake & upstream baseline verification.**
  Cloned Walter Lehn's pinned checker (`xallace/physics-commons-p5@499cfb5c`), Denis Titov's accepted `#347` verifier (`DTitovAI/physics-commons-research@1122a566`), and Jacob Damböck's accepted `#393` record (`misterjac/physics-commons-pc90014@4ff473aa`, `M_pinned = 0.00663013`, criterion (a) cutoff `0.00662349`). Verified live GitHub issues showing `#393` as the standing accepted record.

- **`2026-12-14T05:35:00Z` — Custom C++17 FFT + exact discrete adjoint Riemannian L-BFGS engine.**
  Implemented `mix_engine.cpp` (self-contained radix-2/mixed-radix 2D FFT, RK4 integrating-factor forward advection–diffusion, and exact reverse-mode discrete adjoint gradient) and `opt_mix.py` (exact Riemannian tangent-space projection and retraction onto the product of 100 unit-enstrophy ellipsoids, plus dihedral reflection/shift/swap splicing initializers). Compiled and verified gradient finite-difference agreement on a dedicated ARM64 compute workstation.

- **`2026-12-14T06:00:00Z` — Wave 1 topological exploration (single dihedral splices on `#393`).**
  Launched multi-branch dihedral reflection continuation runs from `#393` (`0.00663013`), testing `ref_x`, `ref_y`, and `rot90` splices across slab centers $s_0 \in \{30, 50, 70\}$. Discovered that an $x$-reflection splice at midpoint slab $50$ (`b3_refx50`, initial jump `M = 0.132623`) escaped the `#393` basin cleanly, descending through `2,500` Riemannian L-BFGS iterations (`4,071 s`) to **`M = 0.0052857911`** (`−20.28%` below `#393`), vastly outperforming `ref_y` splices alone (`~0.00591`).

- **`2026-12-14T07:02:00Z` — Wave 3 two-stage orthogonal reflection continuation (`ref_x @ 50` $\to$ `ref_y @ 30`).**
  Hypothesized that composing an orthogonal $y$-reflection splice onto the converged `b3_refx50` basin could trigger a second barrier crossing into an even finer multi-scale folding hierarchy. Launched two Stage-2 branches on `b3_refx50_best.json`:
  - `w3_b3_refy30` ($y$-reflection splice at slab $30$): jumped to `0.120103`, crossed below `#393` by iteration 275, below Stage 1 by iteration 650, and converged across `1,800` iterations (`2,262 s`, `|g| = 0.00026`) to **`M = 0.0051233906`** (`−22.73%` below `#393`).
  - `w3_b3_refy70` ($y$-reflection splice at slab $70$): settled in a shallower local minimum (`0.007426`), confirming that early-mid-time orthogonal folding ($s_0 = 30$) is decisive.

- **`2026-12-14T07:37:00Z` — Exact $Q = 2^{38}$ dyadic exporter (`export_dyadic.py`).**
  Wrote `export_dyadic.py` enforcing exact fixed-point decimal serialization of $2^{-38}\mathbb{Z}$ entries (avoiding JSON scientific notation so `json.loads(raw) == json.loads(raw, parse_float=Fraction)` holds identically), zero lower-half modes, strict top-level key set `{"slabs"}`, and exact integer enstrophy $E_s \le 2 \cdot 2^{76}$ on every slab (`max E / (2 Q^2) = 0.999999999944917`).

- **`2026-12-14T08:54:00Z` — Unmodified pinned dual certification (`check.py` + 128-bit integer `certify.py`).**
  Exported `w3_b3_refy30_best.json` via `export_dyadic.py` (`submission/protocol.json`, SHA-256 `aa0d5d23d0b803b8cdad3b4be58918a557b89fdd1de4e03664da2660410571b0`). Verified with unmodified pinned Walter Lehn `check.py` (`M_pinned = 0.00512338`, `M_cert = 0.005123372574692163`, `slabs_rescaled = 0`, `valid = true`, `new_record = true`), confirmed $M = 128$ vs $M = 256$ objective agreement to `2e-8`, reproduced `#393` reference (`M_pinned = 0.00663013`), executed official checker self-tests (`24/24` basic, `25/25` full reproducing `0.007629108369`), and ran unmodified Denis Titov 128-bit integer verifier `certify.py ./residual 192` certifying continuum PDE bound **`M ≤ 0.005123373250`** (defect numerator `34,712,289 / 2^53 = 3.85e-9`).

- **`2026-12-14T09:12:00Z` — Standalone audit, targeted negative controls, figures, and publication packaging.**
  Ran `verify_all.py` (passing all exact audits and `5/5` targeted adversarial negative controls — after hardening negative controls 1 and 3 to serialize exact dyadic rationals so each triggers its exact intended invariant), generated and visually inspected all 3 figures and all pages of `paper.pdf`, validated `report.html` JS via `node --check`, audited zero PII, and sealed `SHA256SUMS`.
