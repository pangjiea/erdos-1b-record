# Erdős Problem #36 (`C_1b`) — Exact Certified Step-Function Upper Bound (`0.380855628332897922`)

Zero-float certified step-function upper bound for the **Erdős Minimum Overlap Constant** $C_{1b}$ ([Erdős Problems #36](https://www.erdosproblems.com/36); [Terence Tao's Optimization Problems Table `1b`](https://teorth.github.io/optimizationproblems/constants/1b.html)).

## Latest Certified Result (`N = 9,633,792`, `D = 10^18`)

- **Exact rational upper bound:**
  $$C_{1b} \le \frac{1834541952694222666433009588651410848486439}{4816896000000000000000000000000000000000000}$$
- **30-decimal exact floor:** `0.380855628332897921489899219051`
- **18-decimal strict upward ceiling:** **`0.380855628332897922`**
- **16-decimal strict upward ceiling:** **`0.3808556283328980`**
- **Grid & exact mass:** $N = 9{,}633{,}792 = 147 \times 2^{16}$ equal cells on $[-1, 1]$, common denominator $D = 10^{18}$, integer heights $0 \le q_i \le D$, exact total mass $\sum_{i=0}^{N-1} q_i = 4{,}816{,}896 \times 10^{18}$ ($\int_{-1}^1 h(t)\,dt = 1$ identically).
- **Maximizing integer lag:** $k^* = +2{,}490{,}184$ (convention $T(k) = \sum_i q_i (D - q_{i - k})$), exact integer overlap:
  $$T_{\max} = 1834541952694222666433009588651410848486439$$
- **Certificate file:** `heights_9633792_D1e18_u64.bin.gz` (40,943,521 bytes, gzipped little-endian `uint64[9633792]`)
  - Compressed SHA-256: `49536574597d971e0e06772b41d1c75eda741d9f0d435c19e5371237c12a7beb`
  - Uncompressed SHA-256: `e84a7d8308f04c1d09d049f3c6a8f148d7dabd9af1f173112c569a2c19af77c8`

## Comparison Against Prior Records

| Witness | $N$ | $D$ | 18-dec Ceiling | Gain of This Witness |
| --- | ---: | ---: | --- | ---: |
| `[Sam2026h]` (3 Dec 2026, merged) | 1,204,224 | $10^{18}$ | `0.3808556290331312` | `-7.00033e-10` |
| `[Feng2026b]` (5 Dec 2026, merged) | 2,408,448 | $10^{18}$ | `0.380855629031502489` | `-6.98605e-10` |
| `[Sam2026i/j]` (7 Dec 2026, PR #598) | 4,816,896 | $10^{18}$ | `0.380855628332932095` | `-3.41734e-14` |
| Earlier `[Pang2026]` v1 (7 Dec 2026, archived here) | 4,816,896 | $10^{18}$ | `0.380855628332931628` | `-3.37065e-14` |
| `[Sam2026j]` (8 Dec 2026, PR #625) | 9,633,792 | $2^{50}$ | `0.380855628332898537` | `-6.14828e-16` |
| **This witness (`[Pang2026]`)** | **9,633,792** | **$10^{18}$** | **`0.380855628332897922`** | **—** |

Notice that this strictly improves on PR #625 (`[Sam2026j]`) **on the exact same grid resolution ($N = 9{,}633{,}792$)** by `-6.14828e-16` (upgrading denominator precision from $D = 2^{50} \approx 1.126 \times 10^{15}$ to $D = 10^{18}$ and polishing directly in 80-bit `long double`), and improves on the merged `[Feng2026b]` bound by `-6.98605e-10`.

## Method & Key Algorithmic Diagnosis

Starting from J. P. Samar's public Apache-2.0 $N = 9{,}633{,}792$, $D = 2^{50}$ witness (`jsamar/erdos36-upper-bound-lean4`, commit `aed3a50787937b0f6822c9d0280a14ed90318d84`, PR #625), we unpacked the exact 126-bit Kronecker-packed Lean shards into exact integers, converted with exact mass preservation to $D = 10^{18}$, and diagnosed a pronounced modulo-8 lag parity gap: all 16,590 peaks within $10^{-15}$ of the maximum lay in $k \equiv 0 \pmod 8$, while $k \equiv 4 \pmod 8$ sat $4.44 \times 10^{-16}$ lower, $k \equiv 2, 6 \pmod 8$ sat $7.2 \times 10^{-16}$ to $9.4 \times 10^{-16}$ lower, and odd lags $k \equiv 1, 3, 5, 7 \pmod 8$ sat $1.1 \times 10^{-15}$ to $1.9 \times 10^{-15}$ lower.

We refined the certificate directly at full resolution ($N = 9{,}633{,}792$) using [solver_lbfgs.cpp](solver_lbfgs.cpp):

1. **Packed Real-to-Complex OpenMP Radix-2 FFT** ($L = 2^{25} = 33{,}554{,}432$) compiled in **80-bit hardware extended precision (`long double`, 19.2 decimal digits)**, precomputing $\mathcal{F}(\mathbf{1}_{[0,N)})$ and caching spectra (4 FFTs/iteration).
2. **Two-round cold-start $C^\infty$ LogSumExp annealing** (Round 1: $\tau = 1.5 \times 10^{-16} \to 10^{-18}$; Round 2: $\tau = 2.5 \times 10^{-16} \to 1.31 \times 10^{-18}$). Starting colder than the mod-8 parity gap focuses gradient weight directly on the active $k \equiv 0 \pmod 8$ peaks and smoothly levels them down into the sub-peaks.
3. **Bertsekas free-subspace Projected Two-Loop L-BFGS** ($m = 16$) with curvature pairs $(s_j, y_j)$ masked consistently onto the non-binding interior subspace, achieving pure unit quasi-Newton steps (`step = 1.0`) across all 9.63 million variables.
4. **Kahan-compensated OpenMP capped-simplex projection** (`74` bisection iterations) and exact largest-remainder integer rounding to $D = 10^{18}$ with zero mass drift.

## Independent Zero-Float Verification

Requires only `gcc` (C99) and Python 3 standard library — **zero floating-point arithmetic** in the verification core:

```bash
# 1. Verify file checksums
sha256sum -c SHA256SUMS

# 2. Decompress the little-endian uint64 array
gzip -dk heights_9633792_D1e18_u64.bin.gz

# 3. Compile & run clean-room C99 3-prime 62-bit NTT + 192-bit Garner CRT verifier (~15s on 24 threads)
gcc -O3 -march=native -fopenmp -Wall -Wextra verify_exact_ntt.c -o verify_exact_ntt
./verify_exact_ntt heights_9633792_D1e18_u64.bin 9633792 1000000000000000000 --negative-controls

# 4. Run independent pure-Python 3 big-int direct O(N) re-sum + neighbor check (~5.5s)
python3 -O -I verify_exact_py.py heights_9633792_D1e18_u64.bin.gz \
  --D 1000000000000000000 \
  --k-max 2490184 \
  --t-max 1834541952694222666433009588651410848486439
```

All three independent zero-float verifiers — `verify_exact_ntt.c`, upstream `verify_4p8m.c` (J. P. Samar), and `verify_exact_py.py` — agree bit-for-bit on `K_MAX = 2490184` and `T_MAX = 1834541952694222666433009588651410848486439`, and `3/3` planted tamper controls are rejected.

## Archived Earlier Witness (`N = 4,816,896`, `D = 10^18`)

- `heights_4816896_D1e18_u64.bin.gz` (21,658,433 bytes, SHA-256 `51a20d6936c29fe4e7dfcf3eefcb71b09aa0abcebbd44934582129f1a13db8a8`): exact bound `183454195269438502715278726175607324638017 / 481689600000000000000000000000000000000000 <= 0.380855628332931628` (`k_max = 1083676`, commit `951e7bb`), superseded by the `N = 9,633,792` certificate above.

## Attribution & AI Disclosure

Built upon J. P. Samar's public Apache-2.0 $N = 9{,}633{,}792$ witness (`[Sam2026j]`, `jsamar/erdos36-upper-bound-lean4` @ `aed3a50`, PR #625 on `teorth/optimizationproblems`), in the lineage of `[Kir2026]`, `[Son2026c]`, `[Malko2026]`, `[Sam2026h]`, `[Feng2026b]`, and `[Sam2026i/j]`. The C++17 solver and verification scripts were developed with AI coding assistance (Google DeepMind Antigravity); all numerical runs and independent zero-float verifications were executed and reviewed under `@pangjiea`'s responsibility.
