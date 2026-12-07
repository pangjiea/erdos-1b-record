# Erdős Problem #36 (`C_1b`) — Exact Certified Step-Function Upper Bound (`0.380855628332931628`)

Zero-float certified step-function upper bound for the **Erdős Minimum Overlap Constant** $C_{1b}$ ([Erdős Problems #36](https://www.erdosproblems.com/36); [Terence Tao's Optimization Problems Table `1b`](https://teorth.github.io/optimizationproblems/constants/1b.html)).

## Certified Result

- **Exact rational upper bound:**
  $$C_{1b} \le \frac{183454195269438502715278726175607324638017}{481689600000000000000000000000000000000000}$$
- **30-decimal exact floor:** `0.380855628332931627992962119538`
- **18-decimal strict upward ceiling:** **`0.380855628332931628`**
- **16-decimal strict upward ceiling:** **`0.3808556283329317`**
- **Grid & exact mass:** $N = 4{,}816{,}896$ equal cells on $[-1, 1]$, common denominator $D = 10^{18}$, integer heights $0 \le q_i \le D$, exact total mass $\sum_{i=0}^{N-1} q_i = 2{,}408{,}448 \times 10^{18}$ ($\int_{-1}^1 h(t)\,dt = 1$ identically).
- **Maximizing integer lag:** $k^* = +1{,}083{,}676$ (convention $T(k) = \sum_i q_i (D - q_{i - k})$), exact integer overlap:
  $$T_{\max} = 917270976347192513576393630878036623190085$$
- **Certificate file:** `heights_4816896_D1e18_u64.bin.gz` (21,658,433 bytes, gzipped little-endian `uint64[4816896]`)
  - Compressed SHA-256: `51a20d6936c29fe4e7dfcf3eefcb71b09aa0abcebbd44934582129f1a13db8a8`
  - Uncompressed SHA-256: `604b2da1f1cfce2b3c837cc356af0b359809b028640f40de9b8d413e84310e53`

## Comparison Against Prior Records

| Witness | $N$ | $D$ | 18-dec Ceiling | Gain of This Witness |
| --- | ---: | ---: | --- | ---: |
| `[Sam2026h]` (3 Dec 2026, merged) | 1,204,224 | $10^{18}$ | `0.3808556290331312` | `-6.99999e-10` |
| `[Feng2026b]` (5 Dec 2026, merged) | 2,408,448 | $10^{18}$ | `0.380855629031502489` | `-6.98571e-10` |
| `[Sam2026i/j]` (7 Dec 2026, PR #598) | 4,816,896 | $10^{18}$ | `0.380855628332932095` | `-4.66872e-16` |
| **This witness** | **4,816,896** | **$10^{18}$** | **`0.380855628332931628`** | **—** |

Notice that this strictly improves on PR #598 (`[Sam2026i/j]`) **on the exact same grid resolution ($N = 4{,}816{,}896$) and denominator ($D = 10^{18}$)**, reducing the exact integer overlap $T_{\max}$ by $1{,}124{,}435{,}790{,}022{,}413{,}363{,}795{,}133{,}293$ ($> 1.12 \times 10^{27}$).

## Method & Key Algorithmic Diagnosis

Starting from J. P. Samar's public $N = 4{,}816{,}896$ certificate (`jsamar/erdos-min-overlap-record`, commit `bea27a9f`), spectral lag diagnostics revealed a parity asymmetry across modulo-4 shifts: all maximizing shifts lay in the $k \equiv 0 \pmod 4$ congruence class, while $k \equiv 2, 3, 1 \pmod 4$ sat $7.8 \times 10^{-16}$ to $1.7 \times 10^{-15}$ below the peak.

We refined the certificate directly at full resolution ($N = 4{,}816{,}896$) using [solver_lbfgs.cpp](solver_lbfgs.cpp):

1. **Packed Real-to-Complex OpenMP Radix-2 FFT** ($L = 2^{24} = 16{,}777{,}216$) compiled in **80-bit hardware extended precision (`long double`, 19.2 decimal digits)**, achieving `5.4e-20` convolution accuracy on self-test and `1.5e-17` at $L = 2^{24}$ (150x more accurate than `float64`). Precomputing $\mathcal{F}(\mathbf{1}_{[0,N)})$ and caching spectra reduces each iteration from 8 FFTs to 4 FFTs.
2. **Cold-start $C^\infty$ LogSumExp annealing** ($\tau = 3 \times 10^{-17} \to 1.3 \times 10^{-18}$, followed by a second Kahan-compensated pass $\tau = 10^{-16} \to 1.5 \times 10^{-18}$). Starting colder than the $7.8 \times 10^{-16}$ mod-4 parity gap concentrates 100% of gradient weight on the active $k \equiv 0 \pmod 4$ peaks without distorting inactive parity classes.
3. **Bertsekas free-subspace Projected Two-Loop L-BFGS** ($m = 16$) with curvature pairs $(s_j, y_j)$ masked consistently onto the non-binding interior subspace, enabling pure unit quasi-Newton steps (`step = 1.0`) across all 4.8 million variables.
4. **Kahan-compensated OpenMP capped-simplex projection** (`74` bisection iterations) and exact largest-remainder integer rounding to $D = 10^{18}$ with zero mass drift.

## Independent Zero-Float Verification

Requires only `gcc` (C99) and Python 3 standard library — **zero floating-point arithmetic** in the verification core:

```bash
# 1. Verify file checksums
sha256sum -c SHA256SUMS

# 2. Decompress the little-endian uint64 array
gzip -dk heights_4816896_D1e18_u64.bin.gz

# 3. Compile & run clean-room C99 3-prime 62-bit NTT + 192-bit Garner CRT verifier (~9s on 12 threads)
gcc -O3 -march=native -fopenmp -Wall -Wextra verify_exact_ntt.c -o verify_exact_ntt
./verify_exact_ntt heights_4816896_D1e18_u64.bin 4816896 1000000000000000000 --negative-controls

# 4. Run independent pure-Python 3 big-int direct O(N) re-sum + neighbor check (~2.5s)
python3 -O -I verify_exact_py.py heights_4816896_D1e18_u64.bin.gz \
  --D 1000000000000000000 \
  --k-max 1083676 \
  --t-max 917270976347192513576393630878036623190085
```

All three independent zero-float verifiers — `verify_exact_ntt.c`, upstream `verify_4p8m.c` (J. P. Samar), and `verify_exact_py.py` — agree bit-for-bit on `K_MAX = 1083676` and `T_MAX = 917270976347192513576393630878036623190085`, and `3/3` planted tamper controls are rejected.

## Attribution & AI Disclosure

Built upon the public $N = 4{,}816{,}896$ witness of J. P. Samar (`[Sam2026i/j]`, PR #598 on `teorth/optimizationproblems`), in the lineage of `[Kir2026]`, `[Son2026c]`, `[Malko2026]`, `[Sam2026h]`, and `[Feng2026b]`. The C++17 solver and verification scripts were developed with AI coding assistance; all numerical results were computed locally and independently certified in zero-float exact integer arithmetic.
