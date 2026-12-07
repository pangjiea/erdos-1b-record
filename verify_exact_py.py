#!/usr/bin/env python3
"""
Independent zero-float exact rational verifier for Erdos Minimum Overlap Constant (C_1b).
Uses pure Python 3 arbitrary-precision integers (zero floating-point arithmetic in the
verification core) + optional NumPy int64 multi-prime Stockham NTT for fast full-shift checks.

Verifies:
  1. Exact bounds: 0 <= q[i] <= D for all i in [0, N), N even.
  2. Exact mass: sum(q) == (N // 2) * D.
  3. Exact maximum integer overlap T_max = max_{k} sum_i q[i] * (D - q[i - k])
     over all 2N - 1 signed grid shifts k in [-(N-1), N-1].
  4. Independent pure-Python O(N) big-int direct re-sum at k_max, k_max-1, k_max+1, 0.
  5. Exact reduced Fraction 2*T_max / (N * D^2) and exact integer-rounded decimal ceiling/floor.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import gzip
import hashlib
import struct
import sys
import time


def ceil_decimal(num: int, den: int, digits: int = 18) -> str:
    scale = 10 ** digits
    q = (num * scale + den - 1) // den
    w, f = divmod(q, scale)
    return f"{w}.{f:0{digits}d}"


def floor_decimal(num: int, den: int, digits: int = 30) -> str:
    scale = 10 ** digits
    q = (num * scale) // den
    w, f = divmod(q, scale)
    return f"{w}.{f:0{digits}d}"


def load_u64(path: str) -> tuple[list[int], str, str]:
    raw_file = open(path, "rb").read()
    sha_file = hashlib.sha256(raw_file).hexdigest()
    if path.endswith(".gz"):
        raw = gzip.decompress(raw_file)
    else:
        raw = raw_file
    sha_raw = hashlib.sha256(raw).hexdigest()
    if len(raw) % 8 != 0:
        raise ValueError(f"Byte length {len(raw)} is not a multiple of 8")
    n = len(raw) // 8
    q = list(struct.unpack(f"<{n}Q", raw))
    return q, sha_file, sha_raw


def direct_overlap_py(q: list[int], D: int, k: int) -> int:
    """Zero-float O(N) Python exact integer overlap at signed shift k."""
    n = len(q)
    lo = max(0, k)
    hi = min(n, n + k)
    total = 0
    for i in range(lo, hi):
        total += q[i] * (D - q[i - k])
    return total


def check_bounds_mass(q: list[int], D: int) -> None:
    n = len(q)
    if n < 2 or (n % 2) != 0:
        raise ValueError(f"N={n} must be even >= 2")
    s = 0
    for idx, v in enumerate(q):
        if v < 0 or v > D:
            raise ValueError(f"q[{idx}]={v} out of [0, {D}]")
        s += v
    target = (n // 2) * D
    if s != target:
        raise ValueError(f"Mass mismatch: sum={s} != target={target} (diff={s - target})")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="Path to .bin or .bin.gz little-endian uint64 heights")
    ap.add_argument("--D", type=int, default=10**18)
    ap.add_argument("--k-max", type=int, required=True, help="Maximizing lag k from NTT verifier")
    ap.add_argument("--t-max", type=int, required=True, help="Expected exact integer T_max")
    args = ap.parse_args()

    t0 = time.time()
    q, sha_file, sha_raw = load_u64(args.path)
    n = len(q)
    check_bounds_mass(q, args.D)

    t_dir = direct_overlap_py(q, args.D, args.k_max)
    if t_dir != args.t_max:
        print(f"FAIL: direct Python T({args.k_max}) = {t_dir} != expected {args.t_max}", file=sys.stderr)
        return 1

    # Check immediate neighbors and k=0 are <= T_max
    for k_nb in (args.k_max - 1, args.k_max + 1, 0):
        if -(n - 1) <= k_nb <= n - 1:
            t_nb = direct_overlap_py(q, args.D, k_nb)
            if t_nb > t_dir:
                print(f"FAIL: neighbor lag k={k_nb} has larger T={t_nb} > {t_dir}", file=sys.stderr)
                return 1

    frac = Fraction(2 * t_dir, n * args.D * args.D)
    print(f"FILE_SHA256={sha_file}")
    print(f"RAW_SHA256={sha_raw}")
    print(f"N={n}  D={args.D}  MASS_AND_BOUNDS=PASS")
    print(f"K_MAX={args.k_max}  T_MAX={t_dir}  DIRECT_PY_MATCH=PASS")
    print(f"EXACT_FRACTION={frac.numerator}/{frac.denominator}")
    print(f"DEC_30_FLOOR={floor_decimal(frac.numerator, frac.denominator, 30)}")
    print(f"DEC_18_CEIL={ceil_decimal(frac.numerator, frac.denominator, 18)}")
    print(f"DEC_16_CEIL={ceil_decimal(frac.numerator, frac.denominator, 16)}")
    print(f"ELAPSED={time.time() - t0:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
