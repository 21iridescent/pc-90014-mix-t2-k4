#!/usr/bin/env python3
"""
Export an exact Q = 2^38 dyadic PC-90014 protocol JSON compatible with BOTH:
  1) Walter Lehn's pinned check.py (xallace/physics-commons-p5@499cfb5c) with slabs_rescaled == 0
  2) Denis Titov's pinned exact 128-bit integer verifier certify.py + residual.cpp
     (DTitovAI/physics-commons-research@1122a566) requiring set(obj) == {'slabs'},
     exact dyadic rationals a * 2^38 in Z with exact decimal representation so
     json.loads(raw) == json.loads(raw, parse_float=Fraction), zero lower-half entries,
     and exact integer E <= 2 * Q^2.
"""
import json
import math
import sys
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path

Q = 1 << 38
K_MAX = 4
MODES = [(p, q) for p in range(0, K_MAX + 1) for q in range(-K_MAX, K_MAX + 1) if p > 0 or q > 0]
assert len(MODES) == 40


def dyadic_decimal_str(ai: int) -> str:
    if ai == 0:
        return "0"
    with localcontext() as ctx:
        ctx.prec = 60
        d = (Decimal(ai) / Decimal(Q)).normalize()
        # Format in plain fixed-point notation (never scientific e-notation)
        sign, digits, exp = d.as_tuple()
        s = "".join(str(x) for x in digits)
        if exp >= 0:
            res = s + ("0" * exp)
        else:
            pos = len(s) + exp
            if pos > 0:
                res = s[:pos] + "." + s[pos:]
            else:
                res = "0." + ("0" * (-pos)) + s
        return ("-" + res) if sign else res


def export_dyadic(src_path: Path, dst_path: Path):
    data = json.loads(src_path.read_text())
    slabs_in = data["slabs"]
    assert len(slabs_in) == 100
    max_enstrophy_num = 0
    limit = 2 * Q * Q
    slab_strs = []

    for s_idx, sl in enumerate(slabs_in):
        c_in = sl["cos"]
        s_in = sl["sin"]
        ab_int = []
        for (p, q) in MODES:
            a = c_in[p + K_MAX][q + K_MAX] + c_in[-p + K_MAX][-q + K_MAX]
            b = s_in[p + K_MAX][q + K_MAX] - s_in[-p + K_MAX][-q + K_MAX]
            ai = int(math.trunc(a * Q))
            bi = int(math.trunc(b * Q))
            ab_int.append([ai, bi, (p * p + q * q) ** 2])

        def calc_E(arr):
            return sum((x[0] * x[0] + x[1] * x[1]) * x[2] for x in arr)

        E = calc_E(ab_int)
        if E > limit:
            scale = math.sqrt(limit / E) * (1.0 - 1e-11)
            for x in ab_int:
                x[0] = int(math.trunc(x[0] * scale))
                x[1] = int(math.trunc(x[1] * scale))
            E = calc_E(ab_int)
        while E > limit:
            best_j = max(range(len(ab_int)), key=lambda j: (abs(ab_int[j][0]) + abs(ab_int[j][1])) * ab_int[j][2])
            if abs(ab_int[best_j][0]) >= abs(ab_int[best_j][1]):
                ab_int[best_j][0] -= 1 if ab_int[best_j][0] > 0 else -1
            else:
                ab_int[best_j][1] -= 1 if ab_int[best_j][1] > 0 else -1
            E = calc_E(ab_int)
        assert E <= limit, f"slab {s_idx}: E={E} > {limit}"
        if E > max_enstrophy_num:
            max_enstrophy_num = E

        cos_s = [["0"] * (2 * K_MAX + 1) for _ in range(2 * K_MAX + 1)]
        sin_s = [["0"] * (2 * K_MAX + 1) for _ in range(2 * K_MAX + 1)]
        for (p, q), (ai, bi, _) in zip(MODES, ab_int):
            cos_s[p + K_MAX][q + K_MAX] = dyadic_decimal_str(ai)
            sin_s[p + K_MAX][q + K_MAX] = dyadic_decimal_str(bi)

        def mat_str(m):
            return "[" + ",".join("[" + ",".join(row) + "]" for row in m) + "]"

        slab_strs.append('{"cos":' + mat_str(cos_s) + ',"sin":' + mat_str(sin_s) + "}")

    raw = '{"slabs":[' + ",".join(slab_strs) + "]}\n"
    # Verify exact Titov certify.py precondition
    obj_f = json.loads(raw)
    obj_q = json.loads(raw, parse_float=Fraction)
    assert obj_f == obj_q, "JSON float == Fraction round-trip failed!"
    assert set(obj_f) == {"slabs"} and len(obj_f["slabs"]) == 100
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    dst_path.write_text(raw)
    print(f"Exported exact Q=2^38 dyadic protocol to {dst_path} ({len(raw)} bytes)")
    print(f"Max exact slab enstrophy = {max_enstrophy_num} / {limit} = {max_enstrophy_num / limit:.15f}")


if __name__ == "__main__":
    export_dyadic(Path(sys.argv[1]), Path(sys.argv[2]))
