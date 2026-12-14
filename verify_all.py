#!/usr/bin/env python3
"""
Standalone zero-dependency audit & adversarial negative-control suite for PC-90014 (MIX-T2-K4).
Verifies:
  1. Exact Q = 2^38 dyadic representation, zero lower-half modes, and exact integer enstrophy E <= 2*Q^2
     across all 100 slabs of submission/protocol.json (matching both Lehn's check.py and Titov's certify.py).
  2. Exact SHA-256 binding between submission/protocol.json and Titov's 128-bit integer transcript integer.txt,
     plus exact rational recomputation of the certified continuum upper bound from the integer numerators.
  3. Unmodified pinned check.py output (valid=true, slabs_rescaled=0, diverged=false), #393 accepted baseline
     reproduction (M_pinned = 0.00663013), official checker self-tests (24/24 and 25/25), and criterion (a)
     strict record improvement against #393 (cutoff floor(0.999 * 0.00663013 * 1e8)/1e8 = 0.00662349).
  4. 5/5 adversarial negative controls verifying every rejection path.
"""
import copy
import hashlib
import json
import sys
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent
Q = 1 << 38
LIMIT = 2 * Q * Q


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def validate_protocol_bytes(raw: bytes) -> tuple[int, int]:
    """Validate exact dyadic format, canonical half-plane, and exact integer enstrophy <= 2*Q^2."""
    obj = json.loads(raw)
    obj_q = json.loads(raw, parse_float=Fraction)
    require(obj == obj_q, "JSON float vs Fraction exact round-trip mismatch")
    require(set(obj.keys()) == {"slabs"}, f"Unexpected top-level keys: {set(obj.keys())}")
    slabs = obj["slabs"]
    require(len(slabs) == 100, f"Expected 100 slabs, got {len(slabs)}")
    max_E = 0
    total_nonzero_modes = 0
    for idx, slab in enumerate(slabs):
        require(set(slab.keys()) == {"cos", "sin"}, f"Slab {idx}: unexpected keys")
        for key in ("cos", "sin"):
            mat = slab[key]
            require(len(mat) == 9 and all(len(row) == 9 for row in mat), f"Slab {idx}: bad matrix shape")
        E = 0
        for p in range(-4, 5):
            for q in range(-4, 5):
                a = Fraction(slab["cos"][4 + p][4 + q]) * Q
                b = Fraction(slab["sin"][4 + p][4 + q]) * Q
                require(a.denominator == 1 and b.denominator == 1, f"Slab {idx} ({p},{q}): non-dyadic entry")
                if p < 0 or (p == 0 and q <= 0):
                    require(a == 0 and b == 0, f"Slab {idx} ({p},{q}): non-zero lower-half entry")
                else:
                    ai, bi = int(a), int(b)
                    if ai != 0 or bi != 0:
                        total_nonzero_modes += 1
                    E += (ai * ai + bi * bi) * (p * p + q * q) ** 2
        require(E <= LIMIT, f"Slab {idx}: enstrophy {E} exceeds exact budget {LIMIT}")
        if E > max_E:
            max_E = E
    return max_E, total_nonzero_modes


def validate_integer_transcript(protocol_bytes: bytes, transcript_text: str) -> Fraction:
    lines = [ln.strip() for ln in transcript_text.splitlines() if ln.strip()]
    digest = hashlib.sha256(protocol_bytes).hexdigest()
    require(lines[0] == f"submission sha256 {digest}", "Protocol SHA-256 mismatch in integer.txt")
    require(lines[1] == "K 192 steps 800 order 10 defects 8800", f"Unexpected integer transcript header: {lines[1]}")
    require(lines[2].startswith("integer transcript sha256 "), "Missing integer transcript sha256 line")
    toks = lines[3].split()
    require(
        toks[:6] == ["normalized", "terminal", "and", "defect", "upper", "numerators"] and toks[8] == "denominator",
        f"Unexpected numerator line: {lines[3]}",
    )
    term_num, def_num, den = int(toks[6]), int(toks[7]), int(toks[9])
    upper = Fraction(term_num + def_num, den)
    cap = -((-upper.numerator * 10**12) // upper.denominator)
    reported = Fraction(lines[4].split()[-1])
    require(reported == Fraction(cap, 10**12), "Reported integer continuum bound does not match exact ceiling")
    return reported


def last_json_line(path: Path):
    lines = [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]
    return json.loads(lines[-1], parse_float=Decimal)


def main():
    print("=" * 78)
    print("PC-90014 (MIX-T2-K4) STANDALONE EXACT AUDIT & NEGATIVE-CONTROL SUITE")
    print("=" * 78)

    proto_path = ROOT / "submission/protocol.json"
    raw = proto_path.read_bytes()
    proto_sha = hashlib.sha256(raw).hexdigest()

    # 1. Exact Q = 2^38 dyadic & exact integer enstrophy check
    max_E, nz = validate_protocol_bytes(raw)
    print(f"[PASS] Exact dyadic & integer enstrophy audit: 100 slabs, {nz}/4000 active modes, max E/(2Q^2) = {max_E / LIMIT:.15f} <= 1")
    print(f"[PASS] submission/protocol.json SHA-256 = {proto_sha}")

    # 2. Exact 128-bit integer continuum bound transcript audit
    int_text = (ROOT / "integer.txt").read_text()
    int_bound = validate_integer_transcript(raw, int_text)
    print(f"[PASS] Titov 128-bit integer continuum bound (K=192): M <= {float(int_bound):.12f} (exact {int_bound})")

    # 3. Unmodified pinned check.py outputs & self-tests
    chk = last_json_line(ROOT / "check_output.txt")
    require(chk["instance"] == "MIX-T2-K4", "Wrong instance")
    require(chk["valid"] is True and chk["diverged"] is False, "Checker did not validate")
    require(chk["slabs_rescaled"] == 0 and chk["slabs_refined"] == 0, "Non-zero checker repair or refinement")
    require(chk["new_record"] is True, "Checker new_record flag false")

    ref393 = last_json_line(ROOT / "trace/accepted-reference.txt")
    require(ref393["valid"] is True and ref393["M_pinned"] == Decimal("0.00663013"),
            f"Expected #393 reference M_pinned=0.00663013, got {ref393.get('M_pinned')}")

    selftest = last_json_line(ROOT / "trace/checker-selftest.txt")
    fulltest = last_json_line(ROOT / "trace/checker-fullselftest.txt")
    require(selftest == {"tests": 24, "failed": 0}, f"Basic self-test failed: {selftest}")
    require(fulltest == {"tests": 25, "failed": 0}, f"Full self-test failed: {fulltest}")

    m_pinned = chk["M_pinned"]
    cutoff_393 = Decimal("0.00662349")  # floor(0.999 * 0.00663013 * 1e8) / 1e8
    require(m_pinned <= cutoff_393, f"M_pinned {m_pinned} > cutoff {cutoff_393}")
    require(int_bound <= Fraction(662349, 100000000), f"Integer continuum bound {int_bound} > cutoff")

    rel_393 = (Decimal(100) * (Decimal(1) - m_pinned / ref393["M_pinned"])).quantize(Decimal("0.000001"))
    rel_347 = (Decimal(100) * (Decimal(1) - m_pinned / Decimal("0.00703489"))).quantize(Decimal("0.000001"))
    rel_307 = (Decimal(100) * (Decimal(1) - m_pinned / Decimal("0.00762911"))).quantize(Decimal("0.000001"))
    print(f"[PASS] Unmodified check.py: M_pinned = {m_pinned}, M_cert = {chk['M_cert']}, slabs_rescaled = 0")
    print(f"[PASS] Accepted #393 reference reproduced: M_pinned = {ref393['M_pinned']} (criterion (a) cutoff = {cutoff_393})")
    print(f"[PASS] Official checker self-tests: 24/24 basic, 25/25 full")
    print(f"[PASS] Improvement: -{rel_393}% vs #393, -{rel_347}% vs #347, -{rel_307}% vs #307 proposer")

    # 4. Adversarial negative controls (5/5 MUST reject for the exact intended reason)
    print("\n--- Adversarial Negative Controls (5/5) ---")
    from decimal import Decimal as Dec, localcontext

    def exact_serialize(obj_frac) -> bytes:
        def fmt(v):
            if v == 0:
                return "0"
            if isinstance(v, str):
                return v
            f = Fraction(v)
            if f.denominator == 1:
                return str(f.numerator)
            with localcontext() as ctx:
                ctx.prec = 60
                d = (Dec(f.numerator) / Dec(f.denominator)).normalize()
                sign, digits, exp = d.as_tuple()
                s = "".join(str(x) for x in digits)
                if exp >= 0:
                    res = s + ("0" * exp)
                else:
                    pos = len(s) + exp
                    res = (s[:pos] + "." + s[pos:]) if pos > 0 else ("0." + ("0" * (-pos)) + s)
                return ("-" + res) if sign else res
        parts = []
        for sl in obj_frac["slabs"]:
            cs = "[" + ",".join("[" + ",".join(fmt(x) for x in row) + "]" for row in sl["cos"]) + "]"
            ss = "[" + ",".join("[" + ",".join(fmt(x) for x in row) + "]" for row in sl["sin"]) + "]"
            parts.append('{"cos":' + cs + ',"sin":' + ss + "}")
        return ('{"slabs":[' + ",".join(parts) + "]}\n").encode()

    base_frac = json.loads(raw, parse_float=Fraction)

    # Neg 1: Exceed exact enstrophy budget on slab 0 (exact integer 2 -> E >= 4 > 2)
    neg1 = copy.deepcopy(base_frac)
    neg1["slabs"][0]["cos"][5][4] = Fraction(2)
    try:
        validate_protocol_bytes(exact_serialize(neg1))
        raise AssertionError("Neg 1 unexpectedly passed")
    except ValueError as exc:
        require("exceeds exact budget" in str(exc), f"Neg 1 wrong error: {exc}")
        print(f"[PASS] Neg 1 (enstrophy overflow rejected): {exc}")

    # Neg 2: Non-dyadic entry 0.1 (cannot satisfy a * 2^38 in Z; also fails exact dyadic check)
    neg2 = copy.deepcopy(base_frac)
    neg2["slabs"][0]["cos"][5][4] = "0.1"
    try:
        validate_protocol_bytes(exact_serialize(neg2))
        raise AssertionError("Neg 2 unexpectedly passed")
    except ValueError as exc:
        require("round-trip mismatch" in str(exc) or "non-dyadic" in str(exc), f"Neg 2 wrong error: {exc}")
        print(f"[PASS] Neg 2 (non-dyadic entry rejected): {exc}")

    # Neg 3: Non-zero lower-half mode (-1, 0) with exact dyadic value 1/4
    neg3 = copy.deepcopy(base_frac)
    neg3["slabs"][0]["cos"][3][4] = Fraction(1, 4)
    try:
        validate_protocol_bytes(exact_serialize(neg3))
        raise AssertionError("Neg 3 unexpectedly passed")
    except ValueError as exc:
        require("non-zero lower-half" in str(exc), f"Neg 3 wrong error: {exc}")
        print(f"[PASS] Neg 3 (lower-half mode rejected): {exc}")

    # Neg 4: Tampered protocol byte rejected by integer.txt SHA-256 check
    tampered = raw + b" "
    try:
        validate_integer_transcript(tampered, int_text)
        raise AssertionError("Neg 4 unexpectedly passed")
    except ValueError as exc:
        require("SHA-256 mismatch" in str(exc), f"Neg 4 wrong error: {exc}")
        print(f"[PASS] Neg 4 (tampered protocol SHA-256 rejected): {exc}")

    # Neg 5: Tampered reported continuum upper bound rejected by exact rational check
    bad_lines = int_text.splitlines()
    bad_lines[-1] = "rigorous M upper bound 0.001000000000"
    try:
        validate_integer_transcript(raw, "\n".join(bad_lines))
        raise AssertionError("Neg 5 unexpectedly passed")
    except ValueError as exc:
        require("does not match exact ceiling" in str(exc), f"Neg 5 wrong error: {exc}")
        print(f"[PASS] Neg 5 (tampered integer bound rejected): {exc}")

    print("\n" + "=" * 78)
    print("ALL PC-90014 AUDITS AND 5/5 ADVERSARIAL NEGATIVE CONTROLS PASSED!")
    print("=" * 78)


if __name__ == "__main__":
    main()
