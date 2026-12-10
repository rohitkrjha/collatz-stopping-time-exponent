"""Compare unrounded intervals with the manuscript's exact decimal cutoffs.

Requires mpmath and the accompanying code/ tables; does not replace the
separate polynomial, envelope and raw-data checks. Run without python -O.
"""
from fractions import Fraction as F
from pathlib import Path
import os
import sys

HERE = Path(__file__).resolve().parent
DATA = HERE / "code" if (HERE / "code").is_dir() else HERE.parent / "code"
os.chdir(DATA)
sys.path.insert(0, str(DATA))
import constants as C
from flatness import FlatHat
from theorem3_cert import constants2
from mpmath import iv


def q(r):
    r = F(r)
    return iv.mpf(r.numerator) / r.denominator


def check(label, value, bound):
    assert value.b < q(bound).a, (label, value, bound)
    print(f"{label}: interval upper endpoint strictly below {bound}")


if __name__ == "__main__":
    for s, vp, vm, bound in [(1, "0.06457", "-0.06110", "0.9407531"),
                              (14, "0.05332", "-0.05332", "0.9381345")]:
        result = C.constants(C.Flat(s), F(vp), F(vm))
        assert result["ok_basic"]
        check(f"Theorem {1 if s == 1 else 2}", result["expo"], bound)
    hat = FlatHat(22)
    result = constants2(hat, C.Flat(14), F("0.0500475"), F("-0.0512346"))
    assert all(result[k] for k in ("ok_basic", "inside", "ok_cb", "ok_outer"))
    check("Theorem 3", result["expo"], "0.9374987")
    h = C.H(C.BETA)
    g4 = 1 - hat.c(C.BETA) + 4*q(F(-5887, 10**7))
    check("Theorem 4", (4*h-g4)/3, "0.9340611")
    g5 = 1 + 3*q(F(-803009, 250000000))
    assert (C.BETA*C.log2(C.BETA/(1-C.BETA)) + q(F(269, 3200))).a > q(F(5, 24)).b
    assert F(269, 3200) + F(1193, 9600) == F(5, 24)
    exponent = h - (g5-h)/2
    check("Theorem 5", exponent, "0.929751345")
    check("Abstract, taking epsilon = 0.000001", exponent+q("0.000001"), "0.92976")
