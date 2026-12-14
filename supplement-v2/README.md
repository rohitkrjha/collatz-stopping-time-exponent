# Counting integers with long Collatz stopping times — supplement 2.0

Rohit Kumar Jha · 14 December 2026

Run the commands below from this directory, with Python 3.11 or newer. The release was tested with CPython 3.12, NumPy 2.5.5 and gmpy2 2.3.2 on 64-bit Linux. Do not enable Python optimization: the checks use assertions.

## 1. Verify the inequalities (standard library)

```sh
python3 -I -B check.py
```

Compare with [expected.txt](expected.txt). The four rows of [certificates.jsonl](certificates.jsonl) are L, M, H, S in the order of the table in Section 4. Each row records q = base, level = n, Bernoulli parameter a/b, moment order P, deficit D, largest entry M, integer error E and rational upper bound S. The JSON field "rho" is the integer z in R = 1 + z/10^12, **not** the Bernoulli parameter.

The quick check verifies the rate inequalities, logarithm enclosures, affine endpoints and quadratic Bernstein coefficients of Section 5, and the numerical inequalities used for the two applications. It assumes the supplied S values. Regenerate them as below to check the input calculations.

## 2. Check small instances and regenerate all rows

Use an isolated Python environment with the two dependencies from [requirements.txt](requirements.txt). The commands below use a POSIX shell.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -B small_cases.py
.venv/bin/python -I -B regenerate.py > regenerated.jsonl
.venv/bin/python -I -B check.py regenerated.jsonl
cmp certificates.jsonl regenerated.jsonl
```

The last command is silent on exact agreement. Regeneration uses several GiB of available RAM, especially at level 16 for base 3. The program packs coefficients into 128-bit slots before multiplication. A single row may be run with, for example, `python3 regenerate.py 2,18,301,500,3` in the activated environment. The checker expects all four rows in order.

[small_cases.py](small_cases.py) obtains binary probabilities by iterating every starting residue and ternary probabilities by summing the geometric gaps over a full period. It evaluates the difference distribution directly and compares the exact moment increment or rearrangement bound to the integer upper estimate. This is an independent small-input check, not a second implementation at full size.

The computations certify the finite inputs described in the appendix. They do not verify the analytic proofs, produce an effective constant for Evertse's theorem or test universal convergence.

## License

Copyright 2026 Rohit Kumar Jha. Original Python code: Apache 2.0. Documentation, tables and certificates: CC BY 4.0. License texts are included in the release archive and in the repository's LICENSES directory.
