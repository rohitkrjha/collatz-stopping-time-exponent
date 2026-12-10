# Counting integers with long Collatz stopping times

Rohit Kumar Jha · Preprint and computational supplement · Version 1.0

[Read the paper (PDF)](release/collatz-stopping-times-v1.0.pdf) · [LaTeX source](paper/stopping-times.tex) · [Download the versioned release](https://github.com/rohitkrjha/collatz-stopping-time-exponent/releases/tag/v1.0)

For the shortcut Collatz map, a step sends an even integer to half its value and an odd integer `y` to `(3y + 1)/2`. Among positive starting integers up to `x`, at most `O(x^0.92976)` have not fallen strictly below their own starting value after `⌊(3/2) log₂ x⌋` steps. The bound applies in particular to integers whose orbits never drop below their starting value. Its implied constant is ineffective. This is a first-descent estimate, not an estimate of the time to reach 1.

## Reproducing the computation

The [computational supplement](supplement/SUPPLEMENT.txt) contains the programs, exact input tables, expected outputs, and instructions for regenerating the data. From `supplement/`, the two short checks are:

```sh
python3 -B audit_data.py
python3 -B check_thresholds.py
```

The first uses the Python standard library; the second needs `mpmath`. The supplement also gives the commands for the theorem certificates, package versions, memory requirements for the larger computations, and the distinction between certificate replay and raw regeneration. The [release checksums](release/SHA256SUMS.txt) cover the PDF and both archives.

## Declaration of AI use

The author used AI tools to carry out computations and draft the manuscript. The author subsequently verified the proofs and computational results, reviewed the final text in full, and takes full responsibility for its contents.

## Citation and licenses

Rohit Kumar Jha, *Counting integers with long Collatz stopping times*, version 1.0 (2026). See [CITATION.cff](CITATION.cff).

The manuscript, documentation and numerical tables are [CC BY 4.0](LICENSES/CC-BY-4.0.txt). The original Python programs are [Apache 2.0](LICENSES/Apache-2.0.txt). See [LICENSE](LICENSE) for the scope of each license.
