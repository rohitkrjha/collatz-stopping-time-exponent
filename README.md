# Counting integers with long Collatz stopping times

Rohit Kumar Jha · Version 2.0 · 14 December 2026

[Paper (PDF)](release/collatz-stopping-times-v2.0.pdf) · [LaTeX](paper/stopping-times.tex) · [Computational supplement](supplement-v2/) · [Release files](https://github.com/rohitkrjha/collatz-stopping-time-exponent/releases/tag/v2.0)

For the shortcut Collatz map, an even input is halved and an odd input y is sent to (3y + 1)/2. In **any interval of m consecutive positive integers**, count starts that have not fallen strictly below half their initial value by the indicated deadline.

| Deadline in shortcut steps | Upper bound on the count |
| --- | --- |
| ⌊1.5 log₂ m⌋ | O(m<sup>0.9288</sup>) |
| ⌊1.91 log₂ m⌋ | O(m<sup>0.9229</sup>) |

The estimates include failure to descend below the initial value and apply also to targets η(m)y with 0 < η ≤ 1 and log(1/η) = o(log m). Any one integer trajectory visits at most O(m<sup>0.923</sup>) distinct points of the interval. The constants are ineffective. These are counting estimates, not a resolution of the Collatz conjecture.

## Reproduction

From [supplement-v2/](supplement-v2/README.md), run `python3 -I -B check.py` to check the numerical inequalities from the four supplied certificates. The separate, more expensive regeneration and the independent small-case tests are documented there. The [checksums](release/SHA256SUMS-v2.0.txt) cover the PDF and both version 2.0 archives.

To typeset the preprint, run `pdflatex stopping-times.tex` three times in `paper/` with a current TeX Live installation.

## Earlier version

[Version 1.0 on Zenodo](https://doi.org/10.5281/zenodo.25041963) · [GitHub v1.0](https://github.com/rohitkrjha/collatz-stopping-time-exponent/releases/tag/v1.0) · [Original supplement](supplement/)

The first version bounded first-descent failures up to x by O(x<sup>0.92976</sup>) at the shorter deadline. Version 2.0 replaces the sequence of intermediate bounds with a common argument for both deadlines. The DOI above identifies **version 1.0 only**.

## Authorship and licensing

Fable and OpenAI Codex assisted with the development of the arguments, implementation and testing of the computations, and preparation of the manuscript. The author is responsible for the mathematical claims, code and text.

The manuscript, documentation and numerical tables are [CC BY 4.0](LICENSES/CC-BY-4.0.txt). Original Python programs are [Apache 2.0](LICENSES/Apache-2.0.txt). See [LICENSE](LICENSE) and [CITATION.cff](CITATION.cff).
