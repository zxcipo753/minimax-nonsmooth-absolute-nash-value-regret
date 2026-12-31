# Exact Minimax Time Exponents for Nonsmooth Absolute Nash Value Regret in One-Point Dynamic Zero-Sum Games

Qian Peng and Peiwei Wu · v1.0.0 · December 31, 2026

[GitHub repository](https://github.com/zxcipo753/minimax-nonsmooth-absolute-nash-value-regret) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Result

A joint controller chooses both actions and observes one exact payment per
round. Regret is the absolute difference between cumulative payment and
the value of the sum of the realized games. The absolute value is taken
before expectation.

For each fixed $p,q \ge 1$ with $D=p+q$, Theorem 1 gives the minimax time
exponent $1-2/(D+6)$ on the product of Euclidean unit balls $B_p \times B_q$.
The bounds match up to logarithmic factors. The upper bound has a
dimension-dependent constant $C_D$ and allows non-anticipating adaptive
sequences of bounded convex-concave payoffs, including boundary
discontinuities. The lower bound holds even for smooth oblivious games.

## Manuscript and exact checks

[`main.tex`](main.tex) contains the proofs and bibliography. The finite
checks in [`verify.py`](verify.py) use Python 3.8 or later and only the
standard library. From the repository root, run

```sh
OMP_NUM_THREADS=1 python3 -I -B -W error verify.py
```

A successful run prints ten passing groups followed by
`All finite exact checks passed.` The checks cover selected constants,
geometric identities, sampling moments, counterexamples and the lower
bound experiment. They do not simulate the full policy or certify the
continuum proofs.

[`CITATION.cff`](CITATION.cff) describes the software release.
[`.zenodo.json`](.zenodo.json) describes the accompanying preprint.

## Related work

Peiwei Wu and Qian Peng, *Exact Minimax Exponents for One-Point Dynamic
Bandit Convex Optimization and Saddle-Point Games*, December 2026.
The [Zenodo record](https://doi.org/10.5281/zenodo.25425653) and
[companion repository](https://github.com/zxcipo753/one-point-dynamic-bco-and-saddle-minimax)
are for that earlier paper.
