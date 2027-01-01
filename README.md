# Exact Minimax Time Exponents for Nonsmooth Absolute Nash Value Regret in One-Point Dynamic Zero-Sum Games

Qian Peng and Peiwei Wu · December 31, 2026

[Zenodo concept DOI](https://doi.org/10.5281/zenodo.25821861) · [Repository](https://github.com/zxcipo753/minimax-nonsmooth-absolute-nash-value-regret) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Which value is being tracked?

A single play produces one exact payment. Write $S_T$ for the total and
$v(F)=\inf_x\sup_y F(x,y)$. The absolute value is taken before expectation.
The benchmark matters even on an interval. If the first half of the games
charge $(1+x)/2$ and the second half charge $(1-x)/2$, the sum of stage
values is zero while the value of the sum is $T/2$.

Let $D=p+q$ with $p,q\ge1$, $a=2/(D+6)$ and
$R_T=T^{1-a}\lceil\log_2(2T)\rceil^a$.

| Benchmark and information | Guarantee |
| --- | --- |
| Aggregate value $V_T=v(\sum_t f_t)$, joint controller | Theorem 1 gives order $R_T$ at fixed dimension against non-anticipating games. A single adaptive choice of suffix forces this rate even on smooth games. Deterministic oblivious games force at least the time power $T^{1-a}$. |
| Aggregate value, private players | Theorem 2 gives expected error at least $\lfloor T/2\rfloor/4$ even for cooperating players. One common uniform draw hidden until the field is fixed each round implements the joint policy. |
| Sum of stage values $\sum_t v(f_t)$, private players | Theorem 3 gives the powers in $\min\{T,\sqrt T+T^{2/3}(P/r)^{1/3}\}$ up to logarithms and polynomial dimension factors. The lower bound on balls applies even to a joint controller. |

For Theorem 3 the players know the horizon, the inradius lower bound
$r$ and the budget $P$ for the sum of the two saddle-coordinate path
lengths. The bodies have diameter at most one. Each player sees its own
actions and scalar payoffs and uses independent coins. Under the same
diameter convention, Corollary 1 shows that even one change of saddle
can force aggregate error of order at least $\min\{1,P\}^4 R_T$ at
fixed dimension. At zero motion the two values coincide.

## Proofs and computational scope

[The manuscript](main.tex) allows bounded convex–concave games with
boundary jumps on arbitrary full-dimensional compact convex factors.
The anytime policy in Sections 2–5 has a dimension factor bounded by a
numerical constant times $D^{147}$. Its polynomial real-operation count
assumes supplied John normalizations, exact membership, comparisons,
square roots, logarithms, exponentials and uniform real draws. The
constants are large. The count gives no finite-bit guarantee.
Appendix B gives a finite-horizon existence bound with dimension factor
$C(D+1)^{32}$ via boundary covers and quadratic regularization. The
finite minimax arguments in Section 9 and Appendix B give no efficient
implementation guarantee.

## Reproducing the finite checks

Use Python 3.8 or later with the standard library. From the directory
containing [the verifier](verify.py), run

~~~sh
python3 -I -B -W error verify.py
~~~

The process raises an exception on a failed check. A successful run ends
with `All finite checks passed.` The constant, estimation, testing and
ball-specific groups use integer and rational arithmetic. The selector
tests compare midpoint decoding to independently minimized distances,
scan for the first wrong bit and verify the conditional payment on that
suffix. They include ties, both sides of a tie and the no-error default.

The separately counted probe and path suite runs 4,850 cases. Its ten
families contribute 4,840 cases in total, with 2,048 quadratic comparisons,
126 geometric cases, 38 sublevel examples, 1,216 scale comparisons,
16 feedback histories, 4 posterior coordinates, 810 saddle comparisons,
384 private histories, 126 prefix bins and 72 variation budgets. Ten
additional cases check the conversion of the moving-minimum channel
from signed payoffs to $[0,1]$. Some scale, density and rounding checks
use floating-point arithmetic. The counts refer to cases, each of which
may test several identities.

The program checks finite examples and parameter balances. It does not
run the complete policy or prove the continuum bounds, concentration
inequalities or minimax statements.

## Lean 4 formalization

The accompanying release archive `minimax-nonsmooth-absolute-nash-value-regret-lean4-v201.tar.gz` formalizes the nine numbered results of the manuscript (Theorems 1–3, Corollary 1, Lemmas 1–4, and Proposition 1) under the namespace `Nash`, using Lean 4.35.0 and Mathlib. For Theorem 1, the polynomial real-arithmetic operation bound is formalized in the first-order execution model `Nash.Online.Lattice.Prog` with supplied charts, frames, and membership predicates. The file `SCOPE.md` inside the archive maps each numbered statement to its Lean declarations and records the verification boundary for the remaining thirty intermediate or variant claim groups as well as proof routes that differ from the manuscript.

Because the archive unpacks directly into the current directory, extract it into a fresh subdirectory before checking its checksums and stored offline audit scripts:

~~~sh
mkdir -p lean4 && tar -xzf minimax-nonsmooth-absolute-nash-value-regret-lean4-v201.tar.gz -C lean4 && (
  cd lean4 && shasum -a 256 -c SHA256SUMS && for file in *.py; do
    python3 -W error -IB "$file" || exit 1
    python3 -W error -IBO "$file" || exit 1
  done
)
~~~

Running `bash replay.sh` inside a working copy reproduces a full Lean 4.35.0 kernel and Nanoda check from source.

## Relation to the earlier results

The [original ball analysis](https://github.com/zxcipo753/minimax-nonsmooth-absolute-nash-value-regret/commit/b2f1dd935d44e62fa075b92cd46346f0a346bc4b)
established the nonsmooth time power with a larger logarithmic upper
bound. Appendix A retains the quadtree comparison on balls, and Section 6
retains the common-saddle adaptation lower bound. Theorem 3 at zero
budget strengthens the promised common-saddle guarantee.

Wu and Peng's [one-point dynamic bandit and saddle-point paper](https://doi.org/10.5281/zenodo.25425653)
gives the smooth aggregate upper rate and the oblivious lower power on
balls. The current paper includes the testing and payment-control
arguments and proves the matching adaptive logarithmic lower bound.

[CITATION.cff](CITATION.cff) describes the verification software and preferred preprint citation.

## AI Disclosure

Qian Peng and Peiwei Wu conceived the research program, formulated the algorithmic framework and proof strategy, reviewed and revised the manuscript and the Lean 4 formalization scope, and take responsibility for the content of the paper. AI assistants (Antigravity and Codex) contributed to proof exploration, Lean 4 formalization, verification scripting, and manuscript drafting.
