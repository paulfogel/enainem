# Outlier-resistant factorization in enAInem

Measured 23–24 December 2026. Self-contained: the derivation it rests on is
reproduced below, so the AIH appendices are not needed to read it. Everything
measured here is synthetic, on matrices.

*2.3.0 (25 Dec 2026): the adaptive threshold, the refusal of run-away
refits and the three-way measurements are in DECISIONS.md, sections 11 to
13, with scripts 07 to 09. This file describes the experiments up to 2.2.*

## 1. The solver this is built on

### 1.1 HALS

Write $X \approx W H^{\mathsf{T}}$ with $W \in \mathbb{R}_+^{n \times r}$,
$H \in \mathbb{R}_+^{m \times r}$, and let $w_k$, $h_k$ be their $k$th columns.
HALS updates one component at a time, all others fixed. Let

$$X_k = X - W H^{\mathsf{T}} + w_k h_k^{\mathsf{T}}$$

the part of the data explained by component $k$ together with the residual —
the *partial* residual, what a component-plus-residual plot displays. It is not
the residual of the fit: it carries component $k$'s own contribution as well as
whatever the model leaves unexplained. Minimizing
$\lVert X_k - w_k h_k^{\mathsf{T}}\rVert_F^2$ over $w_k \ge 0$ is a projection of $X_k$
onto $h_k$:

$$w_k \leftarrow \bigl[\, X_k h_k \,/\, h_k^{\mathsf{T}} h_k \,\bigr]_+$$

The projection is **exact**, not a step along a direction, because
non-negativity is separable across the entries of $w_k$: each entry of the
unconstrained minimizer can be clipped on its own without affecting the others.

### 1.2 fast-HALS

The update above is correct but expensive: $X_k$ is an $(n,m)$ matrix that must
be formed afresh for every component of every sweep. Taking
$\lVert h_k \rVert_2 = 1$ and substituting,

$$w_k \leftarrow \bigl[\,(X - W H^{\mathsf{T}} + w_k h_k^{\mathsf{T}}) h_k \,\bigr]_+$$

and expanding by the associativity of matrix multiplication,

$$w_k \leftarrow \bigl[\, w_k + [XH]_k - W [H^{\mathsf{T}}H]_k \,\bigr]_+$$

**The gain is that $XH$ and the Gram matrix $H^{\mathsf{T}}H$ do not depend on $k$.**
Both are computed once per sweep and reused by every component, so the data is
touched once rather than $r$ times, and the per-component work moves from an
$(n,m)$ space to an $(n,r)$ one — a factor $r/m$, with $r \ll m$ throughout.
Dropping the normalization costs only a division by $[H^{\mathsf{T}}H]_{kk}$.

A sweep updates the $r$ columns of $W$ in turn, then the $r$ columns of $H$ the
same way. Within a sweep each column uses the *current* values of the others:
the $W$ on the right-hand side already contains columns updated earlier in that
sweep. That is not an implementation convenience — it is what makes each update
an exact minimization given the others, hence what makes the error decrease
monotonically. (Back-propagation does the opposite: all gradients at one point,
then a simultaneous update.)

The $H$ update is the mirror image, with the terms $m$-vectors and the factor
$r/n$:

$$h_k \leftarrow \bigl[\, h_k + [X^{\mathsf{T}}W]_k - H [W^{\mathsf{T}}W]_k \,\bigr]_+$$

### 1.3 The tensor case, and why $H_d$ is never formed

For a CP model $[\![B_1,\dots,B_D]\!]$ the mode-$d$ unfolding satisfies

$$X_{(d)} \approx B_d H_d^{\mathsf{T}}, \qquad H_d = \bigodot_{i \neq d} B_i$$

with $\bigodot$ the Khatri-Rao product: for $A \in \mathbb{R}_+^{I \times r}$
and $C \in \mathbb{R}_+^{J \times r}$, $A \bigodot C$ is the column-wise
Kronecker product, its $k$th column $a_k \otimes c_k$. It arises because the
mode-$d$ unfolding runs the remaining modes' indices together into one, and the
Khatri-Rao product enumerates the corresponding products in that same order.
The component update is then a literal substitution, $X \to X_{(d)}$,
$W \to B_d$, $H \to H_d$:

$$B_d[:,k] \leftarrow \Bigl[\, B_d[:,k] +
  \frac{[X_{(d)}H_d]_k - [B_d H_d^{\mathsf{T}}H_d]_k}{[H_d^{\mathsf{T}}H_d]_{kk}} \,\Bigr]_+$$

Taken literally this is worse than the matrix case: $H_d$ has
$\prod_{i \neq d} n_i$ rows, and forming it costs more than the factorization
it serves. **It is never formed.** The Khatri-Rao product satisfies

$$\Bigl(\bigodot_{i \neq d} B_i\Bigr)^{\mathsf{T}}
  \Bigl(\bigodot_{i \neq d} B_i\Bigr)
  = \mathop{\ast}_{i \neq d} \bigl(B_i^{\mathsf{T}} B_i\bigr)$$

with $\ast$ the entrywise (Hadamard) product. It holds column by column: since
$(a \otimes c)^{\mathsf{T}}(a' \otimes c') = (a^{\mathsf{T}}a')(c^{\mathsf{T}}c')$, the inner product of
columns $k$ and $l$ is $\prod_{i \neq d}(B_i^{\mathsf{T}}B_i)_{kl}$ — the $(k,l)$ entry
of the entrywise product of the small Gram matrices. So the $(r,r)$ matrix the
update needs costs $O(\sum_i n_i r^2)$ instead of
$O(\prod_{i \neq d} n_i \cdot r^2)$.

A sweep cycles the modes, so by the time mode $d+1$ is reached $B_d$ has
changed. The implementation keeps a running Hadamard product over all modes and,
on entering mode $d$, divides out $B_d^{\mathsf{T}}B_d$; after updating it multiplies
back the Gram of the **updated** $B_d$, not the one divided out. Multiplying the
old one back returns the buffer unchanged, freezing it for the whole fit, with
no change of shape to reveal it — measured, that reaches NaN within five
iterations.

This is the whole of the solver's speed: one pass over the data per sweep, and
all remaining work in $(r,r)$ and $(n_d,r)$ spaces.

### 1.4 Where general weights break it

Robust and partially observed factorizations are usually posed by attaching
weights $G_{ij} \ge 0$:

$$J = \sum_{i,j} G_{ij}\bigl(X_{ij} - (WH^{\mathsf{T}})_{ij}\bigr)^2$$

This is exactly where section 1.2 fails. Detaching $XH$ and $H^{\mathsf{T}}H$ from the
component index used associativity; with a general $G$ the products no longer
separate, **the quantities shared across components cease to exist**, and
algorithms for the weighted loss fall back on multiplicative updates, which
converge sub-linearly and are substantially slower.

Target Polish exists to dodge precisely this: it leaves the loss alone and
modifies the *target*, so the fast kernel survives untouched.

### 1.5 Why $G \in \{0,1\}$ escapes

Missing values are the special case $G_{ij} \in \{0,1\}$. Let $M$ indicate the
*observed* entries and minimize

$$J = \bigl\lVert M \ast (X - W H^{\mathsf{T}}) \bigr\rVert_F^2$$

Hold every component but $k$ fixed. Then $b_i$ still appears only in row $i$, so
the problem still separates into $n$ scalar minimizations:

$$b_i = \frac{\sum_j M_{ij} P_{ij} h_j}{\sum_j M_{ij} h_j^2}$$

With $M$ all ones the denominator collapses to $[H^{\mathsf{T}}H]_{kk}$ again. Under a
mask it does not: the curvature seen by row $i$ depends on which of its entries
were observed, so the one scalar becomes a vector with one entry per row. That
change is structural; everything it costs is arithmetic. The alternating
structure is untouched — each $b_i$ remains the exact minimizer of a scalar
problem, so the error still decreases monotonically.

### 1.6 Computing the corrections

Write $M = 1 - Z$ with $Z$ the indicator of the *missing* entries, and $X^0$ for
$X$ with missing entries set to zero. Each sum splits into a sum over all $j$
minus a sum over the missing $j$ alone:

$$\text{numerator}_i = [X^0_{(d)}H_d]_{ik} - [B_d H_d^{\mathsf{T}}H_d]_{ik}
  + \sum_{j\,:\,Z_{ij}=1} (B_d H_d^{\mathsf{T}})_{ij} h_j$$

$$\text{denominator}_i = [H_d^{\mathsf{T}}H_d]_{kk} - \sum_{j\,:\,Z_{ij}=1} h_j^2$$

The leading terms are exactly what the unweighted solver already computes, so
the Khatri-Rao identity still carries them and only the corrections are new.
Both vanish when nothing is missing, recovering the unweighted update exactly.
**Cost is proportional to how much is missing, not to the size of the data** —
$O(|Z| r)$ against $O(nm\,r)$.

The numerator correction is *added* rather than subtracted, which is worth
pausing on since one removes missing entries by adding a term. The data term
needs no correction at all: $X^0$ is already zero wherever nothing was measured.
It is the model term that over-counts, and that term is itself subtracted — so
removing the missing entries from it adds them back.

Two details keep the cost promise: the denominator correction does not involve
$B_d$, so all $r$ are accumulated in one pass before the component loop; and
$(B_d H_d^{\mathsf{T}})$ at the missing entries is carried forward and corrected after
each component rather than recomputed, since only column $k$ has moved. When a
large fraction is missing the corrections stop being sparse and carrying the
masked residual explicitly becomes cheaper; the implementation holds both forms
and dispatches on the fraction missing, the two agreeing to machine precision,
with the crossover measured near 15% on a 4894 × 111 problem at rank 10.

### 1.7 The guarantee is local

The scalar update is well posed only when row $i$ has at least one observed
entry weighted by a nonzero $h_j$. A row with no observed value leaves that row
of $B_d$ undetermined, and the solver warns.

**This is the constraint the robust method's mask has to respect**, and the
reason step 2 of section 2 has a floor at all. A mask built from thresholded
weights has no reason to leave any particular row or column identifiable; left
unguarded it empties lines, and the factors for those lines come out arbitrary.
Measured: without the floor, 7 to 11 columns of a 25-column problem fall below
rank and the fit reaches NRMSE 11.68 — worse than not fitting. The floor is not
a heuristic bolted on; it is this section's precondition, enforced.

### 1.8 What this buys the robust method

**A continuous weight destroys fast-HALS; a binary weight does not.** So if
robust weights can be reduced to a yes/no decision, the outliers can be removed
from the loss itself — where they belong — rather than patched out of the data,
and the fast kernel still applies. That is the entire argument for the design in
section 2: detect with a polished target because detection needs only a ranking,
then threshold to binary because only a binary weight keeps the solver of
sections 1.5 and 1.6, then refit through the mask.

## 2. The method

Three steps.

**1. Detect.** Fit the data with a polished target: a weight in [0, 1] is
derived from the current residual against the *real* data, and the target is
pulled toward its mean where the residual is large,

    DX = avg · (1 − D) + D · X

Ordinary fast-HALS runs against `DX`, and the target is refreshed when it has
moved by more than a threshold, tested on a strided subsample to keep it cheap.
Weights are always computed against `X`, never against `DX`: the model is
fitted to the polished target so it is never dragged onto the outliers, while
the weights are measured against the real data so the outliers stay visible.
That separation is what makes detection work.

This fit is a **detector, not an estimate**, and its factors are discarded. On
column-corrupted data its own NRMSE is 8.39 — worse than not fitting at all —
while its residual ranking is perfect. That is why the method has two fits:
polishing finds the outliers and does not estimate; masking estimates and
cannot find.

**2. Mask.** Threshold the weights at `tau = 1e-2`, then apply a floor: no row
or column may fall below `min(2r, observed_in_line // 2)` surviving entries,
since a line with fewer than *r* entries cannot determine its *r* factor
values. A deficient line gets its best-weighted entries restored, but only
those above 1e-3, so a line corrupt throughout stays empty instead of taking
outliers back.

**3. Refit.** Mark the flagged entries NaN and fit with the missing-value
solver of section 1, from a **fresh random start**.

The weights are recomputed from the refit and the mask rebuilt, stopping as
soon as it repeats, to a cap of 3 rounds — as ISM does in straightening. On
every synthetic case tried the mask settles immediately, so the loop costs one
weight computation rather than a second refit. It is kept because iteration
only ever mattered when round-1 detection was wrong, and mild corruption is
barely explored.

## 3. Four choices that look like mistakes

The cost of the alternative is given so the change can be reverted knowingly.

**Step 3 starts cold, discarding the factors step 1 just computed.** The single
largest error available here. On columns: warm 0.0066 with 60% of replicates
good, cold 0.0059 with 95%. At round 1, from the *identical mask*, warm sits at
0.2862 and cold at 0.0090 — a factor of 30 with nothing differing but the start.
The trap is easy to fall into because the retired second stage was itself a warm
start.

**The scale is `nanmean(E²)`, which the outliers inflate.** Deliberate. These
residuals are heteroscedastic — large entries legitimately carry large residuals
— so a tight robust scale reads honest spread as contamination: a MAD scale
(1.4826 × median|E|) drops 978 of 2,960 clean entries on scattered corruption
and costs an order of magnitude. The scale wants to be generous, and being
contaminated is a cheap way to be generous.

**`tau = 1e-2`, not 0.5, and the window is narrow.** Above about 1e-2 the
threshold condemns honest data once nothing has inflated the scale: on *clean*
data `tau=0.5` trims 416 of 3,000 entries and costs a factor of two, while
`tau=1e-2` trims 82. Below 1e-2, column corruption is missed entirely — a
corrupted column is partly accommodated by the model, so its weights land near
1e-3 rather than the 1e-31 of a scattered outlier. About one order of magnitude
of room, not thirty; it *appears* free if tested only on contaminated data.

**The floor is capped at half the line's observed count.** Uncapped, `2r`
exceeds the line at high rank — at `r=30` on 60 columns the floor would be 60 —
every line is then permanently deficient, the guard restores everything, and
detection returns nothing. Capping on the observed count rather than the
nominal length asks a line with missing data the same proportional question as
a complete one.

## 4. What was measured

Generator: two exponential factor matrices, product, plus uniform noise at 2% of
the mean. Corruption at 12 × max unless stated. NRMSE on uncorrupted entries,
medians over replicates, "good" meaning NRMSE under 0.05.

**Against the alternatives** (`exp1`). Scattered, 40 of 3,000 entries: plain
3.7314, polish-with-old-stage-2 0.0104, best LTS 0.0355 (trim 5%, bimodal, IQR
[0.0103, 1.874]), oracle mask 0.0061, this method 0.0060. Columns, 3 of 25:
plain 0.4299, old stage 2 0.2001, oracle 0.0059, this method 0.0059. Pure LTS
flags **0%** of outliers on columns at every trim fraction: a constant block is
rank-1 and the model absorbs it, median squared residual 1.015e-4 on corrupted
entries against 2.715e-1 on clean — the outliers are the *best-fitting* entries
in the matrix, so ranking residuals cannot see them.

**Across structures** (`exp2`). Eight settings — shapes 500×15 to 40×200, rank 3
and 8, sparse factors, collinear components, 30% noise — both corruption types:
100% of outliers flagged, zero false positives, mask stable after one refit, in
all 16 configurations. Largest margins on sparse factors (0.0035 against 0.2856)
and wide matrices. The one case not beaten is scattered at 30% noise, where
detection is still perfect, so 0.089 is the noise floor rather than a failure.

**Rank and magnitude** (`exp3`). True rank (3, 15) × guessed rank (1, 3, 15, 30)
× magnitude (1.5 to 12 × max). Sensitivity is rank-proof: 100% flagged in every
cell but the guess-1 column rows (99%), so misspecifying the rank by a factor of
15 either way causes no misses. Specificity has a threshold near 3–6 × max for
*scattered* corruption: 0 false positives at 6× and above, 5–24 at 3×, 56–207 at
2×, 156–504 at 1.5× against 11,844 clean entries. Structured corruption shows no
such threshold, at most 14 at 1.5×, because a constant column is systematically
irreconcilable with its neighbors' low-rank structure while a scattered entry at
1.5 × max is within honest variation. The two corruption types are therefore
easy and hard in the *opposite* order from LTS.

**Missing data** (`exp4`). Scattered unaffected to 40% missing. Structured
perfect to 15%, then losing sensitivity: 97% at 30%/rank 3, 85% at 30%/rank 15,
73% at 40%/rank 15. False positives stay at zero, so the failure is missed
outliers — the safer direction, the harder one to notice. The guard is not the
cause: an observed-count floor is identical at 30% and recovers only the worst
cell at 40%.

**Clean data.** With no outliers at all, `robust=True` costs 0.0074 against
0.0061 — 21% — because 82 of 3,000 entries are still trimmed. At the old
`tau=0.5` it was 416 entries and a factor of two.

## 4b. PMC: what real sparse data did

Everything in section 4 is dense synthetic data. PMC is a real sparse
dataset -- 4893 x 111, 91% zeros, max 8.606 against a nonzero median of
0.285 -- and it behaves differently enough to change the advice.

**This is what found the scale bug.** Untouched, with no corruption at all,
the method discarded 18,010 entries -- 36.3% of the nonzero data, against 2.7%
on dense clean data. The cause was structural: a rank-10 model reproduces the
sea of zeros almost exactly, so a `mean(E^2)` taken over *every* entry
collapses, and the threshold then condemns a third of the real values.

Taking the scale over the entries where the data is nonzero fixes it. On a
dense matrix the two sets coincide, so dense results are unchanged entry for
entry; on PMC the figure falls from 36.3% to **4.9%**, and on synthetic data at
70% and 91% zeros over-trimming falls by 3x and 8x. With 200 outliers planted
at 3x the maximum, false positives fall from 2,462 to 54 with detection
unchanged at 100%. The numbers below for the all-entries scale are kept as the
record of what the bug cost.

Nothing in section 4 gave any warning of this, because nothing in section 4 was
sparse. The dense synthetic grid was eight generator settings wide and had no
sparsity axis at all.

**Sensitivity is untouched.** With outliers injected at known positions, 100%
were found in every configuration: 7,061 entries at 2x, 3x, 6x and 12x the
maximum, placed in zero entries and in nonzero entries alike, and smaller
counts down to 200. One start in five failed completely at one setting, which
is the basin problem of section 3 appearing on real data and is what restarts
on the masked objective would address.

**Specificity is worst when there is least to find**, which is the practically
awkward case, and that remains true after the fix: with the corrected scale 200
planted errors still cost 54 honest entries, where 7,061 cost none. The scale's
generosity is proportional to the contamination, so the method over-trims
exactly when contamination is light. (Before the fix the same figures were
2,502 and none.)

**ISM cannot use it directly.** ISM embeds the views in a tensor, so the
internal fits meet the matrices-only guard. Outliers can still be removed
before ISM is fitted, by masking the entries a robust fit of the concatenated
views rejects; that work is ongoing and is kept with the PMC project.

**The open problem** this leaves is that `tau` is a constant compared against a
scale that depends on how well the model fits, and on sparse data it fits very
well. Making the threshold scale with the fit is what would let this work
outside dense data.

## 5. Limits

- Sparse data over-trims more than dense: 4.9% of the nonzero entries on PMC
  with no corruption present, against 2.7% on dense clean data (section 4b).
  That is after taking the scale over nonzero entries; before, it was 36%.
- Synthetic data apart from PMC, and one generator family.
- Matrices only. Not one tensor tested; the public path raises on `ndim > 2`.
- Specificity degrades below about 3 × max for scattered corruption.
- Structured corruption plus heavy missingness loses sensitivity from about 30%.
- 21% accuracy cost on clean data.
- NRMSE is scored against the noisy matrix rather than the noise-free
  structure, so a model fitting the noise scores better. Immaterial at 2% noise
  and small rank; it flatters over-specified fits at rank 15.
- The mask is computed and discarded. The entries that were rejected — the
  thing a user most wants to see — are not yet exposed.

## 6. Findings that were overturned

Recorded because half the value of writing this down is knowing which
conclusions came from a single run. Each was believed for under an hour.

- **MAD scaling looked essential on columns** (27× against 13.4×) and harmful on
  scattered. Both were artifacts of the warm start.
- **The mean scale looked like a defect.** It is load-bearing.
- **Iteration looked decisive**, converging 1402 → 361 → 360 dropped entries.
  With a cold start, round 1 is already exact and iteration is inert.
- **Refreshing the scale across rounds was predicted to snowball.** It relaxes
  instead, 1402 → 850, and then stalls at 45% good — which is its real failure.
- **Under-ranking the detector looked dangerous**, then safe (100% caught, 0
  false at rank 3 against a true 15), then costly below 3 × max.
- **nndsvd looked 15× worse than random.** True only with a warm refit.
- **The guard was blamed for the missing-data degradation.** It is not.
- **`tau` looked free across thirty orders of magnitude.** It has about one, and
  the appearance came from testing it only on contaminated data.
- **Huber and L21 looked retireable on their old numbers.** With the new second
  step Huber *improves* 16× on scattered; L21 diverges (33.79, and 3834 with
  missing data) because a column-wise weight and an elementwise mask are the
  wrong shapes for each other. Both retired anyway, on simplicity, and they
  remain in the Advestis repository.

## 7. Relation to the published description

The Advestis note describing Target Polish presents a second stage refitting
against the true data under weighted multiplicative rules with the weights held
fixed. That stage is gone: once the weights are binary, section 1 applies and
the masked fast-HALS estimates directly. Measured on columns, the
multiplicative refit reaches 0.2001 where the masked refit reaches 0.0059.

*Version 2.5.0 (27 December 2026) changed the default threshold for
matrices, the start of the second stage, the second-stage solver for
matrices and the check on held-out entries. See section 16 of
`DECISIONS.md`; the paper, kept outside this repository until it is posted, describes the
method as it now stands.*

## 8. Next

1. Inject outliers at known positions into the real PMC views and score
   detection there — real structure, known ground truth. PMC is near 15%
   missing, inside the safe region.
2. Test a tensor, and lift the `ndim > 2` raise if it holds.
3. Expose the mask as a fitted attribute.
4. L21 with a *column-wise* mask, the one untested idea that might beat CIM on
   structured corruption.

## 9. The restore cutoff, and sparse column corruption

Found and fixed on 24 Dec 2026, after 2.2.1 was otherwise settled.

Sparse data here means sparse *by construction* -- sparse factors, so the
product is genuinely low rank and mostly zero. Zeroing entries at random on
top of a rank-3 product does not give sparse low-rank data: it gives a matrix
needing rank 21 for 99% of its Frobenius norm, which no rank-3 fit can
reproduce, robust or not (an ordinary fit on such clean data scores 0.7115).
That generator was tried first and its results were discarded.

On data sparse by construction, with 3 of 25 columns corrupted at 12x the
maximum, detection caught only 95% of the outliers and the refit landed at
0.1237, where the same refit handed a perfect mask reached 0.0035. The
survivors numbered exactly `2 * n_components` per corrupted column -- 6 at
rank 3, 10 at rank 5 -- which is the observed-count floor, restoring the
entries it is written to restore.

The floor is guarded: it may not restore an entry whose weight is below
`_MIN_RESTORE_WEIGHT`, so that "a line that is corrupt throughout stays empty
rather than having outliers pushed back into it". The guard was calibrated
against scattered outliers, whose weights land near 1e-31, where 1e-3 sits far
below anything condemned. Corruption that fills a line behaves differently:
the model partly accommodates it, so its weights land just *under* the
threshold -- measured at 9.65e-03 against `tau` = 1e-2 -- above the constant,
and so the guard let them through. On dense data the same corruption produces
weights far below 1e-3, the guard holds, all 24 corrupted columns are emptied,
and the dense case works. That asymmetry was the whole of the defect.

The fix is to take the cutoff as `max(_MIN_RESTORE_WEIGHT, tau)`: an entry the
threshold condemned is never restored, whatever the scale of its weight. That
removes this failure mode. Over the true-rank x guessed-rank design it raises
the *median* sensitivity on sparse column corruption from 75-95% to 100%,
changes the twelve cells not involving sparse column corruption by nothing to
four decimals, and adds no false positive anywhere.

### It does not make the case work

Read over ten replicates and reported as the worst case rather than the
median, sparse data with structured outliers still fails outright:

| magnitude | true | guess | min caught | max false | worst NRMSE | reps failing |
|-----------|------|-------|------------|-----------|-------------|--------------|
|        3x |    3 |     3 |         0% |         0 |      0.3443 |      4 of 10 |
|        3x |    3 |    15 |         0% |         0 |      0.0028 |      4 of 10 |
|       12x |    3 |     3 |         0% |         0 |      0.4294 |      4 of 10 |
|       12x |    3 |    15 |         0% |         0 |      0.0028 |      4 of 10 |
|       12x |   15 |    15 |       100% |         0 |      0.0400 |      0 of 10 |

Four replicates in ten catch nothing at all whenever the true rank is low.
The median over the same ten reads 100%, which is how the earlier table in
this section came to claim the case was fixed. It is not.

The cause is not that the model absorbs the corruption. Residuals on
corrupted entries run 1e6 to 1e9 times the clean ones in every replicate,
failures included: the detector sees them. The weights straddle the
threshold. Successes carry median weights of 3.6e-03 to 9.6e-03 on corrupted
entries, failures 1.2e-02 to 1.9e-02, and `tau` is 1e-2, cutting through the
middle of that distribution.

What puts them there is the scale. `exp(-E^2/scale)` takes `scale` as the
*mean* squared residual over live entries, and live excludes the zeros
(section 4b). On sparse data that shrinks the denominator: 360 corrupted
entries among roughly 1,800 live is 20%, and since they carry essentially the
whole squared residual, `E^2/scale` lands near 5 and the weight near
`exp(-5)`, which is 7e-03. The outliers set the threshold that judges them.
How far above or below 1e-2 it lands then turns on how many clean entries
happen to be nonzero in that replicate, which is why it is four in ten rather
than all or none.

A median-based scale was tried, `median(E^2)/0.4549`, and fails the other way.
It reaches 100% sensitivity everywhere by condemning everything: up to 2,207
false positives and NRMSE up to 251 on cases the mean scale fits to 0.003. In
a well-fit NMF most residuals are near zero, so the median is near zero, the
scale with it, and honest entries collapse along with the outliers. The
Gaussian constant does not transfer to this residual distribution.

So the mean scale is too permissive here and the median too aggressive. A
scale that resists the outliers without condemning clean data -- a trimmed
mean, or that constant calibrated against these residuals rather than assumed
-- is the open problem. Until it is solved, sparse data with structured
outliers is outside what this feature handles.

### The floor is gone

Proposed on 24 Dec 2026: drop both row/column parameters and replace them with
a single `MINIMUM_N_PER_ROW_COLUMN`, default 3, on the reasoning that the
coupled pair was too complex and that the simpler rule might fix sparse
structured corruption.

It does not fix it, and the prediction that it would not was made before the
run: in the failing replicates the corrupted entries are never flagged at all,
their weights sitting at 1.2e-02 to 1.9e-02 against a `tau` of 1e-2. The floor
and its guard act only on entries the threshold has already condemned, so no
value of either can reach entries that passed it. Measured over ten
replicates, worst case:

| data   | kind | true | guess | current          | min 3, no guard  |
|--------|------|------|-------|------------------|------------------|
| sparse | col  |    3 |     3 | 0%,   0, 0.4294  | 0%,   0, 0.4294  |
| sparse | col  |   15 |    15 | 100%, 0, 0.0400  | 98%,  0, 0.0456  |
| dense  | col  |    3 |     3 | 100%, 0, 0.0067  | 98%,  0, 0.0817  |
| dense  | col  |    3 |    15 | 100%, 0, 0.0043  | 98%,  0, 0.0049  |
| dense  | col  |   15 |    15 | 100%, 0, 0.0105  | 98%,  0, 0.0134  |

Scattered corruption is unchanged everywhere. Structured corruption loses two
points of sensitivity on dense data, because without a weight guard the floor
restores 3 outliers per corrupted column; at rank 3 that costs a factor of
twelve in accuracy.

The simplification was taken anyway, in a stronger form, because the
restoration had already become unreachable when the guard was raised to
`max(_MIN_RESTORE_WEIGHT, tau)`. That is provable rather than measured:
`keep` is `D >= tau`, so every entry the threshold excludes has `D < tau` and
can never clear a cutoff of `tau` or above. Both parameters are therefore
gone and `_mask_from_weights` is its first line, `(D >= tau) & observed`. The
51 tests pass unchanged, as they must for a transformation that provably
cannot alter the result.

A line may now be left empty. That is not new: under the guard, dense
structured corruption already emptied all 24 corrupted columns, and that case
is among the validated ones. A weight rule that is not a bare threshold would
need the floor back, and its guard rethought alongside.

Still open: detection occasionally missing an entire corrupted column at 52%
zeros (survivors of 120 in the table above) is not the floor's doing and has
not been diagnosed.

## 10. What the package actually does, measured through the package

Every figure in sections 1 to 9 came from a hand-rolled replication of the
pipeline, not from `EnAInem(robust=True)`. The two differ, and the difference
was a defect: the harness started stage 1 from a random point, while the
estimator starts it from `init`, default `nndsvd` -- an SVD of the corrupted
matrix. Over 40 replicates at rank 3 with scattered outliers, that start
missed outliers in 6 of 40 replicates on sparse data and 5 of 40 on dense,
falling to 90% caught, where a random start missed none in 40 of either. The
iteration schedule was ruled out first: the harness gives 100% at both 12x40
and 1x200.

Stage 1 is a detector and must not start from an SVD of the data it screens.
The refit is the mirror image and keeps `nndsvd`, because by then the flagged
entries are masked out and the SVD is of cleaned data. Detector random, refit
nndsvd.

With that corrected, the table below is `EnAInem(robust=True)` at its
defaults, 20 replicates per cell, worst case rather than median:

| data   | kind       | true | guess | fails/20 | min caught | max false | worst NRMSE |
|--------|------------|------|-------|----------|------------|-----------|-------------|
| dense  | scattered  |    3 |     3 |        0 |       100% |         0 |      0.0070 |
| dense  | scattered  |    3 |    15 |        0 |       100% |         0 |      0.0051 |
| dense  | scattered  |   15 |     3 |        0 |       100% |         0 |      0.4802 |
| dense  | scattered  |   15 |    15 |        0 |       100% |         0 |      0.0239 |
| dense  | structured |    3 |     3 |        0 |       100% |         0 |      0.0068 |
| dense  | structured |    3 |    15 |        0 |       100% |         0 |      0.0050 |
| dense  | structured |   15 |     3 |        0 |       100% |         0 |      0.4808 |
| dense  | structured |   15 |    15 |        0 |       100% |         0 |      0.0276 |
| sparse | scattered  |    3 |     3 |        0 |       100% |         0 |      0.0795 |
| sparse | scattered  |    3 |    15 |        0 |       100% |         0 |      0.0032 |
| sparse | scattered  |   15 |     3 |        0 |       100% |         0 |      0.6568 |
| sparse | scattered  |   15 |    15 |        0 |       100% |         0 |      0.0501 |
| sparse | structured |    3 |     3 |       12 |         0% |         0 |      0.4889 |
| sparse | structured |    3 |    15 |       12 |         0% |         0 |      0.0029 |
| sparse | structured |   15 |     3 |        0 |       100% |         0 |      0.6390 |
| sparse | structured |   15 |    15 |        0 |       100% |         0 |      0.0539 |

Twelve of sixteen cells are clean. The figures near 0.48 to 0.66 at a guessed
rank of 3 against a true rank of 15 are under-ranking, with detection at 100%
in every one of them, and are unrelated to robustness.

The remaining failure is narrower than section 9 reported: sparse structured
corruption fails only at *low true rank*, and is clean at true rank 15. That
is the mechanism of section 9 confirmed rather than restated. The failure
needs the clean data to be fitted very well, so that the corrupted entries
command almost the whole mean squared residual and inflate the scale that
judges them. At true rank 15 the honest residuals are large enough to hold the
scale up by themselves, and detection is perfect.

### Restarts belong in the refit, not in stage 1

Consensus over several random stage-1 starts -- flag an entry if at least 3 of
5 starts flag it -- was measured and buys nothing: it matches a single random
start to four decimals on both scattered cases (0.0057 sparse, 0.0065 dense)
for five times the stage-1 cost, and changes nothing on sparse structured
corruption, where every start misses together because the failure is
systematic rather than a bad basin.

Selection among stage-1 starts is in any case ill posed. Each start converges
to a different weight field, hence a different polished target, so their
losses are computed against different data and a start that flags more is
rewarded for explaining less. Selecting instead on the refit's loss over kept
entries repeats the error that section 4 records for `relative_error`:
different masks are different entry sets, and discarding more always fits the
remainder better. Only a fixed kept-count makes stage-1 losses comparable,
which reintroduces the trim fraction that Target Polish exists to avoid.

Refit restarts are the opposite case and are well posed: every restart shares
one mask, so the masked objective is over one entry set and the comparison is
valid. The evidence that they are wanted is in the table above -- sparse
scattered at rank 3 reaches 0.0795 in its worst replicate against a typical
0.0057, with detection perfect, which is the refit landing badly once in 20.

