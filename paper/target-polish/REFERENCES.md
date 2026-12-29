# References of the paper and supplement: what each is cited for, and how it was checked

Checked on 27 December 2026; works 22 to 27 were added and checked on 28 December
2026; six works were removed on 29 December 2026 (listed below); work 28 was added on 29 December 2026 at Paul's request. The table covers the 28 works cited in `main.tex` and `supplement.tex`. "M" is the main text, "S" the supplement.

How to read the last two columns:

- **Record**: the DOI was resolved against Crossref and the title, first author
  and year match. None of the records is flagged as retracted.
- **Content**: what was read to check that the work says what it is cited for.
  "Abstract" means the abstract; "summary of full text" means an automatic
  summary of the full text, not the text itself; "secondary" means the
  description given by later papers or by an official page; "none" means that
  nothing beyond the record was read.

No paper was read in full for this check. An exact number or condition taken
from one of these works should be confirmed in the work itself.

## Cited works

| # | Reference | DOI | Cited in | Cited for | Content checked | Finding |
|---|---|---|---|---|---|---|
| 1 | Paatero and Tapper 1994, Environmetrics | 10.1002/env.3170050203 | M Introduction | Origin of non-negative factorization | Abstract | Applies. Factor analysis with non-negative factors, weighted by the error estimates of the data. |
| 2 | Lee and Seung 1999, Nature | 10.1038/44565 | M Introduction | Origin of NMF; parts-based factors | Abstract | Applies. Non-negativity allows only additive combinations, which gives a parts-based representation. |
| 3 | Cichocki, Zdunek and Amari 2007, LNCS 4666 | 10.1007/978-3-540-74494-8_22 | M Introduction, 2.2 | Hierarchical alternating least squares (HALS) | Abstract | Applies. Alternating least squares algorithms for NMF, extended to three-way tensors, obtained by minimizing local cost functions one by one. |
| 4 | Cichocki and Phan 2009, IEICE Trans. Fundamentals | 10.1587/transfun.E92.A.708 | M Introduction, 2.2 | Extension to tensors; fast-HALS | Abstract | Applies. Local algorithms for NMF and NTF named Hierarchical Alternating Least Squares. |
| 5 | Du, Li and Shen 2012, IEEE ICDM | 10.1109/ICDM.2012.39 | M Introduction, 2.2, 6; S5 | Correntropy (CIM) weights; weighted fit by multiplicative updates; number of components set to the number of classes on ORL | Summary of full text | Applies. CIM-based robust NMF by half-quadratic minimization. On ORL (400 images, 40 people) the number of components is set to the number of clusters; the value 40 follows from that rule and is not printed. |
| 6 | Green 1984, J. R. Stat. Soc. B | 10.1111/j.2517-6161.1984.tb01288.x | M Introduction | Reweighting of residuals (Huber) by iteratively reweighted least squares | Summary and first page | Applies. Iteratively reweighted least squares, including resistant alternatives. Pages 149-192 include the printed discussion; Crossref lists 149-170. |
| 7 | Kong, Ding and Huang 2011, ACM CIKM | 10.1145/2063576.2063676 | M Introduction | Robust NMF with the L2,1 norm | Abstract | Applies. Robust NMF with an L2,1-norm loss and a convergent algorithm. |
| 8 | Guan et al. 2019, IEEE Trans. Pattern Anal. Mach. Intell. | 10.1109/TPAMI.2017.2777841 | M Introduction | Robust NMF with a truncated Cauchy loss | Abstract and introduction (preprint) | Applies. Truncated Cauchy loss, optimized by half-quadratic programming. |
| 9 | Févotte and Dobigeon 2015, IEEE Trans. Image Process. | 10.1109/TIP.2015.2468177 | M Introduction | Outliers modeled as a separate sparse term | Abstract and first page (preprint) | Applies. A sparse non-negative residual term accounts for outliers, with a group-sparse constraint. |
| 10 | Candès, Li, Ma and Wright 2011, J. ACM | 10.1145/1970392.1970395 | M Introduction | Robust PCA: low-rank part plus sparse part | Abstract (preprint) | Applies. Recovery of a low-rank and a sparse component when entries are arbitrarily corrupted. |
| 11 | Liu, Pokharel and Príncipe 2007, IEEE Trans. Signal Process. | 10.1109/TSP.2007.896065 | M 2.2 | Correntropy | Abstract | Applies. Properties of correntropy and its relation to M-estimation. |
| 12 | Hong, Kolda and Duersch 2020, SIAM Review | 10.1137/18M1203626 | M 2.2 | Tensor decomposition under other losses, fitted by gradient-based methods | Abstract (preprint) | Applies. Losses beyond the squared error, fitted through a gradient framework with standard optimization methods. |
| 13 | Gabriel and Zamir 1979, Technometrics | 10.1080/00401706.1979.10489819 | M 3.3 | Weighted low-rank fits need their own iterative schemes | Abstract | Applies. Low-rank approximation with any weights, by iterative criss-cross regressions. |
| 14 | Acar, Dunlavy, Kolda and Mørup 2011, Chemom. Intell. Lab. Syst. | 10.1016/j.chemolab.2010.08.004 | M 3.3 | Tensors with missing entries fitted by gradient-based optimization of the weighted loss | Abstract (preprint) | Applies. Weighted least squares on the known entries, solved by a first-order method (CP-WOPT). |
| 15 | Zhang, Wang, Ford and Makedon 2006, SIAM SDM | 10.1137/1.9781611972764.58 | M 3.3; S1.1 | Expectation-maximization treatment of missing entries in NMF | Abstract | Applies. Two variants for incomplete matrices, one based on the EM procedure and one weighted. |
| 16 | Boutsidis and Gallopoulos 2008, Pattern Recognit. | 10.1016/j.patcog.2007.09.010 | M 3.5; S1.4 | NNDSVD initialization | Abstract | Applies. NNDSVD, an initialization of NMF by two SVD steps, suited to sparse factors, with variants for dense factors. |
| 17 | Owen and Perry 2009, Ann. Appl. Stat. | 10.1214/08-AOAS227 | M 3.5 | Holding out part of a matrix to judge a factorization, for choosing its rank | Abstract (preprint) | Applies as worded. A set of rows and a set of columns are held out, to choose the rank of an SVD or an NMF. It is not a check of a single fit. |
| 18 | Samaria and Harter 1994, IEEE Workshop Appl. Comput. Vis. | 10.1109/ACV.1994.341300 | M 6 | The ORL database of faces | Secondary (database README) | Applies. The database README names this paper as the reference to cite. |
| 19 | Rousseeuw 1984, J. Am. Stat. Assoc. | 10.1080/01621459.1984.10477105 | M Discussion | Trimmed estimators in robust regression | Summary of full text | Applies. Section 4 defines least trimmed squares, the sum of the smallest squared residuals, next to least median of squares. |
| 20 | Salmi, Richter and Koivunen 2009, IEEE Trans. Signal Process. | 10.1109/TSP.2009.2027740 | M 3.5; S1.4 | Sequential unfolding SVD, of which the tensor start is a truncated non-negative variant | Abstract | Applies. An SVD is applied sequentially to the unfolded tensor reshaped from the right singular vectors of the previous mode; the tensor is described as a sum of rank-one terms. |
| 21 | Batselier, Liu and Wong 2015, SIAM J. Matrix Anal. Appl. | 10.1137/141000658 | M 3.5; S1.4 | The same construction, as the tensor-train rank-1 SVD | Abstract and a later paper's description | Applies. Decomposes a real tensor into a finite sum of orthonormal rank-one terms through SVDs; a later paper describes the steps as the SVD of an unfolding followed by SVDs of the reshaped right singular vectors. |
| 22 | Srebro and Jaakkola 2003, Proc. ICML, 720-727 | none (AAAI Press proceedings; pages from the DBLP-based listings) | M 2.2, Discussion; S6 | Weighted low-rank approximation by expectation-maximization: blend of the data with the current fit, then an unweighted approximation; weights known in advance | Summary of full text (authors' copy) | Applies. The target is W x A + (1 - W) x X_t with weights scaled to [0, 1], followed by an unweighted rank-k approximation; weights are inputs (inverse noise variances, or 0/1 for missing entries). A separate section on logistic models recomputes weights from the current iterate; no robust loss is discussed. |
| 23 | Hastie, Mazumder, Lee and Zadeh 2015, J. Mach. Learn. Res. 16, 3367-3402 | none (JMLR) | M 2.2 | Fast alternating least squares with missing entries: filled-in matrix written as sparse plus low-rank | Summary of full text | Applies. softImpute-ALS fills the missing entries with the current estimate and writes the result as a sparse part on the observed entries plus the low-rank product. |
| 24 | Yang and Feng 2023, Adv. Comput. Math. 49, 24 | 10.1007/s10444-023-10014-6 | M 2.2 | Robust tensor decomposition by half-quadratic minimization, Cauchy loss | Abstract (arXiv 2005.00998) | Applies. Orthogonal CP model with a Cauchy loss, solved by a half-quadratic alternating direction method of multipliers. Each subproblem has a closed form; the abstract gives no cost per iteration; no non-negativity. |
| 25 | He and Atia 2023, Proc. UAI, PMLR 216, 860-869 | none (PMLR) | M 2.2 | Robust tensor decomposition by half-quadratic minimization, correntropy loss | Summary of full text | Applies. Tensor-ring decomposition with a correntropy loss; half-quadratic form with a weight tensor re-estimated at every iteration; weighted subproblem solved by scaled steepest descent. Speed comes from a fast computation of the Gram matrix of the cores and from sampling for the gradient; factors are not constrained to be non-negative; running times are compared with other tensor-ring methods only. |
| 26 | Rousseeuw and Van den Bossche 2018, Technometrics 60, 135-145 | 10.1080/00401706.2017.1340909 | M 2.2 | Detection of individual deviating cells | Summary of full text (arXiv 1601.07251) | Applies. Each cell is compared with its prediction from correlated columns; flagged cells can be imputed or set to missing. |
| 27 | Hubert, Rousseeuw and Van den Bossche 2019, Technometrics 61, 459-473 | 10.1080/00401706.2018.1562989 | M 2.2 | Principal component analysis after cellwise detection, with imputation of flagged and missing cells | Summary of full text (arXiv 1806.00954) | Applies. Starts with the detector of work 26, imputes flagged cells and missing values, then fits a PCA that re-imputes them iteratively; also handles rowwise outliers. |
| 28 | Hou, Chu and Liao 2024, IEEE Trans. Knowl. Data Eng. 36(1), 77-89 | 10.1109/TKDE.2023.3279369 | M 1 | A direct proof that the whole sequence of fast-HALS iterates converges to a stationary point | Abstract (institutional record of the paper, read on 29 December 2026) | Applies. The paper studies the convergence of Fast-HALS and gives a simplified proof of strong convergence, the entire sequence converging to a stationary point; the earlier proof went through a more general framework. |

## References removed on 29 December 2026

These had been checked and applied. They were removed to shorten the main text,
with the clause or sentence that cited them, and their entries were removed
from `main.bib`.

| Reference | Was cited for | What became of the sentence |
|---|---|---|
| Berry et al. 2007, Comput. Stat. Data Anal. | Uses of NMF (text, spectra) | The clause on the uses of NMF was removed |
| Guillamet and Vitrià 2002, LNCS 2504 | Uses of NMF (images) | Same clause |
| Kim, He and Park 2014, J. Global Optim. | Review of HALS among block coordinate descent methods | Sentence removed |
| Gillis and Glineur 2012, Neural Comput. | Acceleration of HALS | Same sentence |
| Hamza and Brady 2006, IEEE Trans. Signal Process. | Robust NMF with a cost function from robust statistics | Clause removed; the sentence keeps the truncated Cauchy loss and the sparse outlier term |
| Kim and Choi 2009, IEEE ICASSP | Weighted NMF fitted by its own iterative scheme | Citation removed; Gabriel and Zamir 1979 remains for the same statement |

## References dropped on 27 December 2026

These were cited and then removed because their content could not be fully
checked, or did not fit the sentence that cited them. Their entries were
removed from `main.bib`.

| Reference | Was cited for | Reason | What replaced it |
|---|---|---|---|
| Devarajan 2008, PLoS Comput. Biol. | Uses of NMF | A review of NMF in computational biology, a field the sentence did not name | Nothing. The sentence now reads "text, images, and spectra". |
| Cichocki, Zdunek, Phan and Amari 2009, Wiley (book) | Extension to tensors; HALS | Book, content not checked | Cichocki and Phan 2009 for tensors; Cichocki, Zdunek and Amari 2007 for HALS |
| Hampel, Ronchetti, Rousseeuw and Stahel 1986, Wiley (book) | Huber weight | Book, content not checked | Green 1984 in the Introduction; no citation at the formula in the Discussion |
| Kruskal 1977, Linear Algebra Appl. | Conditions for uniqueness of a three-way decomposition | Checked only through later papers | Nothing. The clause that cited it was removed. |
| Kolda and Bader 2009, SIAM Review | Tensors, general reference | Abstract could not be read | Nothing |
| Gillis 2020, SIAM (book) | NMF, general reference | Book, content not checked | Nothing |

The citation of Cichocki and Phan 2009 was also removed from one sentence of
Section 2.2, on the cost of the tensor Gram matrix, which its abstract does not
state. The cost given there is elementary and stands without a citation.

## Remaining caveats

- **Du 2012 (#9)** was checked through an automatic summary of its full text.
- **Samaria and Harter 1994 (#24)** is cited as the reference of the database,
  on the word of the database's own README; the paper was not read.
- **Green 1984 (#10)** now carries the citation for Huber weighting alone. Its
  summary covers robust and resistant alternatives by reweighting; the Huber
  weight itself was not located in the text.

## Entries of `main.bib` that are not cited

| Entry | DOI | Note |
|---|---|---|
| Badeau, Bertin and Vincent 2011, IEEE ICASSP | 10.1109/ICASSP.2011.5946752 | DOI and pages corrected on 27 December 2026. |
| Fogel et al. 2024, Artif. Intell. Health (Integrated Sources Model) | 10.36922/aih.3427 | Record confirmed. |
| Wang et al. 2019, Front. Genet. | 10.3389/fgene.2019.01054 | Volume corrected. |
| Ho 2008, PhD thesis, Université catholique de Louvain | none | Not checked. |
| Fogel, Geissler and Luta 2025, arXiv:2507.10484 | 10.48550/arXiv.2507.10484 | Version 1 of this paper. Not to be cited. |

## Corrections made to `main.bib` on 27 December 2026

- Du 2012: the DOI pointed to another paper of the same conference; corrected to 10.1109/ICDM.2012.39.
- Guillamet 2002: authors corrected to Guillamet and Vitrià, volume to LNCS 2504, DOI to 10.1007/3-540-36079-4_29.
- Badeau 2011: DOI and pages corrected.
- Wang 2019: volume and article number corrected.
- Samaria 1994 and the Cichocki 2009 book: DOI added.

## What this check does not cover

No literature search was run for recent methods that compete with the Target
Polish (a two-stage "detect, then refit through a mask" factorization, or a
robust non-negative tensor factorization). That search remains to be done.
