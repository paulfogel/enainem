#!/usr/bin/env Rscript
#
# PMC through the enainem R package -- an end-to-end check on real data.
#
# Rebuilds the two views of the PMC analysis in R, fits ISM through the R
# wrapper, and checks the result against the figure the Python notebook
# produces (0.7438). Then runs two bootstrap replicates, which is enough to
# show that refitting on resampled rows works from R; the published analysis
# uses 100.
#
# Run it with the path to SupplementaryMaterial.csv, the supplementary file of
# the PMC study (published; not shipped with the package, at 11 MB):
#
#     Rscript pmc_check.R /path/to/SupplementaryMaterial.csv
#
# Or, from an installed package:
#
#     Rscript "$(Rscript -e 'cat(system.file("examples/pmc_check.R", package="enainem"))')" data.csv
#
# It needs the enainem R package and its Python backend:
#
#     remotes::install_github("paulfogel/enainem", subdir = "r-package")
#     Rscript -e 'library(enainem); install_enainem()'
#
# If enainem is already installed for some Python on your system, the package
# finds it: no configuration needed.
#
# The preprocessing deliberately mirrors pandas rather than being written the
# way one would write it in R, because the point is to compare like with like.
# Two of its quirks matter and are commented where they arise.

suppressPackageStartupMessages(library(enainem))

K           <- 10
TOL         <- 1e-6
SEED        <- 2
EXPECTED    <- 0.7438   # the Python notebook's reference relative error
N_BOOT      <- 2
BOOT_SEED   <- 20260825

args <- commandArgs(trailingOnly = TRUE)
CSV  <- if (length(args) >= 1) args[1] else "SupplementaryMaterial.csv"
if (!file.exists(CSV))
  stop("cannot find ", CSV, "\nUsage: Rscript pmc_check.R <SupplementaryMaterial.csv>")
if (!enainem_available()) {
  stop("The Python backend is not visible to reticulate. Run install_enainem() ",
       "once, or point reticulate at a Python that has enainem installed.")
}
b <- enainem_backend()
cat("backend: enainem", b$version, "via", b$python, "\n\n")

# The notebook silences Python warnings; match it, or every fit prints nine
# ConvergenceWarning lines (max_iter is 200 by design here). This has to come
# after the backend is settled: it starts Python.
reticulate::py_run_string("import warnings; warnings.filterwarnings('ignore')")

## ---------------------------------------------------------------- the data

# The file carries a UTF-8 byte order mark, which pandas strips silently and
# read.csv does not: without the sub() below the first column comes back named
# "<BOM>Gender" and every lookup on Gender fails. Do NOT reach for
# fileEncoding = "UTF-8-BOM" instead -- that opens a re-encoding connection,
# which dies on the first non-ASCII character under a C locale and silently
# truncates the read.
# na.strings matters too: read.csv leaves an empty field as "", where pandas
# makes it NaN. Without this the unnamed conditions survive the filter below
# and contribute rows that the Python analysis excludes.
df <- read.csv(CSV, check.names = FALSE,
               stringsAsFactors = FALSE, na.strings = c("", "NA"))
names(df) <- sub("^\xef\xbb\xbf", "", names(df), useBytes = TRUE)
names(df)[names(df) == "Pre-existing medical condition"] <- "PMC"

# Quirk 1. pandas groupby drops any row whose key is missing, so associations
# with no condition name are silently excluded. aggregate() does the same by
# default, but state it rather than rely on it.
keyed <- df[!is.na(df$Gender) & !is.na(df$PMC) & !is.na(df$Cancer), ]
cat(sprintf("associations: %d, of which keyed on a named condition: %d\n",
            nrow(df), nrow(keyed)))

grouped <- aggregate(HR ~ Gender + PMC + Cancer, data = keyed, FUN = mean)

# Quirk 2. The row index comes from the RAW column, not the grouped one, so it
# keeps a condition that appears only in rows dropped above -- an all-zero row
# that reaches the fit. unique() preserves order of appearance, as pandas does.
all_conditions <- unique(df$PMC)
cat(sprintf("conditions (rows): %d, including %d with no name\n",
            length(all_conditions), sum(is.na(all_conditions))))

build_view <- function(sex) {
  sub <- grouped[grouped$Gender == sex, ]
  sites <- sort(unique(sub$Cancer))          # pandas pivot sorts its columns
  M <- matrix(0, nrow = length(all_conditions), ncol = length(sites),
              dimnames = list(as.character(all_conditions), sites))
  ri <- match(sub$PMC, all_conditions)
  ci <- match(sub$Cancer, sites)
  M[cbind(ri, ci)] <- sub$HR                 # absent pairs stay 0, as fillna(0)
  # Positive part of the log hazard ratio: protective associations contribute
  # nothing, so the factorization sees only elevated risk.
  M[] <- ifelse(M >= 1, log(M), 0)
  M
}

male   <- build_view("Male")
female <- build_view("Female")

cat(sprintf("\n%-7s %4d x %3d   sum %.10f   nonzero %d\n", "male",
            nrow(male), ncol(male), sum(male), sum(male != 0)))
cat(sprintf("%-7s %4d x %3d   sum %.10f   nonzero %d\n", "female",
            nrow(female), ncol(female), sum(female), sum(female != 0)))
cat("\nexpected from Python:\n")
cat("male    4894 x  54   sum 10523.8596145270   nonzero 24615\n")
cat("female  4894 x  57   sum  9860.9002280275   nonzero 25005\n")

ok_pre <- isTRUE(all.equal(sum(male),   10523.8596145270, tolerance = 1e-9)) &&
          isTRUE(all.equal(sum(female),  9860.9002280275, tolerance = 1e-9)) &&
          sum(male != 0) == 24615L && sum(female != 0) == 25005L
cat(if (ok_pre) "\nPREPROCESSING MATCHES\n" else
    "\nPREPROCESSING DIFFERS -- the fit below is not comparable\n")

## ------------------------------------------------------------ reference fit

# Naming the views names the loadings in the result, which is worth doing on
# anything you will read later.
X <- list(male = male, female = female)

cat("\nfitting ISM, 10 components ...\n")
elapsed <- system.time(
  ref <- ism(X, n_components = K, n_embed = K, tol = TOL, random_state = SEED)
)[["elapsed"]]

cat(sprintf("relative_error = %.6f   (Python gives %.4f)   [%.0fs]\n",
            ref$relative_error, EXPECTED, elapsed))
ok_fit <- abs(ref$relative_error - EXPECTED) < 5e-5
cat(if (ok_fit) "REFERENCE FIT MATCHES\n" else "REFERENCE FIT DIFFERS\n")

# The R result is NOT shaped like the Python one: there is no $B. The wrapper
# returns $metascores, $factors (the shared-mode list, length 1 here),
# $loadings (one per view), $hhii, $relative_error, $n_components, $n_iter
# and $call. Anyone porting from the notebook will reach for $B[[1]] and get
# NULL.
cat("\nresult fields:", paste(names(ref), collapse = ", "), "\n")

meta  <- ref$metascores
map_m <- ref$loadings[[1]]

# Carrying dimnames through is R-side behavior with no Python counterpart, so
# it is the thing most worth checking from here.
cat(sprintf("metascores   %d x %d   rownames: %s   colnames: %s\n",
            nrow(meta), ncol(meta),
            if (is.null(rownames(meta))) "none" else "carried",
            if (is.null(colnames(meta))) "none" else colnames(meta)[1]))
cat(sprintf("loadings     %s\n", paste(names(ref$loadings), collapse = ", ")))
cat(sprintf("male view    %d x %d   rownames: %s\n", nrow(map_m), ncol(map_m),
            if (is.null(rownames(map_m))) "none" else "carried"))
if (!is.null(rownames(meta)))
  cat("first conditions:", paste(head(rownames(meta), 2), collapse = " | "), "\n")
if (!is.null(rownames(map_m)))
  cat("first sites:     ", paste(head(rownames(map_m), 3), collapse = " | "), "\n")
cat("effective sites per component (hhii):", paste(ref$hhii, collapse = " "), "\n")

## -------------------------------------------------------------- bootstrap

# Resample conditions with replacement and refit, as bootstrap() does. The
# seed governs the resampling only: random_state is held at 2 throughout, so
# all variation comes from the resample and none from the optimizer.
profile_similarity <- function(A, C) {
  nz <- function(M) {
    M <- as.matrix(M)
    sweep(M, 2, pmax(sqrt(colSums(M^2)), 1e-12), "/")
  }
  crossprod(nz(A), nz(C))
}

set.seed(BOOT_SEED)
cat(sprintf("\n%d bootstrap replicates (the published analysis uses 100)\n", N_BOOT))
for (r in seq_len(N_BOOT)) {
  idx <- sample.int(nrow(male), nrow(male), replace = TRUE)
  Xb  <- list(male = male[idx, , drop = FALSE], female = female[idx, , drop = FALSE])
  o   <- ism(Xb, n_components = K, n_embed = K, tol = TOL, random_state = SEED)
  S   <- profile_similarity(meta[idx, , drop = FALSE], o$metascores)
  best <- apply(S, 1, max)   # best match per reference component, ungreedy
  cat(sprintf("  boot %d: rel_err = %.4f, components matching the reference ",
              r, o$relative_error))
  cat(sprintf("at 0.7 or better: %d of %d\n", sum(best >= 0.7), K))
}

## ------------------------------------------------------------ init exposure

# init = "random" was a silent no-op before enainem 2.0.1. Two seeds on a small
# slice are enough to show it is live from R; a real multi-start would use many.
cat("\ninit = \"random\" (new at 2.0.1) on a 400-condition slice:\n")
small <- list(male = male[1:400, , drop = FALSE], female = female[1:400, , drop = FALSE])
errs <- vapply(c(1, 2), function(s)
  ism(small, n_components = 3, n_embed = 3, tol = TOL,
      init = "random", random_state = s)$relative_error, numeric(1))
cat(sprintf("  seeds 1 and 2: %.6f and %.6f -- %s\n", errs[1], errs[2],
            if (abs(diff(errs)) > 1e-9) "seeds vary the fit, as they should"
            else "identical, which would mean init is not reaching the backend"))

cat("\n", if (ok_pre && ok_fit) "ALL CHECKS PASSED\n" else "SOMETHING DIFFERS -- see above\n",
    sep = "")
