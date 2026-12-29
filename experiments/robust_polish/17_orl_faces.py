"""ORL faces with block and salt corruption.

The experiment of Fogel, Geissler and Luta (arXiv:2507.10484), Table 1, with
the estimator of this package. 400 face images of 40 subjects, reduced to
37 x 30 pixels, form a 1110 x 400 matrix (pixels x images). Each noise draw
whitens about 15% of the pixels of every image:

  block  one 13 x 13 square set to 255, at a random position
  salt   166 pixels set to 255, at random positions

Fitted at 40 components on the corrupted images, scored against the clean
ones:

  RRE   ||X - DR|| / ||X||, X the clean images
  ACC   accuracy of a 40-means clustering of the image loadings R against
        the subjects, each cluster labeled by its most frequent subject
  NMI   normalized mutual information of the same clustering

Methods, both from the start named on the command line (default nndsvda,
the start for dense data):
  fast-HALS       EnAInem(init=...)
  robust          EnAInem(robust=True, init=...)
  weighted CIM    multiplicative updates with correntropy weights
                  (Du, Li and Shen, 2012), written for this script
For the robust fit it also reports the share of whitened pixels the
detector sets aside, the honest pixels set aside, and the time of the
second-stage fit alone.

The images are the AT&T "Database of Faces" (ORL), credit AT&T Laboratories
Cambridge (see orl_README.txt). Their reduced version, 37 x 30 pixels, is
stored beside this script in orl_37x30.npz and is read by default. Give the
path to the original database (40 folders s1 ... s40 of 10 .pgm files) to
redo the reduction from the originals; this needs Pillow.

Run:  python 17_orl_faces.py /path/to/repo [/path/to/ORL] [draws] [methods] [init]
      methods: any of h (fast-HALS), r (robust), w (weighted CIM); default hrw
      init: nndsvda (default), nndsvd or random

      python 17_orl_faces.py /path/to/repo [/path/to/ORL] figure [file] [image] [init] [components]
      draws one image (default the first) for both corruptions, noise draw 0:
      original, corrupted, ordinary fit, robust fit, the ordinary fit of the
      clean images for reference, pixels set aside; saved to `file` (default orl_example.png). 40 components unless another
      number is given. Needs matplotlib.
"""
import os, sys, time, warnings
warnings.filterwarnings("ignore")
REPO, ARGS = sys.argv[1], sys.argv[2:]
ORL = ARGS.pop(0) if ARGS and os.path.isdir(ARGS[0]) else None     # None: the stored reduced images
STORED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "orl_37x30.npz")
FIGURE = len(ARGS) > 0 and ARGS[0] == "figure"
if FIGURE:
    OUT = ARGS[1] if len(ARGS) > 1 else "orl_example.png"
    FACE = int(ARGS[2]) if len(ARGS) > 2 else 0
    INIT = ARGS[3] if len(ARGS) > 3 else "nndsvda"
    COMPONENTS = int(ARGS[4]) if len(ARGS) > 4 else None
else:
    DRAWS = int(ARGS[0]) if len(ARGS) > 0 else 10
    METHODS = ARGS[1] if len(ARGS) > 1 else "hrw"
    INIT = ARGS[2] if len(ARGS) > 2 else "nndsvda"
sys.path.insert(0, REPO)
import numpy as np
from collections import Counter
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, normalized_mutual_info_score
from enainem import EnAInem, DivergedFitError

SHAPE, RANK, BLOCK, SALT = (37, 30), 40, 13, 0.3
EPS = np.finfo(np.float32).eps


def load(path):
    if path is None:
        stored = np.load(STORED)
        return stored["images"].astype(float), stored["labels"]
    from PIL import Image
    images, labels = [], []
    for label, person in enumerate(sorted(os.listdir(path))):
        folder = os.path.join(path, person)
        if not os.path.isdir(folder):
            continue
        for name in sorted(os.listdir(folder)):
            if name.endswith(".pgm"):
                image = Image.open(os.path.join(folder, name)).convert("L")
                image = image.resize((SHAPE[1], SHAPE[0]), Image.BICUBIC)
                images.append(np.asarray(image).reshape(-1))
                labels.append(label)
    return np.array(images).T.astype(float), np.array(labels)


def block(X, rng):
    Z = X.copy().reshape((*SHAPE, X.shape[1]))
    for i in range(X.shape[1]):
        h = rng.randint(SHAPE[0] - BLOCK + 1)
        w = rng.randint(SHAPE[1] - BLOCK + 1)
        Z[h:h + BLOCK, w:w + BLOCK, i] = 255
    return Z.reshape(X.shape)


def salt(X, rng):
    Z, size = X.copy(), int(X.shape[0] * SALT)
    for i in range(X.shape[1]):
        index = np.arange(X.shape[0])
        rng.shuffle(index)
        Z[index[size // 2 + 1:size], i] = 255      # the upper half only
    return Z


def score(X, labels, D, R):
    clusters = KMeans(n_clusters=len(set(labels)), random_state=0).fit(R.T).labels_
    predicted = np.zeros(labels.shape)
    for c in set(clusters):
        predicted[clusters == c] = Counter(labels[clusters == c]).most_common(1)[0][0]
    return (np.linalg.norm(X - D @ R) / np.linalg.norm(X), accuracy_score(labels, predicted),
            normalized_mutual_info_score(labels, predicted, average_method="arithmetic"))


def weighted_cim(X, rank, seed, max_iter=2000, tol=1e-6, every=10):
    """Multiplicative updates for sum G (X - DR)^2, G = exp(-E^2 / mean E^2)."""
    rng = np.random.RandomState(seed)
    scale = np.sqrt(X.mean() / rank)
    D = scale * rng.random_sample((X.shape[0], rank))
    R = scale * rng.random_sample((rank, X.shape[1]))
    previous = None
    for iteration in range(max_iter):
        E2 = np.square(X - D @ R)
        G = np.exp(-E2 / max(E2.mean(), EPS))
        if iteration % every == 0:
            loss = float((G * E2).sum())
            if previous is not None and abs(previous - loss) <= tol * previous:
                break
            previous = loss
        GX = G * X
        D *= (GX @ R.T) / np.maximum((G * (D @ R)) @ R.T, EPS)
        R *= (D.T @ GX) / np.maximum(D.T @ (G * (D @ R)), EPS)
    return D, R


def figure(X):
    """One image, both corruptions: what went in, what each fit returns."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "savefig.dpi": 400,
                         "savefig.bbox": "tight", "savefig.pad_inches": 0.06})
    settings = dict(n_components=COMPONENTS or RANK, init=INIT, tol=1e-4, max_iter=200, random_state=0)
    print(f"{settings['n_components']} components, init {INIT}")
    heads = ["Original", "Contaminated", "Ordinary fit", "Target Polish fit", "Fit of the\nclean images", "Pixels\nset aside"]
    fig, axes = plt.subplots(2, 6, figsize=(7.08, 3.3), layout="constrained")
    error = lambda fit: np.linalg.norm(X[:, FACE] - fit) / np.linalg.norm(X[:, FACE])
    B = EnAInem(**settings).fit_transform(X)["B"]
    clean = B[0] @ B[1][FACE]
    print(f"clean images, image {FACE}: relative error of the ordinary fit {error(clean):.3f}")
    for row, (noise, spoil) in enumerate((("Block", block), ("Salt", salt))):
        Xn = spoil(X, np.random.RandomState(0))
        bad = Xn[:, FACE] != X[:, FACE]
        B = EnAInem(**settings).fit_transform(Xn)["B"]
        plain = B[0] @ B[1][FACE]
        model = EnAInem(robust=True, **settings)
        B = model.fit_transform(Xn)["B"]
        robust, kept = B[0] @ B[1][FACE], model.used_[:, FACE]
        print(f"{noise.lower()}, image {FACE}: {int(bad.sum())} of {bad.size} pixels whitened; set aside {int((~kept).sum())}, "
              f"of which whitened {int((~kept & bad).sum())}; relative error to the clean image: "
              f"ordinary {error(plain):.3f}, robust {error(robust):.3f}")
        for col, image in enumerate((X[:, FACE], Xn[:, FACE], plain, robust, clean, np.where(kept, 255.0, 0.0))):
            ax = axes[row, col]
            ax.imshow(image.reshape(SHAPE), cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(col == 5); spine.set_linewidth(0.5); spine.set_color("#6B6B6B")
            if row == 0:
                ax.set_title(heads[col])
        axes[row, 0].set_ylabel(noise)
    fig.savefig(OUT)
    print("saved", OUT)


X, labels = load(ORL)
if FIGURE:
    figure(X)
    sys.exit()
print(f"ORL: {X.shape[1]} images of {len(set(labels))} subjects, {X.shape[0]} pixels each; "
      f"values {X.min():.0f} to {X.max():.0f}; {DRAWS} noise draws; init {INIT}")
B = EnAInem(n_components=RANK, tol=1e-4, max_iter=200, init=INIT, random_state=0).fit_transform(X)["B"]
print("clean images, fast-HALS: RRE %.4f  ACC %.4f  NMI %.4f" % score(X, labels, B[0], B[1].T))

for noise, spoil in (("block", block), ("salt", salt)):
    rows = {}
    for draw in range(DRAWS):
        Xn = spoil(X, np.random.RandomState(draw))
        bad = Xn != X
        if "h" in METHODS:
            t = time.perf_counter()
            B = EnAInem(n_components=RANK, tol=1e-4, max_iter=200, init=INIT, random_state=0).fit_transform(Xn)["B"]
            rows.setdefault("fast-HALS", []).append((*score(X, labels, B[0], B[1].T), time.perf_counter() - t))
        if "r" in METHODS:
            model = EnAInem(n_components=RANK, robust=True, init=INIT, tol=1e-4, max_iter=200, random_state=0)
            t = time.perf_counter()
            try:
                B = model.fit_transform(Xn)["B"]
                elapsed = time.perf_counter() - t
                keep = model.used_
                t = time.perf_counter()
                EnAInem(n_components=RANK, tol=1e-4, max_iter=200, init=INIT, force_all_finite=False,
                        random_state=0).fit_transform(np.where(keep, Xn, np.nan))
                second = time.perf_counter() - t
                rows.setdefault("robust", []).append((*score(X, labels, B[0], B[1].T), elapsed))
                rows.setdefault("_detail", []).append((100 * (~keep & bad).sum() / bad.sum(), (~keep & ~bad).sum(),
                                                       model.tau_, second))
            except DivergedFitError:
                rows.setdefault("_refused", []).append(draw)
        if "w" in METHODS:
            t = time.perf_counter()
            D, R = weighted_cim(Xn, RANK, 0)
            rows.setdefault("weighted CIM", []).append((*score(X, labels, D, R), time.perf_counter() - t))
        print(f"  {noise} draw {draw} done", flush=True)
    print(f"\n{noise} noise: {int(bad.sum())} of {bad.size} pixels whitened ({100 * bad.mean():.1f}%); mean over {DRAWS} draws (min to max)")
    print(f"{'method':14s} {'RRE':>24s} {'ACC':>24s} {'NMI':>24s} {'time, s':>9s}")
    for name, values in rows.items():
        if name.startswith("_"):
            continue
        v = np.array(values)
        cells = [f"{v[:, k].mean():.4f} ({v[:, k].min():.4f} to {v[:, k].max():.4f})" for k in range(3)]
        print(f"{name:14s} {cells[0]:>24s} {cells[1]:>24s} {cells[2]:>24s} {v[:, 3].mean():9.2f}")
    if "_detail" in rows:
        d = np.array(rows["_detail"], float)
        print(f"robust: whitened pixels set aside {d[:, 0].mean():.1f}% ({d[:, 0].min():.1f} to {d[:, 0].max():.1f}); "
              f"honest pixels set aside {d[:, 1].mean():.0f} ({100 * d[:, 1].mean() / (~bad).sum():.1f}%); "
              f"threshold {sorted(set(np.round(d[:, 2], 3)))}; second-stage fit alone {d[:, 3].mean():.2f} s")
    if "_refused" in rows:
        print(f"robust: refused on draws {rows['_refused']}")
    print()
