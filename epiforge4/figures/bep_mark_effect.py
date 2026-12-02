"""Matched recruitment effect: 9 BEPs x 26 marks.
Near (<1kb) and far (>50kb) peaks are matched on
  mark x log_gfp decile x log_width tertile x promoter x frac_cpg tertile
and standardised to the near-site population. Errors come from a
leave-one-chromosome-out jackknife. Measurement only, no model involved.
"""
import os
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .names import resolve_names, short, MARK_ORDER

NEAR, FAR = 1_000, 50_000
C_GFP, C_W, C_PROM, C_CPG = 0, 1, 12, 19
MIN_A = 5
NK_PER_MARK = 180



def _collect(tokens_dir):
    files = sorted(glob.glob(os.path.join(tokens_dir, "tokens_*.npz")))
    if not files:
        raise FileNotFoundError("no tokens in " + tokens_dir)
    Xs, mks, ds, Ys, chs = [], [], [], [], []
    for ci, f in enumerate(files):
        z = np.load(f, allow_pickle=False)
        dd = np.abs(z["peak_d_dcas9"])
        s = (dd <= NEAR) | (dd >= FAR)
        if not s.any():
            continue
        y = z["peak_Y"][s].astype(np.float64)
        y -= y.mean(1, keepdims=True)
        Xs.append(z["peak_X"][s][:, [C_GFP, C_W, C_PROM, C_CPG]])
        mks.append(z["peak_mark_id"][s])
        ds.append(dd[s])
        Ys.append(y)
        chs.append(np.full(int(s.sum()), ci))
    return (np.concatenate(Xs), np.concatenate(mks), np.concatenate(ds),
            np.concatenate(Ys), np.concatenate(chs), len(files))


def _build_key(X, mk):
    g, w, pr, cp = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
    key = np.zeros(len(g), np.int64)
    for m in np.unique(mk):
        s = mk == m
        qg = np.quantile(g[s], np.linspace(0, 1, 11)[1:-1])
        qw = np.quantile(w[s], [1 / 3, 2 / 3])
        qc = np.quantile(cp[s], [1 / 3, 2 / 3])
        key[s] = (m * NK_PER_MARK
                  + np.searchsorted(qg, g[s]) * 18
                  + np.searchsorted(qw, w[s]) * 6
                  + (pr[s] > 0.5) * 3
                  + np.searchsorted(qc, cp[s]))
    return key


def _est(Sn, Nn, Sf, Nf, sel):
    ok = sel & (Nn >= MIN_A) & (Nf >= MIN_A)
    if not ok.any():
        return None, 0.0
    na = Nn[ok][:, None]
    nb = Nf[ok][:, None]
    diff = Sn[ok] / na - Sf[ok] / nb
    den = float(na.sum())
    return (na * diff).sum(0) / den, den


def compute(tokens_dir):
    X, mk, d, Y, ch, nchrom = _collect(tokens_dir)
    key = _build_key(X, mk)
    near, far = d <= NEAR, d >= FAR
    uk, inv = np.unique(key, return_inverse=True)
    nK, nB = len(uk), Y.shape[1]

    Sn = np.zeros((nK, nB)); Nn = np.zeros(nK)
    Sf = np.zeros((nK, nB)); Nf = np.zeros(nK)
    np.add.at(Sn, inv[near], Y[near]); np.add.at(Nn, inv[near], 1)
    np.add.at(Sf, inv[far], Y[far]);   np.add.at(Nf, inv[far], 1)
    Scn = np.zeros((nchrom, nK, nB)); Ncn = np.zeros((nchrom, nK))
    Scf = np.zeros((nchrom, nK, nB)); Ncf = np.zeros((nchrom, nK))
    np.add.at(Scn, (ch[near], inv[near]), Y[near])
    np.add.at(Ncn, (ch[near], inv[near]), 1)
    np.add.at(Scf, (ch[far], inv[far]), Y[far])
    np.add.at(Ncf, (ch[far], inv[far]), 1)

    kmark = uk // NK_PER_MARK
    marks_present = np.unique(mk)
    eff = np.full((nB, int(marks_present.max()) + 1), np.nan)
    sem = np.full_like(eff, np.nan)
    cov = np.zeros(eff.shape[1])

    for m in marks_present:
        sel = kmark == m
        e, den = _est(Sn, Nn, Sf, Nf, sel)
        if e is None:
            continue
        eff[:, m] = e
        cov[m] = den
        js = []
        for c in range(nchrom):
            ej, dj = _est(Sn - Scn[c], Nn - Ncn[c],
                          Sf - Scf[c], Nf - Ncf[c], sel)
            if ej is not None:
                js.append(ej)
        if len(js) > 2:
            J = np.array(js)
            n = len(J)
            sem[:, m] = np.sqrt((n - 1) / n * ((J - J.mean(0)) ** 2).sum(0))
    return eff, sem, cov, nchrom


def _names(pred_glob, tokens_dir=None):
    return resolve_names(pred_glob, tokens_dir)


def make_bep_mark_effect_figure(tokens_dir, outdir, pred_glob, tag=""):
    eff, sem, cov, nchrom = compute(tokens_dir)
    marks, beps = _names(pred_glob, tokens_dir)
    nB, nM = eff.shape
    marks = marks or ["mark%d" % i for i in range(nM)]
    beps = beps or ["BEP%d" % i for i in range(nB)]

    cols = [marks.index(m) for m in MARK_ORDER
            if m in marks and np.isfinite(eff[:, marks.index(m)]).any()]
    lab_m = [marks[i] for i in cols]
    E = eff[:, cols]
    S = sem[:, cols]
    T = np.where(S > 0, E / S, np.nan)
    row = np.argsort(-np.nanmean(E, axis=1))
    E, S, T = E[row], S[row], T[row]
    lab_b = [short(beps[i]) for i in row]
    v = float(np.nanmax(np.abs(E))) if np.any(np.isfinite(E)) else 1.0

    fig, ax = plt.subplots(figsize=(max(8.5, 0.52 * len(cols) + 3.0),
                                    0.52 * nB + 3.0))
    im = ax.imshow(E, cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(lab_m, rotation=90, fontsize=8)
    ax.set_yticks(range(nB))
    ax.set_yticklabels(lab_b, fontsize=9)
    for r in range(nB):
        for c in range(len(cols)):
            if not np.isfinite(E[r, c]):
                continue
            star = "*" if abs(T[r, c]) > 3 else ""
            ax.text(c, r, "%+.2f%s" % (E[r, c], star), ha="center",
                    va="center", fontsize=5.6,
                    fontweight="bold" if star else "normal",
                    color="white" if abs(E[r, c]) > 0.62 * v else "black")
    fig.colorbar(im, ax=ax, shrink=0.75,
                 label="matched effect (near - far, centred log2FC)")
    ax.set_title("Recruitment effect per BEP and mark (matched)\n"
                 "near <%dkb vs far >%dkb; matched on mark x baseline signal "
                 "x width x promoter x CpG\n"
                 "* = |effect| > 3 x jackknife SEM (%d chromosomes)"
                 % (NEAR // 1000, FAR // 1000, nchrom), fontsize=9)
    fig.tight_layout()

    os.makedirs(outdir, exist_ok=True)
    base = os.path.join(outdir, "fig14_bep_mark_effect" + tag)
    fig.savefig(base + ".png", dpi=300)
    fig.savefig(base + ".pdf")
    plt.close(fig)

    with open(base + ".tsv", "w") as fh:
        fh.write("bep\tmark\teffect\tsem\tt\n")
        for r in range(nB):
            for c in range(len(cols)):
                fh.write("%s\t%s\t%.5f\t%.5f\t%.2f\n"
                         % (lab_b[r], lab_m[c], E[r, c], S[r, c], T[r, c]))
    print("[bep-mark-effect] wrote %s  (%d BEPs x %d marks)"
          % (base, nB, len(cols)))
    return base
