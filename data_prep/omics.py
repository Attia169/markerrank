#!/usr/bin/env python3
"""
omics.py -- the four-layer cell-line feature block, reduced without leaking.

Put in  ~/cdr_paper/scripts/lib/.

DeepFusionCDR reads mutation, copy number, transcriptome and methylation. For
CDR-Lite to be placed beside it on equal terms it has to read the same four. This
module assembles them.

The one thing that matters here is WHERE the reduction is fitted. Each layer is tens
of thousands of columns wide against about 600 cell lines, so it has to be reduced,
and a reduction fitted on every cell line would let information about the held-out
cells into the model through the back door. Under a cell-blind protocol that is a
leak even though PCA never sees a response value: the components themselves are
shaped by the test cells' expression.

So `fit(train_cells)` fits a scaler and a PCA per layer on the TRAINING cell lines of
one split and nothing else, and `transform(cells)` applies them to any cells. The
reducer is fitted once per split and reused across seeds, so seeds differ only by
weight initialisation.

    from omics import LayerSet
    L = LayerSet(mut=..., cnv=..., mrna=..., meth=...)
    L.report()
    red = L.fit(train_cell_ids, n_comp=100, layers=["mut", "cnv", "mrna", "meth"])
    Xc = red.transform(all_cell_ids)        # rows in the order given

Nothing here reads a response value.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def load_layer(path: str, name: str) -> pd.DataFrame:
    """read one omics matrix, index it by cell identifier, make it numeric"""
    M = pd.read_csv(path)
    idc = next((c for c in M.columns
                if M[c].astype(str).str.startswith("SIDM").mean() > 0.9), None)
    M = M.set_index(idc) if idc else M.set_index(M.columns[0])
    M.index = M.index.astype(str)
    M = M.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    M = M.loc[:, M.var(axis=0) > 0]          # a constant column carries nothing
    M.columns = [f"{name}_{c}" for c in M.columns]
    return M


class Reducer:
    """scalers and PCAs fitted on one split's training cells"""

    def __init__(self, parts, n_comp):
        self.parts = parts                   # name -> (frame, scaler, pca)
        self.n_comp = n_comp
        self.final = None

    def transform(self, cells) -> np.ndarray:
        """one row per entry of `cells`, which may repeat.

        The reduction is computed once per DISTINCT cell line and then broadcast to
        the rows. Doing it per row instead would reindex a matrix of tens of
        thousands of columns to one row per measurement -- 115,000 rows by 16,000
        columns is 13.8 GB for a single layer, which is how this was first written
        and how it failed.
        """
        cells = [str(c) for c in cells]
        uniq = list(dict.fromkeys(cells))
        pos = {c: i for i, c in enumerate(uniq)}
        blocks = []
        for name, (frame, scaler, pca) in self.parts.items():
            miss = [c for c in uniq if c not in frame.index]
            if miss:
                raise SystemExit(
                    f"{len(miss)} cell lines are absent from layer {name!r}, "
                    f"e.g. {miss[:3]}. Restrict the rows to the intersection "
                    f"before calling transform.")
            Z = frame.loc[uniq].to_numpy(dtype=np.float32)
            blocks.append(pca.transform(scaler.transform(Z)))
        U = np.hstack(blocks).astype(np.float32)
        if self.final:
            U = self.final.transform(U).astype(np.float32)
        take = np.fromiter((pos[c] for c in cells), dtype=np.int64, count=len(cells))
        return U[take]

    def widths(self):
        return {n: self.n_comp for n in self.parts}


class LayerSet:
    def __init__(self, **paths):
        self.frames = {}
        for name, p in paths.items():
            if p:
                self.frames[name] = load_layer(p, name)
        if not self.frames:
            raise SystemExit("no omics layer given")

    def report(self) -> str:
        out = []
        for n, f in self.frames.items():
            out.append(f"  {n:<6} {f.shape[0]:>5} cells x {f.shape[1]:>7,} columns")
        out.append(f"  cells present in every layer: {len(self.cells()):,}")
        return "\n".join(out)

    def cells(self) -> list[str]:
        it = None
        for f in self.frames.values():
            s = set(f.index)
            it = s if it is None else (it & s)
        return sorted(it)

    def fit(self, train_cells, n_comp: int = 100, layers=None, verbose=True):
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler

        names = layers or list(self.frames)
        train_cells = [str(c) for c in train_cells]
        parts = {}
        for n in names:
            if n not in self.frames:
                raise SystemExit(f"layer {n!r} was not loaded")
            f = self.frames[n]
            Z = f.loc[train_cells].to_numpy(dtype=np.float32)
            sc = StandardScaler().fit(Z)
            k = min(n_comp, Z.shape[0] - 1, Z.shape[1])
            pca = PCA(n_components=k, svd_solver="randomized",
                      random_state=0).fit(sc.transform(Z))
            parts[n] = (f, sc, pca)
            if verbose:
                ev = float(pca.explained_variance_ratio_.sum())
                print(f"  {n:<6} {k:>3} components from {f.shape[1]:>7,} columns, "
                      f"{ev:.1%} of the variance of the training cells")
        red = Reducer(parts, n_comp)
        # one final scaling of the concatenated block, also on training cells only,
        # so that a layer with larger components does not dominate by scale alone
        Xtr = red.transform(train_cells)
        red.final = StandardScaler().fit(Xtr)
        return red
