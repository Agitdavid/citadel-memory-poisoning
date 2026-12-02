"""Self-supervised component, input side: scaling, PCA feature selection and the DeepInsight image layout
(CITADEL Secs. 3.1.1-3.1.2)."""

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial import ConvexHull
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import MinMaxScaler


def signed_log1p(X):
    return np.sign(X) * np.log1p(np.abs(X))


def signed_expm1(Z):
    return np.sign(Z) * np.expm1(np.abs(Z))


def deepinsight_layout(F, size, perplexity, seed):
    """Place each feature on a unique pixel of a size x size grid (DeepInsight with t-SNE + convex hull)."""
    k = F.shape[1]
    assert k <= size * size, "more features than pixels"
    rng = np.random.default_rng(seed)
    pts = TSNE(n_components=2, perplexity=min(perplexity, k - 1), metric="cosine", init="random",
               random_state=seed).fit_transform(F.T + 1e-6 * rng.standard_normal(F.T.shape))
    # minimum-area bounding rectangle: try the angle of every convex-hull edge
    hull = pts[ConvexHull(pts).vertices]
    best = None
    for i in range(len(hull)):
        e = hull[(i + 1) % len(hull)] - hull[i]
        a = -np.arctan2(e[1], e[0])
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        r = pts @ R.T
        area = np.ptp(r[:, 0]) * np.ptp(r[:, 1])
        if best is None or area < best[0]:
            best = (area, r)
    r = best[1]
    r = (r - r.min(0)) / np.maximum(np.ptp(r, 0), 1e-12) * (size - 1)
    grid = np.array([(a, b) for a in range(size) for b in range(size)], dtype=float)
    cost = ((r[:, None, :] - grid[None, :, :]) ** 2).sum(-1)
    _, cols = linear_sum_assignment(cost)          # unique pixel per feature
    return grid[cols, 0].astype(int), grid[cols, 1].astype(int)


class Preprocessor:
    """Fitted once per run: scaling, PCA feature ranking (paper Eq. 1) and the feature-to-pixel layout."""

    def __init__(self, cfg, seed):
        self.cfg, self.seed = cfg, seed

    def _scale(self, X):
        Xt = signed_log1p(X) if self.cfg["LOG1P"] else X
        return np.clip(self.mm.transform(Xt), 0.0, 1.0).astype(np.float32)

    def fit(self, X_benign):
        Xt = signed_log1p(X_benign) if self.cfg["LOG1P"] else X_benign
        self.mm = MinMaxScaler().fit(Xt)
        Xm = self._scale(X_benign)
        pca = PCA(n_components=self.cfg["PCA_VAR"], svd_solver="auto", random_state=self.seed).fit(Xm)
        score = np.abs(pca.components_).sum(0)       # sum_j |a_{j,i}| over the retained components
        k = min(self.cfg["TOP_K_FEATURES"], Xm.shape[1])
        self.sel = np.argsort(-score)[:k]
        rng = np.random.default_rng(self.seed)
        sub = Xm[rng.choice(len(Xm), min(len(Xm), 5000), replace=False)][:, self.sel]
        self.rows, self.cols = deepinsight_layout(sub, self.cfg["IMG_SIZE"], self.cfg["TSNE_PERPLEXITY"], self.seed)
        S = self.cfg["IMG_SIZE"]
        self.feat_pix = torch.as_tensor(self.rows * S + self.cols, dtype=torch.long)
        return self

    def state(self):
        """Plain-object state (scaler + arrays), so a fitted preprocessor can be saved and reloaded."""
        return dict(mm=self.mm, sel=self.sel, rows=self.rows, cols=self.cols, cfg=self.cfg, seed=self.seed)

    @classmethod
    def from_state(cls, st):
        pre = cls(st["cfg"], st["seed"])
        pre.mm, pre.sel, pre.rows, pre.cols = st["mm"], st["sel"], st["rows"], st["cols"]
        pre.feat_pix = torch.as_tensor(pre.rows * st["cfg"]["IMG_SIZE"] + pre.cols, dtype=torch.long)
        return pre

    def features(self, X):
        return self._scale(X)[:, self.sel]

    def images(self, F):
        S = self.cfg["IMG_SIZE"]
        img = np.zeros((len(F), 1, S, S), dtype=np.float32)
        img[:, 0, self.rows, self.cols] = np.round(F * 255.0) / 255.0   # 8-bit grayscale intensities
        return img
