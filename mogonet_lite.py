"""
mogonet_lite.py — a MOGONET-style multi-omics classifier (GCN + attention fusion).

A compact, dependency-light, single-file reference implementation of a
*simplified* MOGONET-style model: one Graph Convolutional Network per omics
view over a sample-similarity graph, fused with attention, then classified.

This is NOT the official MOGONET (Wang et al., Nat Commun 2021, 12:3445). The
original fuses views with a View Correlation Discovery Network (VCDN); here we
use attention-weighted fusion instead. Treat this as "MOGONET-based."

Design notes (intentional choices, documented so you can change them):
  * Nodes are SAMPLES (patients), edges are sample-sample similarity. The GCN
    smooths signal across similar samples — helpful for small cohorts.
  * GCN self-loops are OMITTED by default (no A + I). Each node's representation
    is built purely from its neighborhood, pushing the model toward group
    structure rather than the individual sample's raw features. This is a
    tradeoff; set add_self_loops=True to use the standard formulation.
  * Feature importance is approximated by first-layer weight magnitude — fast
    and interpretable, but not a gradient-based attribution.

Caveat: build the adjacency from TRAINING samples only to avoid leakage when
you evaluate. The sklearn-compatible wrapper below rebuilds the graph inside
fit/predict, so use it with cross-validation rather than a single full-data fit.

License: MIT. No external/internal project dependencies.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler


def build_adjacency(X: np.ndarray, k: int = 5, add_self_loops: bool = False) -> np.ndarray:
    """Row-normalized k-NN (cosine) sample-similarity adjacency.

    Args:
        X: (n_samples, n_features) for one omics view.
        k: neighbours per node (self excluded).
        add_self_loops: if True, use the standard GCN A + I formulation.
    Returns:
        (n_samples, n_samples) row-normalized adjacency.
    """
    sim = cosine_similarity(X)
    adj = np.zeros_like(sim)
    for i in range(len(sim)):
        top_k = np.argsort(sim[i])[-k - 1:-1]     # top-k neighbours, excluding self
        adj[i, top_k] = sim[i, top_k]
        adj[top_k, i] = sim[top_k, i]             # symmetrize
    if add_self_loops:
        np.fill_diagonal(adj, 1.0)
    row_sum = adj.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    return adj / row_sum


class GraphConvLayer(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        return torch.mm(adj, self.linear(x))      # propagate over the sample graph


class ViewEncoder(nn.Module):
    """One GCN encoder per omics view."""

    def __init__(self, input_dim: int, hidden_dim: int = 128, output_dim: int = 64):
        super().__init__()
        self.gc1 = GraphConvLayer(input_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.gc2 = GraphConvLayer(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.bn1(self.gc1(x, adj)))
        return self.gc2(h, adj)


class MOGONET(nn.Module):
    """Per-view GCN encoders + attention fusion + classifier."""

    def __init__(self, input_dims, hidden_dim: int = 128, latent_dim: int = 64, n_classes: int = 2):
        super().__init__()
        self.encoders = nn.ModuleList(
            [ViewEncoder(d, hidden_dim, latent_dim) for d in input_dims]
        )
        self.attention = nn.Linear(latent_dim, 1)
        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, 32), nn.ReLU(), nn.Linear(32, n_classes)
        )

    def forward(self, views, adjs) -> torch.Tensor:
        embeddings = [enc(x, adj) for enc, x, adj in zip(self.encoders, views, adjs)]
        stacked = torch.stack(embeddings, dim=0)                        # n_views × n × latent
        attn = F.softmax(self.attention(stacked).squeeze(-1), dim=0)    # per-view, per-sample
        fused = (stacked * attn.unsqueeze(-1)).sum(dim=0)               # n × latent
        return self.classifier(fused)


class MOGONETClassifier(BaseEstimator, ClassifierMixin):
    """sklearn-compatible wrapper. X is a list of per-view arrays: [v1, v2, ...].

    Use with cross-validation; the adjacency is rebuilt per fit so that, when you
    split folds yourself, the graph is built from the data you pass in.
    """

    def __init__(self, hidden_dim=128, latent_dim=64, k=5, add_self_loops=False,
                 epochs=100, lr=1e-3, weight_decay=1e-4, device="cpu"):
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.k = k
        self.add_self_loops = add_self_loops
        self.epochs = epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.device = device

    def _prep(self, X_views, fit_scalers):
        views, adjs = [], []
        if fit_scalers:
            self.scalers_ = [StandardScaler() for _ in X_views]
        for i, Xv in enumerate(X_views):
            Xs = self.scalers_[i].fit_transform(Xv) if fit_scalers else self.scalers_[i].transform(Xv)
            adj = build_adjacency(Xs, k=self.k, add_self_loops=self.add_self_loops)
            views.append(torch.tensor(Xs, dtype=torch.float32, device=self.device))
            adjs.append(torch.tensor(adj, dtype=torch.float32, device=self.device))
        return views, adjs

    def fit(self, X_views, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        input_dims = [Xv.shape[1] for Xv in X_views]
        self.model_ = MOGONET(input_dims, self.hidden_dim, self.latent_dim,
                               len(self.classes_)).to(self.device)
        views, adjs = self._prep(X_views, fit_scalers=True)
        yt = torch.tensor(y, dtype=torch.long, device=self.device)
        opt = torch.optim.Adam(self.model_.parameters(), lr=self.lr,
                               weight_decay=self.weight_decay)
        loss_fn = nn.CrossEntropyLoss()
        self.model_.train()
        for _ in range(self.epochs):
            opt.zero_grad()
            out = self.model_(views, adjs)
            loss = loss_fn(out, yt)
            loss.backward()
            opt.step()
        return self

    def predict_proba(self, X_views):
        self.model_.eval()
        views, adjs = self._prep(X_views, fit_scalers=False)
        with torch.no_grad():
            return F.softmax(self.model_(views, adjs), dim=1).cpu().numpy()

    def predict(self, X_views):
        return self.classes_[self.predict_proba(X_views).argmax(axis=1)]

    def feature_importance(self):
        """Approximate per-view importance = mean |first-layer weight| per input feature."""
        imp = []
        for enc in self.model_.encoders:
            w = enc.gc1.linear.weight.abs().mean(dim=0).detach().cpu().numpy()
            imp.append(w)
        return imp


if __name__ == "__main__":
    # Tiny self-contained demo on synthetic 3-omics data with injected signal.
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(42)
    n = 60
    y = np.array([0] * 30 + [1] * 30)
    X1 = rng.standard_normal((n, 200)); X1[30:, :10] += 1.2   # transcriptomics
    X2 = rng.standard_normal((n, 120)); X2[30:, :6] += 1.0    # proteomics
    X3 = rng.standard_normal((n, 60));  X3[30:, :4] += 0.8    # metabolomics

    clf = MOGONETClassifier(epochs=50).fit([X1, X2, X3], y)
    proba = clf.predict_proba([X1, X2, X3])[:, 1]
    print("demo train AUC (synthetic, leakage-prone — illustrative only): "
          f"{roc_auc_score(y, proba):.3f}")
