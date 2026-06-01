# mogonet-lite

A compact, dependency-light, single-file **MOGONET-style multi-omics classifier** — one Graph Convolutional Network (GCN) per omics view over a sample-similarity graph, fused with attention. Built as an internal R&D project at **sysofti**.

> ⚠️ This is **not** the official MOGONET. The original (Wang et al., *Nat Commun* 2021, 12:3445) fuses views with a View Correlation Discovery Network (VCDN); this is a *simplified* design that uses attention fusion instead. Treat it as "MOGONET-based."

📝 **Full write-up (architecture, real results, honest limits):** https://sbmlab.com/blog/mogonet-multiomics-consensus-biomarker-pipeline

## Why this exists

On a small synthetic cohort (n=30), the graph network **alone** scores **near-random in leak-free 5-fold cross-validation (AUC ≈ 0.53)**. Yet as one voter in a multi-evidence **consensus**, the top-10 biomarker ranking was **90% known markers**. The lesson — and the reason this is published as honest reference code — is that a weak single model can still be a useful voter. The numbers come from synthetic data with embedded ground-truth markers: **code validation, not a clinical claim.**

## Install

```bash
pip install numpy scikit-learn torch
```

## Quickstart

```python
import numpy as np
from mogonet_lite import MOGONETClassifier

# X is a list of per-omics arrays, each (n_samples, n_features_view)
X = [np.random.randn(40, 200), np.random.randn(40, 120), np.random.randn(40, 60)]
y = np.array([0]*20 + [1]*20)

clf = MOGONETClassifier(epochs=50).fit(X, y)
proba = clf.predict_proba(X)[:, 1]
importance = clf.feature_importance()   # per-view first-layer weight magnitudes
```

It is sklearn-compatible (`fit`/`predict`/`predict_proba`), so it drops into cross-validation. **Build the sample graph from training data only** to avoid leakage, and don't over-read AUC on small cohorts.

Run the built-in synthetic demo:

```bash
python mogonet_lite.py
```

## Design notes (intentional)

- **Sample-node graph** (patients as nodes, edges = sample-sample cosine similarity), not a feature graph.
- **No GCN self-loops by default** — each node's representation comes purely from its neighborhood, pushing the model toward group structure. Set `add_self_loops=True` for the standard A + I formulation. (A tradeoff worth A/B testing, not a universal recommendation.)
- **Feature importance** is approximated by first-layer weight magnitude — fast and interpretable, not a gradient-based attribution.

## Limitations

Simplified (no VCDN); weak as a *standalone* classifier on tiny cohorts; validated only on synthetic data; single-run reproducibility (seed). See the write-up for the full, honest discussion.

## Citation

If the original method is relevant to your work, cite:

> Wang, T. et al. (2021). MOGONET integrates multi-omics data via graph convolutional networks for biomarker discovery. *Nature Communications* 12:3445.

## License

MIT — see [LICENSE](LICENSE).
