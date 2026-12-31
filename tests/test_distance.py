"""Distance step: components, weights, covariances and small components, on data with a known answer."""
import anndata as ad
import numpy as np
import ot
import pandas as pd
import pytest

from pilotgm.core import compute_distance, gmmvae_wasserstein_distance

CENTERS = np.array([[10.0, 0.0], [0.0, 10.0], [-10.0, -10.0]])


def make_adata(counts, order=(1, 2, 3)):
    """Two or more samples with three separated components.

    `order` gives the label that each true component receives, like the arbitrary
    label order of a GaussianMixture fit.
    """
    rng = np.random.default_rng(0)
    X, true, sample = [], [], []
    for name, sizes in counts.items():
        for c, n in enumerate(sizes):
            X.append(CENTERS[c] + rng.normal(size=(n, 2)) * [1, 2])
            true += [c] * n
            sample += [name] * n
    X, true = np.vstack(X), np.array(true)
    obs = pd.DataFrame({"sampleID": sample, "status": sample},
                       index=[f"cell{i}" for i in range(len(true))])
    adata = ad.AnnData(X.astype("float32"), obs=obs)
    adata.obsm["X_pca"] = X
    adata.obs["component_assignment"] = np.array(order)[true]
    adata.obsm["weights"] = np.eye(3)[true] * 0.94 + 0.02
    return adata, true


def run(adata, **kwargs):
    gmmvae_wasserstein_distance(adata, emb_matrix="X_pca", sample_col="sampleID", status="status", **kwargs)
    return adata.uns["GMVAE_Representation"], adata.uns["EMD_df"]


COUNTS = {"A": (200, 100, 50), "B": (50, 100, 200)}


def test_all_components_are_used():
    adata, _ = make_adata(COUNTS)
    rep, _ = run(adata)
    np.testing.assert_allclose(rep["A"]["means"], CENTERS, atol=0.6)


def test_weights_match_component_labels():
    adata, _ = make_adata(COUNTS, order=(3, 1, 2))
    rep, _ = run(adata)
    np.testing.assert_allclose(rep["A"]["weights"], np.array([100, 50, 200]) / 350)
    np.testing.assert_allclose(rep["A"]["means"], CENTERS[[1, 2, 0]], atol=0.6)


@pytest.mark.parametrize("covariance_type", ["full", "diag"])
def test_distance_does_not_depend_on_label_order(covariance_type):
    values = []
    for order in [(1, 2, 3), (3, 1, 2), (2, 1, 3)]:
        adata, _ = make_adata(COUNTS, order=order)
        values.append(run(adata, covariance_type=covariance_type)[1].loc["A", "B"])
    np.testing.assert_allclose(values, values[0], rtol=1e-3)


def test_diagonal_covariance():
    m = np.zeros((2, 2))
    C_s = np.stack([np.diag([1.0, 4.0]), np.diag([9.0, 16.0])])
    C_t = np.stack([np.diag([2.0, 3.0]), np.diag([5.0, 7.0])])
    expected = ot.gaussian.bures_wasserstein_distance(m[0], m[1], C_s[0], C_t[1])
    assert compute_distance(0, 1, m, m, C_s, C_t, "diag") == pytest.approx(expected)


@pytest.mark.parametrize("n_small", [0, 1, 2])
def test_small_components_give_a_finite_distance(n_small):
    adata, _ = make_adata({"A": (200, 100, 50), "B": (50, n_small, 200)})
    rep, emd = run(adata)
    assert np.isfinite(rep["B"]["covariances"]).all()
    assert emd.loc["A", "B"] > 1
