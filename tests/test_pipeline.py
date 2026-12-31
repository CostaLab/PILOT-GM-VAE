"""General check of the package: training, saved weights and distances on a small synthetic dataset."""
import numpy as np

from conftest import N_COMPONENTS, make_toy_adata
from pilotgm import filter_cells_by_sample_and_cell_type, gmmvae_wasserstein_distance, train_gmvae


def distance(adata, **kwargs):
    gmmvae_wasserstein_distance(adata, emb_matrix="X_pca", sample_col="sampleID", status="status", **kwargs)


def test_training_output(trained, workdir):
    weights = trained.obsm["weights"]
    assert weights.shape == (trained.n_obs, N_COMPONENTS)
    np.testing.assert_allclose(weights.sum(axis=1), 1, atol=1e-4)
    assert trained.obsm["x_prim"].shape == trained.obsm["X_pca"].shape
    assert np.isfinite(trained.obsm["z_laten"]).all()
    assert trained.obs["component_assignment"].notna().all()
    assert (workdir / "trained_models" / "toy" / "gmvae_weights.pth").exists()


def test_saved_weights_give_the_same_components(trained):
    adata = make_toy_adata()
    train_gmvae(adata, "toy", num_classes=N_COMPONENTS, load_weights=True)
    np.testing.assert_allclose(adata.obsm["weights"], trained.obsm["weights"], atol=1e-4)


def test_sample_representation(trained):
    rep = trained.uns["GMVAE_Representation"]
    assert set(rep) == set(trained.obs["sampleID"])
    for sample in rep.values():
        assert np.isclose(np.sum(sample["weights"]), 1)
        assert np.isfinite(sample["means"]).all()
        assert np.isfinite(sample["covariances"]).all()


def test_distance_matrix(trained):
    D = trained.uns["EMD_df"]
    assert list(D.index) == list(D.columns)
    assert D.shape == (6, 6)
    D = D.to_numpy()
    assert np.isfinite(D).all()
    np.testing.assert_allclose(D, D.T)
    np.testing.assert_allclose(np.diag(D), 0)
    assert (D[~np.eye(6, dtype=bool)] > 0).all()


def test_groups_are_separated(trained):
    names = [f"S{i}" for i in range(6)]
    D = trained.uns["EMD_df"].loc[names, names].to_numpy()
    control = np.arange(6) < 3
    same_group = (control[:, None] == control) & ~np.eye(6, dtype=bool)
    other_group = control[:, None] != control
    assert D[other_group].mean() > 2 * D[same_group].mean()


def test_precomputed_distances_are_kept(trained):
    """The tutorial loads EMD.npy and calls the function with wass_dis=False."""
    adata = trained.copy()
    saved = np.array(trained.uns["EMD"])
    adata.uns["EMD"] = saved.copy()
    distance(adata, wass_dis=False)
    np.testing.assert_array_equal(adata.uns["EMD"], saved)
    assert "proportions" in adata.uns


def test_cell_filter():
    adata = make_toy_adata()
    small = filter_cells_by_sample_and_cell_type(adata, "sampleID", "cell_type")
    assert 0 < small.n_obs <= adata.n_obs
    assert set(small.obs["sampleID"]) == set(adata.obs["sampleID"])
