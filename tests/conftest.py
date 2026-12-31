"""Small synthetic dataset shared by the tests. No real data and no GPU needed."""
import os

import matplotlib

matplotlib.use("Agg")

import anndata as ad
import numpy as np
import pandas as pd
import pytest

N_COMPONENTS = 3
CELLS_PER_SAMPLE = 150


def make_toy_adata(seed=0):
    """Six samples: three controls and three cases with different cell type shares."""
    rng = np.random.default_rng(seed)
    centers = np.zeros((N_COMPONENTS, 8))
    centers[0, 0], centers[1, 1], centers[2, 2] = 8, 8, 8
    shares = {"control": [0.6, 0.3, 0.1], "case": [0.1, 0.3, 0.6]}

    X, sample, status, cell_type = [], [], [], []
    for i in range(6):
        group = "control" if i < 3 else "case"
        types = rng.choice(N_COMPONENTS, CELLS_PER_SAMPLE, p=shares[group])
        X.append(centers[types] + rng.normal(size=(CELLS_PER_SAMPLE, 8)))
        sample += [f"S{i}"] * CELLS_PER_SAMPLE
        status += [group] * CELLS_PER_SAMPLE
        cell_type += [f"type{t}" for t in types]

    X = np.vstack(X).astype("float32")
    obs = pd.DataFrame({"sampleID": sample, "status": status, "cell_type": cell_type},
                       index=[f"cell{i}" for i in range(len(X))])
    adata = ad.AnnData(X, obs=obs)
    adata.obsm["X_pca"] = X
    return adata


@pytest.fixture(scope="session")
def workdir(tmp_path_factory):
    """Training saves files in the current folder, so run in a temporary one."""
    path = tmp_path_factory.mktemp("pilotgm")
    old = os.getcwd()
    os.chdir(path)
    yield path
    os.chdir(old)


@pytest.fixture(scope="session")
def trained(workdir):
    """The whole pipeline once: train, then compute the distances."""
    from pilotgm import gmmvae_wasserstein_distance, train_gmvae

    adata = make_toy_adata()
    train_gmvae(adata, "toy", num_classes=N_COMPONENTS, epochs=5)
    gmmvae_wasserstein_distance(adata, emb_matrix="X_pca", sample_col="sampleID", status="status")
    return adata
