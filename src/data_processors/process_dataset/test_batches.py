"""Check observed-batch selection and invalid splits through the executable."""

import subprocess
import tempfile
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd

## VIASH START
meta = {"executable": "target/executable/data_processors/process_dataset/process_dataset"}
## VIASH END


def fixture(values, categories=None, batch_column="batch"):
    n = len(values)
    batches = values if categories is None else pd.Categorical(values, categories=categories)
    obs = {batch_column: batches, "cell_type": pd.Categorical([f"type_{i % 2}" for i in range(n)])}
    if batch_column != "batch":
        # Retain the required common-schema field while testing its override.
        obs["batch"] = pd.Categorical(["ignored_default_batch"] * n)
    counts = np.arange(n * 3, dtype=np.int32).reshape(n, 3)
    return ad.AnnData(
        obs=pd.DataFrame(
            obs,
            index=[f"cell_{i}" for i in range(n)],
        ),
        var=pd.DataFrame(
            {"feature_id": ["g0", "g1", "g2"], "feature_name": ["G0", "G1", "G2"],
             "hvg": [True, True, False], "hvg_score": [3.0, 2.0, 1.0]},
            index=["g0", "g1", "g2"],
        ),
        layers={"counts": counts, "normalized": counts.astype(float)},
        obsm={"X_pca": np.arange(n * 2, dtype=float).reshape(n, 2)},
        uns={
            "dataset_id": "batch_regression", "dataset_name": "Synthetic batch regression",
            "dataset_url": "https://github.com/openproblems-bio/task_label_projection",
            "dataset_reference": "Synthetic software test; no biological data.",
            "dataset_summary": "Tests observed-batch holdout and invalid split rejection.",
            "dataset_description": "Small fixture with fixed labels and cell identifiers.",
            "dataset_organism": "synthetic", "normalization_id": "synthetic",
        },
    )


def invoke(root, name, data, expected=None, error=None, k=1, seed=5, batch_column="batch", plain=False):
    directory = root / name
    directory.mkdir()
    source = directory / "input.h5ad"
    data.write_h5ad(source, convert_strings_to_categoricals=False)
    if plain:
        with h5py.File(source) as handle:
            assert handle[f"obs/{batch_column}"].attrs["encoding-type"] == "string-array"
    outputs = {key: directory / f"{key}.h5ad" for key in ("train", "test", "solution")}
    command = [meta["executable"], "--input", str(source), "--obs_batch", batch_column,
               "--num_test_batches", str(k), "--seed", str(seed)]
    for key, path in outputs.items():
        command.extend([f"--output_{key}", str(path)])
    print(f">> Batch case: {name}", flush=True)
    run = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if error is not None:
        assert run.returncode != 0 and error in run.stdout, run.stdout
        assert not any(path.exists() for path in outputs.values()), "Invalid split wrote output files"
        return
    assert run.returncode == 0, run.stdout
    train, test, solution = (ad.read_h5ad(outputs[key]) for key in ("train", "test", "solution"))
    selected = data.obs[batch_column].isin(expected)
    assert train.n_obs > 0 and test.n_obs > 0
    assert train.obs_names.equals(data.obs_names[~selected])
    assert test.obs_names.equals(data.obs_names[selected])
    assert test.obs_names.equals(solution.obs_names)
    assert set(train.obs_names).isdisjoint(test.obs_names)
    assert set(train.obs_names) | set(test.obs_names) == set(data.obs_names)
    assert set(train.obs["batch"]).isdisjoint(test.obs["batch"])
    assert set(test.obs["batch"]) == set(expected)
    assert "label" not in test.obs and "cell_type" not in test.obs
    for output in (train, solution):
        assert output.obs["label"].astype(str).tolist() == (
            data.obs.loc[output.obs_names, "cell_type"].astype(str).tolist()
        )
        assert output.obs["batch"].astype(str).tolist() == (
            data.obs.loc[output.obs_names, batch_column].astype(str).tolist()
        )


with tempfile.TemporaryDirectory() as temp:
    root = Path(temp)
    # Seed 5 samples UNUSED from the old three-level population; after removing
    # the unused level it samples B. The check cannot pass with an empty query.
    invoke(root, "unused-level", fixture(["A", "A", "B", "B"], ["A", "B", "UNUSED"]), expected=["B"])

    # Preserve a deliberately non-alphabetical categorical order for valid data.
    ordered = fixture(["A", "A", "B", "B", "C", "C"], ["C", "A", "B"])
    invoke(root, "categorical-order", ordered, expected=["B"])
    invoke(root, "multiple-test-batches", ordered, k=2, expected=["B", "A"])
    # Plain strings use lexical order: batch1, batch10, batch2. This differs from
    # natural sorting and is not required to match an arbitrary categorical order.
    invoke(root, "plain-strings", fixture(["batch2", "batch2", "batch1", "batch1", "batch10", "batch10"]),
           expected=["batch2"], plain=True)
    invoke(root, "custom-batch-column", fixture(["B", "B", "A", "A"], ["B", "A"], "custom_batch"),
           seed=1, batch_column="custom_batch", expected=["B"])

    ordinary = fixture(["A", "A", "B", "B"], ["A", "B"])
    for k in (-1, 0, 2, 3):
        invoke(root, f"invalid-count-{k}", ordinary, k=k,
               error=f"number of observed batches (2); got {k}")
    invoke(root, "single-observed-batch", fixture(["A", "A"], ["A", "UNUSED"]),
           error="number of observed batches (1); got 1")
    invoke(root, "zero-observed-batches", fixture([], ["UNUSED"]),
           error="number of observed batches (0); got 1")
    invoke(root, "missing-batch", fixture(["A", "A", None, "B"], ["A", "B"]),
           error="Batch column 'batch' contains 1 missing values")

print(">> Observed-batch and split validity checks passed")
