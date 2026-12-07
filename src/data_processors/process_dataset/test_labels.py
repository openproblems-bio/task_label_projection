"""Reject actual missing labels without changing valid annotation values."""

import random
import subprocess
import tempfile
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

## VIASH START
meta = {
    "executable": "target/executable/data_processors/process_dataset/process_dataset",
}
## VIASH END


def make_fixture(labels):
    n_cells = 2 * len(labels)
    counts = np.arange(n_cells * 3, dtype=np.int32).reshape(n_cells, 3)
    return ad.AnnData(
        obs=pd.DataFrame(
            {
                "batch": pd.Categorical(
                    ["query"] * len(labels) + ["train"] * len(labels),
                    categories=["query", "train"],
                    ordered=True,
                ),
                "cell_type": pd.Categorical(
                    labels * 2, categories=list(reversed(labels)), ordered=True
                ),
            },
            index=[f"cell_{i}" for i in range(n_cells)],
        ),
        var=pd.DataFrame(
            {
                "feature_id": ["gene_0", "gene_1", "gene_2"],
                "feature_name": ["Gene 0", "Gene 1", "Gene 2"],
                "hvg": [True, True, False],
                "hvg_score": [3.0, 2.0, 1.0],
            },
            index=["gene_0", "gene_1", "gene_2"],
        ),
        layers={"counts": counts, "normalized": counts.astype(float)},
        obsm={"X_pca": np.arange(n_cells * 2, dtype=float).reshape(n_cells, 2)},
        uns={
            "dataset_id": "label_validation_fixture",
            "dataset_name": "Synthetic label validation fixture",
            "dataset_url": "https://github.com/openproblems-bio/task_label_projection",
            "dataset_reference": "Synthetic software test; no biological data.",
            "dataset_summary": "Two categorical batches with matching labels.",
            "dataset_description": "Checks missing-label rejection and valid-label preservation.",
            "dataset_organism": "synthetic",
            "normalization_id": "synthetic",
        },
    )


def run_case(root, name, data, obs_label="cell_type", error=None, sentinels=False):
    case_dir = root / name
    case_dir.mkdir()
    input_path = case_dir / "input.h5ad"
    data.write_h5ad(input_path)
    outputs = {key: case_dir / f"{key}.h5ad" for key in ("train", "test", "solution")}
    sentinel_bytes = {key: f"unchanged {key}\n".encode() for key in outputs}
    if sentinels:
        for key, path in outputs.items():
            path.write_bytes(sentinel_bytes[key])

    command = [
        meta["executable"],
        "--input", str(input_path),
        "--obs_label", obs_label,
        "--seed", "1",
        "--num_test_batches", "1",
    ]
    for key, path in outputs.items():
        command.extend([f"--output_{key}", str(path)])
    result = subprocess.run(command, capture_output=True, text=True)
    details = result.stdout + result.stderr

    if error is not None:
        assert result.returncode != 0, f"{name}: processor accepted invalid labels\n{details}"
        assert f"ValueError: {error}" in details, f"{name}: wrong rejection\n{details}"
        for key, path in outputs.items():
            if sentinels:
                assert path.read_bytes() == sentinel_bytes[key], f"{name}: changed {key} output"
            else:
                assert not path.exists(), f"{name}: created {key} output before rejecting"
        print(f">> {name}: rejected before output writes", flush=True)
        return

    assert result.returncode == 0, f"{name}: valid labels were rejected\n{details}"
    train, test, solution = (ad.read_h5ad(outputs[key]) for key in outputs)
    is_query = data.obs["batch"] == "query"
    assert train.obs_names.equals(data.obs_names[~is_query])
    assert test.obs_names.equals(data.obs_names[is_query])
    assert test.obs_names.equals(solution.obs_names)
    assert "label" not in test.obs and obs_label not in test.obs
    for output in (train, solution):
        expected = data.obs.loc[output.obs_names, obs_label].rename("label")
        pd.testing.assert_series_equal(output.obs["label"], expected)
    for output in (train, test, solution):
        expected = data[output.obs_names]
        np.testing.assert_array_equal(output.layers["counts"], expected.layers["counts"])
        np.testing.assert_array_equal(output.layers["normalized"], expected.layers["normalized"])
        np.testing.assert_array_equal(output.obsm["X_pca"], expected.obsm["X_pca"])
    print(f">> {name}: valid labels and split preserved", flush=True)


# Fix the split independently of labels, including which cells would enter each
# output. Use a nonzero seed; seed-zero handling is a separate regression.
assert random.Random(1).sample(["query", "train"], 1) == ["query"]

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    valid = make_fixture(["type_a", "type_b"])
    run_case(root, "valid_baseline", valid)

    missing_train = valid.copy()
    missing_train.obs.loc["cell_2", "cell_type"] = np.nan
    missing_error = "Label column 'cell_type' contains missing values"
    run_case(root, "training_null", missing_train, error=missing_error)

    missing_query = valid.copy()
    missing_query.obs.loc["cell_0", "cell_type"] = pd.NA
    run_case(root, "query_null", missing_query, error=missing_error)

    # These strings are not nulls. Their spelling, empty/whitespace values,
    # categorical order and ordered status must survive the normal pipeline.
    literals = make_fixture(["nan", "None", "NA", "unknown", "", " "])
    run_case(root, "literal_labels", literals)
    mixed = literals.copy()
    mixed.obs.loc["cell_1", "cell_type"] = None
    run_case(root, "literal_and_null", mixed, error=missing_error)

    custom = valid.copy()
    custom.obs["annotation"] = custom.obs["cell_type"].copy()
    custom.obs["cell_type"] = pd.Categorical([None] * custom.n_obs)
    run_case(root, "custom_label_unused_nulls", custom, obs_label="annotation")

    run_case(
        root,
        "absent_selected_label",
        valid,
        obs_label="absent_annotation",
        error="Label column 'absent_annotation' not found in input data",
    )
    run_case(root, "preserve_existing_outputs", missing_train, error=missing_error, sentinels=True)

print(">> Label validation regression checks passed", flush=True)
